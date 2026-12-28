"""One decision at a time; scored once per team. Never sample from the locked evaluation sets."""
from registry import *
from baseline import run,compare
from score0 import make,score,read_rows as read_score
import argparse

MAIN=key("focus",R[0])
OFF={"off_reward":{"disabled":[0]},"off_treasure":{"disabled":[1]},
     "off_rest":{"disabled":[2]},"off_shop":{"disabled":[3]},
     "mask_status":{"powers":False},"off_economy":{"economy":False},"off_combat":{"battle":False}}
ALL=[key(a,r) for a,r in combos()]
LOCKED=("score0.py","evaluate0.py","inspection.py")


def eval_signature(main=OUT0):
    root=load(main/"registration.json")
    cfg=dict(training=root["interface"],models=ALL,masks=OFF,heldout=["baseline",MAIN],
             procedure="greedy@1, no cross-game padding, single forward from first prompt",
             files={name:sha(HOME0/name) for name in LOCKED})
    return digest(cfg)


def name_flags(name):
    if name=="baseline":
        return None,{}
    origin=MAIN if name in OFF else name
    require(origin in ALL,"unknown checkpoint")
    arm=origin.rsplit("-",1)[0]
    c=params(arm)
    return origin,dict(dict(battle=c["combat"],powers=c["powers"],economy=c["resources"]),**OFF.get(name,{}))


def identify(name,main=OUT0,out=EVID):
    base=load(out/"registration.json")
    origin,flags=name_flags(name)
    if origin is None:
        return digest(base["identity"]["init"]),None,flags
    d=main/"train"/origin
    final=load(d/"final.json")
    h=final["ema"]
    arm,rep=origin.rsplit("-",1)
    require(final["interface"]==h["interface"]==load(main/"registration.json")["interface"] and
            h["epoch"]==final["epoch"]==EP and int(rep)==h["rep"]==final["rep"] and final["arm"]==arm
            and h["cfg"]==params(arm) and h["teams"]==COUNT and sha(d/"final-ema.pt")==h["sha256"],
            "training incomplete or wrong checkpoint")
    return digest(dict(ema=h["fingerprint"],origin=origin,flags=flags,menu=base["identity"]["init"])),d,flags


def digests(name,main=OUT0,out=EVID):
    policy,_,_=identify(name,main,out)
    d=load(out/"registration.json")["identity"]
    return dict(policy_sha256=policy,game_sha256=d["host"]["sts2_sha256"],
                host_sha256=d["host_manifest"],interface_sha256=eval_signature(main))


def prepare_test(main=OUT0,out=EVID,write=False):
    # Declare the two identities before either model sees the holdout.
    path=main/"holdout.json"
    locked={m:digests(m,main,out) for m in ("baseline",MAIN)}
    if not path.exists() and write:
        require(not (main/"test").exists() and not (out/"baseline/test").exists(),"late declaration")
        dump(path,dict(utc=now(),policies=locked,selection=CFG["selection"]))
    require(load(path)["policies"]==locked,"test identity changed")


def deploy(name,old,interface,main=OUT0,out=EVID):
    from learner0 import restore_ema
    from agent0 import Actor0
    _,where,flags=identify(name,main,out)
    if where is None:
        return old
    _,net,meta=restore_ema(where/"final-ema.pt",interface,old)
    require(meta["fingerprint"]==load(where/"final.json")["ema"]["fingerprint"],"hash after loading")
    return Actor0(old,net,**flags)


def board(name,split,main=OUT0,out=EVID):
    if split=="test":
        require(name in ("baseline",MAIN),"no model comparisons on the held-out panel")
        prepare_test(main,out)
    seq=load(out/"panel.json")["partitions"][split]
    d=digests(name,main,out)
    # Prior collection is bound to the original unmodified rollout contract.
    if name=="baseline":
        folder=out/"baseline"/split
        signed=load(out/"registration.json")["interface"]
    else:
        folder=main/split/name
        signed=d["interface_sha256"]
    return list(blocks(seq,split)),folder,signed,d


def gathered(name,split,main=OUT0,out=EVID):
    blocks0,folder,signed,d=board(name,split,main,out)
    rows=[r for k,jobs in blocks0 for r in receipts(folder/k,jobs,signed,d["policy_sha256"])]
    return rows


def score_board(name,split,main=OUT0,out=EVID,publish=False):
    blocks0,folder,signed,d=board(name,split,main,out)
    part=load(out/"panel.json")
    rows=gathered(name,split,main,out)
    base=main/"scores"/split
    file=base/(name+".jsonl")
    target=base/(name+".json")
    items=[make(r,part,d) for r in rows]
    info=score(items,part,split)
    data=dict(score=info,brief=brief(rows),rows=digest(items))
    if publish and not file.exists():
        base.mkdir(exist_ok=True,parents=True)
        tmp=file.with_suffix(".partial")
        with tmp.open("w",encoding="utf-8") as fp:
            for row in items:
                fp.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        tmp.replace(file)
    require(list(read_score(file))==items and score(read_score(file),part,split)==info,"flat score mismatch")
    if publish and not target.exists():
        dump(target,data)
    require(load(target)==data,"stored score changed")
    return rows,info


def bench(name,split,old,interface,main,out,workers):
    from visible import project0
    from agent0 import sealed
    from model import fingerprint
    from inspection import Inspector
    parts,folder,signed,d=board(name,split,main,out)
    actor=deploy(name,old,interface,main,out)
    before=fingerprint(actor.net) if actor is not old else None
    print(now(),"EVAL",split,name,flush=True)
    for k,jobs in parts:
        duplicate=name=="baseline" and split=="dev"
        where=(main/"baseline-replay"/k if duplicate else folder/k)
        if not where.exists():
            log=Inspector()
            rows=run(where,jobs,actor,signed,d["policy_sha256"],workers,None if name=="baseline" else project0,log)
            require(log.counts["steps"]==sum(r["steps"] for r in rows),"audit coverage")
            supplement=where/"after.jsonl.gz"
            write_rows(supplement,[log.data()])
            dump(where/"after.json",dict(data=sha(supplement),source=sha(where/"traces.jsonl.gz"),
                                          signature=d,counts=dict(log.counts)))
        current=receipts(where,jobs,signed,d["policy_sha256"])
        if duplicate:
            compare(receipts(folder/k,jobs,signed,d["policy_sha256"]),current)
        proof=load(where/"after.json")
        require(proof["signature"]==d and proof["source"]==sha(where/"traces.jsonl.gz")
                and proof["data"]==sha(where/"after.jsonl.gz"),"extra analysis drift")
    if actor is not old:
        require(fingerprint(actor.net)==before,"actor changed")
    sealed(old)
    rows,info=score_board(name,split,main,out,True)
    if name=="baseline" and split=="test":
        dump(folder/"summary.json",dict(utc=now(),key=signed,**brief(rows)))
    if name.startswith("win_only-"):
        m=load(main/"train"/name/"final.json")
        if not m["updates"]:
            compare(rows,old_rows("dev",out))
    print(now(),"SCORED",name,brief(rows),flush=True)


def main(args):
    from checks import checksum
    from agent0 import runtime,prior
    interface,panels=verified0(args.main,args.out,args.proof,True)
    if args.split=="test":
        names=["baseline",MAIN]
        prepare_test(args.main,args.out,True)
    else:
        names=args.names or ["baseline",*ALL,*OFF]
    runtime()
    old=prior()
    with checksum(args.native):
        for name in names:
            bench(name,args.split,old,interface,args.main,args.out,args.workers)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("dev","test"))
    parser.add_argument("--out",type=Path,default=EVID)
    parser.add_argument("--main",type=Path,default=OUT0)
    parser.add_argument("--proof",type=Path,default=PROOF)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--names",nargs="+",choices=["baseline",*ALL,*OFF])
    parser.add_argument("--workers",type=int,default=2,choices=(1,2,3))
    main(parser.parse_args())
