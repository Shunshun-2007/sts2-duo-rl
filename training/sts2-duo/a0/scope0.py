"""Predeclare a post-hoc restriction of the trained reward head, on its own evaluation line.
Gold and relic logit gaps relative to the mean correction of the other options are preserved.
All other REWARD scores revert to the frozen menu. No action is masked, mandatory or retried.
"""
from evaluate0 import (name_flags,identify,eval_signature,deploy,blocks,receipts,run,score,make,read_score)
from registry import *
import argparse

SUP=EVID/"scope"
FIX=["restricted-"+str(rep) for rep in R]
DEVNAMES=["focus-"+str(rep) for rep in R]
PARTS=("baseline",DEVNAMES[0],FIX[0])
RULES=dict(schema="scope-1",trigger="After seeing the first 64 development teams of focus-6201",
            goal="Preserve the existing card and potion decisions when learning to collect gold and relics.",
            invariant="Revert all other reward logits. Center the remaining changes on the mean change of the unaffected legal options. Use no hand-set preference, suppression, forced choice or threshold.",
            tests="On 192 development seeds apply to all three focus replicas. Same EMA, no gradient step. Compare both to unmodified focus and to the old A0 baseline.",
            confirmation="192 additional disjoint seeds, precommitted to baseline, focus-6201 and restricted-6201; no selection. Original test partition is untouched.",
            scope="Post-hoc mechanism check and independent validation. Not a separate training run.",
            primary="native WIN/WIN only; report secondary progress and resource metrics separately.")


def confirmation():
    extra=make_panel("duo-a0-scoped-20261228-01",1,1,192)
    tokens={s for seq in extra["partitions"].values() for s in seq}
    old=p.load(p.OLD/"revisit/registration.json")["plan"]
    groups=[p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),p.erase_panel(),p.panel(),
            make_panel(old["fresh"],1,old["fresh_n"],1),panel()]
    groups.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    for group in groups:
        require(tokens.isdisjoint(x for seq in group["partitions"].values() for x in seq),"supplement overlap")
    require("9CRED1T28A10" not in tokens,"diagnostic overlap")
    return extra


def contract(main):
    return dict(rules=RULES,sha=sha(Path(__file__)),code=sha(HOME0/"restricted.py"),
                evaluation=eval_signature(main),panel=confirmation()["sha256"])


def register_scope(dest,main,out):
    spec=contract(main)
    dest.mkdir(parents=True,exist_ok=False)
    dump(dest/"registration.json",dict(utc=now(),spec=spec,interface=digest(spec)))
    dump(dest/"panel.json",confirmation())
    print("REGISTER supplementary post-hoc intervention",digest(spec),flush=True)


def verified(dest,main):
    doc=load(dest/"registration.json")
    require(doc["spec"]==contract(main) and digest(doc["spec"])==doc["interface"]
            and verify_panel(load(dest/"panel.json"))==confirmation(),"intervention changed")
    return doc["interface"]


def config(name,dest,main,out,split):
    require(split in ("dev","test") and name in (FIX if split=="dev" else PARTS),"unregistered condition")
    key=load(dest/"registration.json")["interface"]
    ref="focus-"+name.split("-")[-1] if name in FIX else name
    policy,d,flags=identify(ref,main,out)
    if name in FIX:
        policy=digest(dict(base=policy,scope=key))
    base=load(out/"registration.json")["identity"]
    ids=dict(game_sha256=base["host"]["sts2_sha256"],host_sha256=base["host_manifest"],
             interface_sha256=key,policy_sha256=policy)
    data=load((dest if split=="test" else out)/"panel.json")
    return ref,ids,data


def collect(name,split,dest,main,out,old,interface,workers):
    from visible import project0
    from agent0 import Actor0
    from inspection import Inspector
    from restricted import restrict
    ref,ids,data=config(name,dest,main,out,split)
    actor=deploy(ref,old,interface,main,out)
    if name in FIX:
        restrict(actor.net)
    print(now(),"START",split,name,flush=True)
    for tag,jobs in blocks(data["partitions"][split],split):
        folder=dest/split/name/tag
        if not folder.exists():
            log=Inspector()
            run(folder,jobs,actor,ids["interface_sha256"],ids["policy_sha256"],workers,
                project0 if name!="baseline" else None,log)
            write_rows(folder/"after.jsonl.gz",[log.data()])
            dump(folder/"after.json",dict(data=sha(folder/"after.jsonl.gz"),source=sha(folder/"traces.jsonl.gz"),
                 counts=dict(log.counts),signature=ids))
    rows,_=read_scope(name,split,dest,main,out,True)
    print(now(),"SCORED",name,split,brief(rows),flush=True)


def read_scope(name,split,dest=SUP,main=OUT0,out=EVID,publish=False):
    ref,ids,data=config(name,dest,main,out,split)
    root=dest/split/name
    groups=[]
    for tag,jobs in blocks(data["partitions"][split],split):
        folder=root/tag
        seq=receipts(folder,jobs,ids["interface_sha256"],ids["policy_sha256"])
        case=load(folder/"after.json")
        require(case["signature"]==ids and case["counts"]["steps"]==sum(v["steps"] for v in seq)
                and case["data"]==sha(folder/"after.jsonl.gz") and case["source"]==sha(folder/"traces.jsonl.gz"),
                "supplement details drift")
        groups.extend(seq)
    items=[make(g,data,ids) for g in groups]
    info=score(items,data,split)
    file=root/"rows.jsonl"
    if publish and not file.exists():
        temp=root/"rows.partial"
        with temp.open("w",encoding="utf-8") as fp:
            for row in items:
                fp.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        temp.replace(file)
        dump(root/"score.json",info)
    require(list(read_score(file))==items and load(root/"score.json")==info,"supplemental score")
    return groups,info


def cli(a):
    from agent0 import runtime,prior,sealed
    from checks import checksum
    signed,_=verified0(a.main,a.out,a.proof,True)
    if a.action=="register":
        register_scope(a.dest,a.main,a.out)
        return
    verified(a.dest,a.main)
    runtime()
    old=prior()
    with checksum(a.native):
        if a.action=="test":
            path=a.dest/"holdout.json"
            identities={n:config(n,a.dest,a.main,a.out,"test")[1] for n in PARTS}
            if not path.exists():
                require(not (a.dest/"test").exists(),"late supplementary lock")
                dump(path,dict(utc=now(),hashes=identities))
            require(load(path)["hashes"]==identities,"weights changed")
        for name in (a.names or FIX) if a.action=="dev" else PARTS:
            collect(name,a.action,a.dest,a.main,a.out,old,signed,a.workers)
            sealed(old)


if __name__=="__main__":
    p0=argparse.ArgumentParser()
    p0.add_argument("action",choices=("register","dev","test"))
    p0.add_argument("--out",type=Path,default=EVID)
    p0.add_argument("--main",type=Path,default=OUT0)
    p0.add_argument("--proof",type=Path,default=PROOF)
    p0.add_argument("--dest",type=Path,default=SUP)
    p0.add_argument("--workers",type=int,default=2)
    p0.add_argument("--native",type=Path)
    p0.add_argument("--names",nargs="+",choices=FIX)
    cli(p0.parse_args())
