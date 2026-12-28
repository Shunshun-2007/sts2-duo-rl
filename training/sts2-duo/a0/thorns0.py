"""Audit decisions on actual trajectories. Re-score only after the native batch has ended."""
from evaluate0 import *
from audit0 import panel_metrics
from metrics0 import mean,median,csv_file,bootstrap
from collections import defaultdict
import math

NAMES=("visible","remove_thorns","remove_all","old_combat")
OFFLINE="Every actual focus-6201 development state with a legal direct Attack against visible enemy Thorns."


def plan(main,out):
    _,_,_,states,_=panel_metrics(MAIN,"dev",main,out)
    rows=gathered(MAIN,"dev",main,out)
    ids=sorted({t["index"] for t in states})
    require(ids and sum(int(s["taken"]) for s in states)>0,"no attacks to audit")
    return [rows[i] for i in ids],sorted(states,key=lambda x:(x["index"],x["step"]))


def parts(rows):
    for i in range(0,len(rows),24):
        seq=rows[i:i+24]
        yield f"group-{i:03}",seq,[(r["seed"],r["index"],"dev") for r in seq]


def signature(main,out):
    return dict(main=digests(MAIN,main,out),mask=digests("mask_status",main,out),
        old=digests("baseline",main,out),protocol=OFFLINE,
        files={name:sha(HOME0/name) for name in ("thorns0.py","only_thorns.py")})


class Frames:
    def __init__(self):
        from inspection import Inspector
        self.log=Inspector()
        self.store=[]

    def __call__(self,t,f,g,q,b,j,z,choices,h,vocab):
        from only_thorns import without_enemy_thorns
        n=len(self.log.states)
        self.log(t,f,g,q,b,j,z,choices,h,vocab)
        if len(self.log.states)>n:
            self.store.append((self.log.states[-1],q,without_enemy_thorns(f,q,vocab),z.copy()))


def collect(main,out,proof,native_file):
    from visible import project0
    from checks import checksum
    from agent0 import runtime,prior,sealed
    token,_=verified0(main,out,proof,True)
    rows,states=plan(main,out)
    folder=main/"direct-only"
    folder.mkdir(exist_ok=True)
    sig=signature(main,out)
    locked=folder/"plan.json"
    doc=dict(signature=sig,expected=digest(states),indices=[r["index"] for r in rows])
    if not locked.exists():
        dump(locked,doc)
    require(load(locked)==doc,"thorn diagnostic changed")
    runtime()
    old=prior()
    pi=deploy(MAIN,old,token,main,out)
    off=deploy("mask_status",old,token,main,out)
    with checksum(native_file):
        for tag,seq,jobs in parts(rows):
            dst=folder/tag
            if dst.is_dir():
                require((dst/"sealed.json").exists(),"unfinished diagnostic")
                continue
            recorder=Frames()
            copies=run(dst,jobs,pi,sig["main"]["interface_sha256"],sig["main"]["policy_sha256"],
                       1,project0,recorder)
            compare(seq,copies)
            # The live native process has exited. All readouts below operate only on retained frames.
            results=[]
            for s,q,hidden,actual in recorder.store:
                require(int(actual.argmax())==s["selected"],"not greedy")
                values={"visible":actual,"remove_thorns":pi([hidden])[0],
                         "remove_all":off([q])[0],"old_combat":old([q])[0]}
                results.append(dict(state=s,logits={k:z.tolist() for k,z in values.items()}))
            write_rows(dst/"readouts.jsonl.gz",results)
            dump(dst/"sealed.json",dict(trace=sha(dst/"traces.jsonl.gz"),readouts=sha(dst/"readouts.jsonl.gz"),
                                         signature=sig,frames=len(results)))
            print(tag,len(results),"matched decisions",flush=True)
    sealed(old)
    v,_=review(main,out)
    print("Thorns fixed-state check",v,flush=True)


def inspect(x):
    s=x["state"]
    target=set(map(int,s["targets"]))
    require(set(x["logits"])==set(NAMES) and target,"unstated action comparison")
    row=dict(index=s["index"],seed=s["seed"],step=s["step"],seat=s["seat"],hp=s["hp"],block=s["block"],
             attacks=len(target),options=s["options"],danger=int(bool(s["danger"])))
    for k,z in x["logits"].items():
        require(len(z)==s["options"] and all(map(math.isfinite,z)),"bad score vector")
        top=max(range(len(z)),key=z.__getitem__)
        yes=max(z[i] for i in target)
        others=[v for i,v in enumerate(z) if i not in target]
        row[k+"_choice"]=top
        row[k+"_hit"]=int(top in target)
        row[k+"_gap"]=yes-max(others) if others else None
    require(row["visible_choice"]==s["selected"] and row["visible_hit"]==int(s["taken"]),"actual action changed")
    return row


def review(main=OUT0,out=EVID):
    source,states=plan(main,out)
    folder=main/"direct-only"
    sig=signature(main,out)
    doc=load(folder/"plan.json")
    require(doc==dict(signature=sig,expected=digest(states),indices=[r["index"] for r in source]),"wrong plan")
    data=[]
    for tag,seq,jobs in parts(source):
        dst=folder/tag
        compare(seq,receipts(dst,jobs,sig["main"]["interface_sha256"],sig["main"]["policy_sha256"]))
        v=load(dst/"sealed.json")
        records=read_rows(dst/"readouts.jsonl.gz")
        require(v==dict(trace=sha(dst/"traces.jsonl.gz"),readouts=sha(dst/"readouts.jsonl.gz"),
                        signature=sig,frames=len(records)),"diagnostic metadata mismatch")
        data+=records
    require([x["state"] for x in data]==states,"changed coverage of thorns states")
    seq=[inspect(x) for x in data]
    per=defaultdict(list)
    for x in seq:
        per[x["seed"]].append(x)
    evidence=dict(n=len(seq),seeds=len(per),steps=sum(r["steps"] for r in source),readouts={})
    for k in NAMES:
        diffs=[mean(t["visible_hit"]-t[k+"_hit"] for t in v) for v in per.values()]
        gaps=[t[k+"_gap"] for t in seq if t[k+"_gap"] is not None]
        evidence["readouts"][k]=dict(direct=sum(t[k+"_hit"] for t in seq),
            avoided=sum(t[k+"_hit"]>t["visible_hit"] for t in seq),induced=sum(t[k+"_hit"]<t["visible_hit"] for t in seq),
            seeds_with_change=sum(any(t[k+"_hit"]!=t["visible_hit"] for t in v) for v in per.values()),
            gap=mean(gaps) if gaps else None,per_seed=mean(diffs),ci=bootstrap(diffs))
    return evidence,seq


if __name__=="__main__":
    p0=argparse.ArgumentParser(description=__doc__)
    p0.add_argument("--main",type=Path,default=OUT0)
    p0.add_argument("--out",type=Path,default=EVID)
    p0.add_argument("--proof",type=Path,default=PROOF)
    p0.add_argument("--native",type=Path)
    a=p0.parse_args()
    collect(a.main,a.out,a.proof,a.native)
