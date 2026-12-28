"""Exact post-hoc replays on selected seeds. They never enter score denominators."""
from evaluate0 import *
from score_replay import observe
from metrics0 import showgame
from runner import clean_game
from collections import defaultdict
import math


def plan(base,new):
    require([(r["seed"],r["index"]) for r in base]==[(r["seed"],r["index"]) for r in new],
            "unpaired game list")
    n=len(base)
    ids=range(n)
    best=lambda seq:max(ids,key=lambda i:(seq[i]["highest_floor"],seq[i]["fights_won"],-i))
    gap=lambda i:new[i]["highest_floor"]-base[i]["highest_floor"]
    selectors=[("deepest",best(new)),("old_best",best(base)),("gain",max(ids,key=gap)),
               ("loss",min(ids,key=gap))]
    for i in ids:
        if new[i]["elites_won"] and not base[i]["elites_won"]:
            selectors.append(("elite",i))
            break
    for i in ids:
        if any(r[i]["final_action"]["combat"] and r[i]["final_action"]["move"]!="END_TURN"
                 for r in (base,new)):
            selectors.append(("non_end",i))
            break
    return dict(selectors)


class Trace:
    def __init__(self,use_resources):
        self.data=defaultdict(list)
        self.use=use_resources

    def __call__(self,t,f,g,q,b,j,z,choices,history,vocab):
        from visible import T,A,S,C,W,R,P,O,Kind
        s=observe(f,q,z,vocab)
        require(j==s["selected"],"greedy assumption")
        s.update(hp_after=[int(x[S.HP]) for x in g.table(T.SEATS)],
                 gold_after=[int(x[S.GOLD]) for x in g.table(T.SEATS)],fight=len(history.fights),
                 room=history.final_action["room"],group=getattr(q,"group",-1))
        for k,(o,idx) in enumerate(zip(s["options"],b,strict=True)):
            o.pop("active",None)
            o.pop("base",None)
            if self.use and s["group"]>=0:
                o["before_resources"]=float(q.frozen[k])
            a=f.actions[idx]
            if a[A.SRC_TABLE]==T.OPTIONS:
                opt=f.table(T.OPTIONS)[int(a[A.SRC_ROW])]
                o["price"]=int(opt[O.PRICE])
                o["amount"]=int(opt[O.AMOUNT])
                table,row=int(opt[O.REF_TABLE]),int(opt[O.REF_ROW])
                if table in (T.CARDS,T.POTIONS,T.RELICS) and row>=0:
                    cat,col={T.CARDS:("card",C.CARD_ID),T.POTIONS:("potion",P.POTION_ID),
                             T.RELICS:("relic",R.RELIC_ID)}[table]
                    o["item"]=[cat,vocab.name(cat,int(f.table(table)[row,col]))]
        self.data[t.index].append(s)


def verify_record(r,steps):
    showgame(r)
    require(len(steps)==len(r["moves"]),"record length")
    menu={m["step"]:m for m in r["menu"]}
    for i,(s,m) in enumerate(zip(steps,r["moves"],strict=True)):
        a,seat,verb,joint,count=m
        opts=s["options"]
        sel=s["selected"]
        require(s["step"]==i and s["seat"]==seat and count==len(opts) and len({o["native"] for o in opts})==count
                and all(math.isfinite(o["score"]) for o in opts) and
                sel==max(range(count),key=lambda k:opts[k]["score"]) and
                (opts[sel]["native"],opts[sel]["verb_id"])==(a,verb) and (s["combat"]==(i not in menu)),
                "wrong decision")
        if i in menu:
            require(menu[i]["move"]==opts[sel]["label"] and sel==menu[i]["selected"]
                    and menu[i]["options"]==[o["label"] for o in opts],"wrong menu")
        nxt=steps[i+1]["hp"] if i+1<len(steps) else r["hp"]
        require(s["hp_after"]==nxt,"unacknowledged HP")
    return True


def run_cases(out,main,proof,native_path):
    from checks import checksum
    from agent0 import runtime,prior,sealed
    from visible import project0
    interface,_=verified0(main,out,proof,True)
    dest=main/"replays"
    dest.mkdir(parents=True,exist_ok=False)
    runtime()
    old=prior()
    verified={}
    with checksum(native_path):
        for split in ("dev","test"):
            original={name:gathered(name,split,main,out) for name in ("baseline",MAIN)}
            criteria=plan(original["baseline"],original[MAIN])
            ids=sorted(set(criteria.values()))
            for name in ("baseline",MAIN):
                actor=deploy(name,old,interface,main,out)
                where=dest/split/name
                d=digests(name,main,out)
                observer=Trace(name!= "baseline")
                jobs=[(original[name][j]["seed"],j,split) for j in ids]
                rows=run(where,jobs,actor,d["interface_sha256"],d["policy_sha256"],1,
                         project0 if name!= "baseline" else None,observer)
                compare([original[name][j] for j in ids],rows)
                data=[]
                for r in rows:
                    steps=observer.data[r["index"]]
                    verify_record(r,steps)
                    data.append(dict(seed=r["seed"],index=r["index"],trace=r["trace"],steps=steps))
                write_rows(where/"scores.jsonl.gz",data)
                info=dict(criteria=criteria,sha=sha(where/"scores.jsonl.gz"),rows=len(rows),
                          decisions=sum(len(x["steps"]) for x in data))
                verified[f"{split}/{name}"]=info
                print("REPLAY",name,split,info,flush=True)
    sealed(old)
    dump(dest/"summary.json",dict(utc=now(),signature=eval_signature(main),checks=verified))


def read_cases(main=OUT0,out=EVID):
    dest=main/"replays"
    doc=load(dest/"summary.json")
    require(doc["signature"]==eval_signature(main),"replay protocol")
    results=[]
    for split in ("dev","test"):
        original={name:gathered(name,split,main,out) for name in ("baseline",MAIN)}
        criteria=plan(original["baseline"],original[MAIN])
        ids=sorted(set(criteria.values()))
        for name in ("baseline",MAIN):
            where=dest/split/name
            check=doc["checks"][f"{split}/{name}"]
            d=digests(name,main,out)
            jobs=[(original[name][j]["seed"],j,split) for j in ids]
            rows=receipts(where,jobs,d["interface_sha256"],d["policy_sha256"])
            compare([original[name][j] for j in ids],rows)
            seq=read_rows(where/"scores.jsonl.gz")
            require(check["criteria"]==criteria and check["sha"]==sha(where/"scores.jsonl.gz")
                    and len(seq)==check["rows"]==len(rows) and check["decisions"]==sum(len(r["steps"]) for r in seq),
                    "replay count mismatch")
            for r,data in zip(rows,seq,strict=True):
                require(data["trace"]==r["trace"] and data["seed"]==r["seed"] and data["index"]==r["index"],
                        "misaligned replay")
                verify_record(r,data["steps"])
                results.append(dict(split=split,model=name,game=showgame(r),
                    tags=[k for k,v in criteria.items() if v==r["index"]],steps=data["steps"]))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=EVID)
    parser.add_argument("--main",type=Path,default=OUT0)
    parser.add_argument("--proof",type=Path,default=PROOF)
    parser.add_argument("--native",type=Path)
    a=parser.parse_args()
    run_cases(a.out,a.main,a.proof,a.native)
