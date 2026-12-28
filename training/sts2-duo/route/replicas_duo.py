"""Pair complete development scores from separate training runs, grouped by game seed."""
from campaign import parse,require,Path,dump,load
from compare_scores import confirmed,compare,METRICS
import argparse


def side(scores):
    require(scores,"empty side")
    arms=set()
    buckets={}
    for obj in scores:
        s=confirmed(obj)["identity"]
        arm,rep=parse(s["key"])
        require(s["split"]=="dev" and rep not in buckets,"development scores only, no duplicate repetitions")
        arms.add(arm)
        buckets[rep]=obj
    require(len(arms)==1,"use a single training configuration on each side")
    return buckets


def repeats(base,treatment):
    a,b=side(base),side(treatment)
    ids=sorted((set(a)|set(b))-{None})
    require(len(ids)>=2 and all(set(group) in (set(ids),{None}) for group in (a,b)),
            "use at least two different paired repetitions, or one common prior vs two or more repetitions")
    for group in (a,b):
        if None not in group:
            # Identical learned weights can be meaningful (e.g. a constant-return negative control).
            # Count the distinct training streams, and declare the number of distinct policies.
            require(len(group)==len(ids),"incomplete treatment")
    def expand(group):
        return [group[None] if None in group else group[i] for i in ids]
    x,y=expand(a),expand(b)
    result=compare(x,y)
    require(result["base"]!=result["treated"],"choose different configurations")
    distinct=[len({v["identity"]["policy_sha256"] for v in side}) for side in (x,y)]
    return dict(**result,repetition_ids=ids,distinct_policies=distinct)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,nargs="+",required=True)
    p.add_argument("--treatment",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists(),"choose a new output file")
    out=repeats(list(map(load,a.base)),list(map(load,a.treatment)))
    a.out.parent.mkdir(exist_ok=True,parents=True)
    dump(a.out,out)
    print("PASS",out["seeds"],"unique seeds, repetitions",out["repetition_ids"],
          "distinct policies",out["distinct_policies"])
    for key in METRICS:
        m=out["metrics"][key]
        print(key,round(m["change"],4),[round(v,4) for v in m["ci95"]],"by run",
              [round(v,4) for v in m["per_replica"]])


if __name__=="__main__":
    main()
