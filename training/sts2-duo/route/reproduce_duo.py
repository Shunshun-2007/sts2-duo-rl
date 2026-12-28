"""Check reproducibility of two independent full score sheets, including every trace digest."""
from campaign import require,load,Path,dump
from compare_scores import confirmed
from collections import Counter
import argparse


def match(a,b):
    for x in (a,b):
        confirmed(x)
    require(a["identity"]==b["identity"],"choose identical policy, campaign, mode, split and lock")
    keys=("seed","index","first_priority")
    differences=Counter()
    bad=[]
    for x,y in zip(a["rows"],b["rows"],strict=True):
        require(all(x[k]==y[k] for k in keys),"seed order mismatch")
        changed=[k for k in set(x)|set(y) if k not in x or k not in y or x[k]!=y[k]]
        if changed:
            differences.update(changed)
            bad.append(x["index"])
    return dict(identity=a["identity"],seeds=len(a["rows"]),exact=not bad and
        a["report"]==b["report"] and a["native"]==b["native"] and a["trace_set"]==b["trace_set"],
        identical_rows=len(a["rows"])-len(bad),score_mismatch=sorted(differences.items()),
        divergent_indices=bad,builds=[x["builds"] for x in (a,b)],sources=[x["sources"] for x in (a,b)],
        trace_sets=[x["trace_set"] for x in (a,b)],decisions=[x["native"]["decisions"] for x in (a,b)],
        native=[x["native"] for x in (a,b)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",nargs=2,type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists() and a.inputs[0].resolve()!=a.inputs[1].resolve(),
            "provide two sets of results and a new receipt path")
    r=match(*map(load,a.inputs))
    a.out.parent.mkdir(exist_ok=True,parents=True)
    dump(a.out,r)
    print("Identical rows",r["identical_rows"],"of",r["seeds"],"different",r["divergent_indices"][:8])
    require(r["exact"],"Difference detected, keep both originals and examine first diverging trace")


if __name__=="__main__":
    main()
