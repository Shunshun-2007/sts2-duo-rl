"""Pair two complete score files by unique seed, never by action count or seat. Standard library only."""
from campaign import Path,require,load,dump,digest,Counter
from merge_duo import slice_ids,aggregate
from metrics0 import paired
from statistics import mean,median
import argparse

METRICS=("win","a2","a3","floor","battles","two","four","elite","boss","steps")


def confirmed(obj):
    s=obj["identity"]
    builds=obj["builds"]
    n=len(builds)
    rows=obj["rows"]
    docs=[]
    for p,build in enumerate(builds):
        ix=slice_ids(s["split"],p,n)
        part=[rows[i] for i in ix]
        counts={k:0 for k in obj["native"]}
        w=sum(r["result"]=="win" for r in part)
        counts.update(teams=len(part),wins=w,deaths=len(part)-w,decisions=sum(r["steps"] for r in part))
        data=dict(identity=s,part=p,parts=n,build=build,counts=counts,rows=part)
        docs.append(dict(data=data,sha256=digest(data)))
    require(aggregate(docs)==obj,"score file does not reproduce the declared source shards")
    return obj


def simplified(row):
    return dict(seed=row["seed"],index=row["index"],priority=row["first_priority"],
                win=int(row["result"]=="win"),floor=row["highest_floor"],battles=row["fights_won"],
                a2=int(row["highest_act"]>=2),a3=int(row["highest_act"]>=3),steps=row["steps"],
                two=int(row["fights_won"]>=2),four=int(row["fights_won"]>=4),
                elite=int(row["elites_won"]>0),boss=int(row["bosses_won"]>0))


def compare(base,treated):
    require(len(base)==len(treated)>0,"replicate count")
    ref=base[0]["identity"]
    for item in base+treated:
        require(all(item["identity"][k]==v for k,v in ref.items() if k not in ("key","policy_sha256")),
                "incompatible rule, evaluation protocol, mode, split or test lock")
    data=lambda results:[[simplified(r) for r in d["rows"]] for d in results]
    changes=paired(data(base),data(treated),METRICS)
    return dict(mode=ref["mode"],split=ref["split"],seeds=changes["win"]["n_seeds"],replicas=len(base),
                base=[x["identity"]["key"] for x in base],treated=[x["identity"]["key"] for x in treated],
                changed_traces=[sum(x["trace"]!=y["trace"] for x,y in zip(a["rows"],b["rows"],strict=True))
                                for a,b in zip(base,treated,strict=True)],metrics=changes,
                interval="Paired percentile bootstrap over distinct seeds, 5000 draws. Replicates stay together. "
                         "This excludes uncertainty from selecting a training run. Exploratory, no multiplicity correction. "
                         "All-zero differences do not establish equivalence. Use Wilson intervals for win rates.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,nargs=2,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    require(not args.out.exists(),"choose a new result file")
    a,b=map(lambda f:confirmed(load(f)),args.inputs)
    result=compare([a],[b])
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out,result)
    print("B minus A",result["mode"],result["split"],result["seeds"],"paired seeds")
    for k in METRICS:
        m=result["metrics"][k]
        print(k,round(m["change"],4),[round(x,4) for x in m["ci95"]])


if __name__=="__main__":
    main()
