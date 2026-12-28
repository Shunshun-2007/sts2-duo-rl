"""Sensitivity check restricted to complete pairs whose training worker schedule matched."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training/sts2-duo/route"))
from stock_spec import load,require,digest,sha,atomic
from metrics0 import paired

SETUPS={
    "stock":(("team","convert"),(9701,9702,9703)),
    "pick":(("across","within"),(9801,9802,9803))
}
METRICS=("four","floor","elite","a2","win")


def stats(branch, paths):
    arms,streams=SETUPS[branch]
    scores=ROOT/"docs"/("results-"+branch+"-test")
    require(sha(scores/"evidence.json")==load(scores/"files.json")["evidence.json"], "changed report")
    obj=load(scores/"evidence.json")
    require(set(paths)=={f"{a}-{i}" for a in arms for i in streams} and
            all(len(v)==4 and all(w in (1,2) for w in v) for v in paths.values()),"worker schedule")
    allowed=[i for i in streams if paths[f"{arms[0]}-{i}"]==paths[f"{arms[1]}-{i}"]]
    require(len(allowed)>=1,"no matched schedules")
    def block(arm,k):
        v=obj["scores"][f"{arm}-{k}"]
        return v["rows"] if branch=="stock" else v
    def estimate(reps):
        data=[[block(a,k) for k in reps] for a in arms]
        return paired(*data,METRICS)
    return dict(report=digest(obj),workers=paths,included=allowed,all=estimate(streams),matched=estimate(allowed))


def schedule(folder,branch):
    arms,streams=SETUPS[branch]
    source=load(ROOT/"docs"/("results-"+branch+"-test")/"evidence.json")
    require(source["identity"]==load(folder/"study.json")["identity"],"study mismatch")
    tracks={}
    for a in arms:
        for rep in streams:
            k=f"{a}-{rep}"
            root=folder/"train"/k
            d=load(root/"final.json")
            blocks=[load(root/f"done-{i:03}.json") for i in (0,4,8,12)]
            official=(load(ROOT/"models/stock"/(k+".json"))["final"] if branch=="stock"
                      else source["deltas"][k])
            require(d==official and blocks[-1]["ema"]==d["actor"]["model"] and
                    all(mark["identity"]==source["identity"] and mark["key"]==k and
                        len(mark["native"])==mark["workers"] for mark in blocks),"run record mismatch")
            tracks[k]=[mark["workers"] for mark in blocks]
    return tracks


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--stock",type=Path)
    parser.add_argument("--pick",type=Path)
    parser.add_argument("--result",type=Path,default=ROOT/"docs/evidence/worker-sensitivity.json")
    a=parser.parse_args()
    require(bool(a.stock)==bool(a.pick),"provide both local run directories")
    if a.stock:
        tracks={k:schedule(getattr(a,k),k) for k in SETUPS}
    else:
        doc=load(a.result)
        tracks={k:doc["records"][k]["workers"] for k in SETUPS}
    by={k:stats(k,tracks[k]) for k in SETUPS}
    value=dict(schema="duo-matched-schedules/1",records=by,sha256=digest(by))
    if a.stock and not a.result.exists():
        atomic(a.result,value)
    require(value==load(a.result),"different statistics or changed evidence")
    for k,measure in by.items():
        print(k,measure["included"])
        for m,item in measure["matched"].items():
            print(m,*(round(x,6) for x in (item["base"],item["treatment"],item["change"],*item["ci95"])))
    print("PASS matched-schedule statistics. Worker schedules require the original block records.")


if __name__=="__main__":
    main()
