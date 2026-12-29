"""Local-only comparison of the two hosts' common, committed TRAINING batches."""
import argparse
from collections import Counter
from pathlib import Path

from act_base import (ROOT, load, read_rows, require, normalized, digest, agreement, atomic,
                      REG, token)
from act_plan import TRAIN_FILE

OLD = ROOT/".local/acts"
NEW = ROOT/".local/acts-v2"
PHASES = {"bank": ("bank",32,32), "climb": ("learn/9901/climb",12,48),
          "boss": ("learn/9901/boss",1,48)}


def changes(a,b):
    require(a.keys()==b.keys() and a["index"]==b["index"] and
            a["split"]==b["split"]=="train" and a["seed"]==b["seed"]==token("train",a["index"]),
            "pairing or row format changed")
    for r in (a,b):
        require(r["result"] in ("win","loss") and
                r["steps"]==r["accepted"]==len(r["moves"])==len(r["latency_us"]),
                "uncommitted trajectory")
    altered = {k for k in a if a[k]!=b[k]}
    # This does not alter native prefix checks. A full trace includes display text offsets.
    require(altered<={"starts","trace","latency_us","source"},
            "behavior differs on training row "+str(a["index"])+": "+str(sorted(altered)))
    different = 0
    for x,y in zip(a["starts"],b["starts"],strict=True):
        require({k:v for k,v in x.items() if k!="prefix"}=={k:v for k,v in y.items() if k!="prefix"},
                "legal set, seat or step changed")
        different += x["prefix"]!=y["prefix"]
    return Counter(teams=1,decisions=a["accepted"],encounters=len(a["starts"]),
                   trace_changes=int("trace" in altered),prefix_changes=different,
                   source_digest_changes=int("source" in altered),act2=int(a["highest_act"]>=2))


def compare(old,new,phase,n=None):
    relative,blocks,size = PHASES[phase]
    if n is not None:
        require(0<n<=blocks,"batch count")
        blocks = n
    totals,proof = Counter(),[]
    for j in range(blocks):
        data = []
        for d in (old,new):
            p = d/relative
            mark = load(p/f"done-{j:03}.json")
            directory = agreement(p,mark)
            rs = read_rows(directory/"games.jsonl.gz")
            require(len(rs)==size,"batch size")
            data.append(rs)
        for a,b in zip(*data,strict=True):
            totals.update(changes(a,b))
            proof.append([a["index"],a["trace"],b["trace"],digest(a["moves"])])
    result = dict(blocks=blocks,paired=digest(proof),behavior_changes=0,**totals)
    if phase=="climb" and blocks==PHASES[phase][1]:
        x,y = [load(d/relative/"final.json") for d in (old,new)]
        require(x["actor"]==y["actor"] and x["totals"]==y["totals"],"different G-9901 outcome")
        result["model"] = x["actor"]["model"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old",type=Path,default=OLD)
    parser.add_argument("--new",type=Path,default=NEW)
    parser.add_argument("--phase",choices=PHASES)
    parser.add_argument("--blocks",type=int)
    parser.add_argument("--export",type=Path)
    a = parser.parse_args()
    require(a.old.resolve()!=a.new.resolve(),"two different roots required")
    require((a.phase or not a.blocks) and (not a.export or not a.phase),"partial comparison cannot be exported")
    result = dict(schema="acts-migration/1",source=normalized(Path(__file__)),
                  old_panel=load(REG)["design"]["supersedes"],new_panel=load(REG)["identity"],
                  old_training=load(TRAIN_FILE)["design"]["spec"]["supersedes"],
                  new_training=load(TRAIN_FILE)["identity"])
    for phase in ([a.phase] if a.phase else PHASES):
        result[phase] = compare(a.old,a.new,phase,a.blocks)
        print(phase,result[phase],flush=True)
    if a.export:
        if not a.export.exists():
            atomic(a.export,result)
        require(load(a.export)==result,"changed migration report")


if __name__=="__main__":
    main()
