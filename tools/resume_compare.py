"""Read-only comparison of two full copies of a stock or pick training run."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"training/sts2-duo/route"))
from campaign import digest, load, require
from platform_duo import read_rows
from pick_report import verify_train
from pick_plan import NAMES, STUDY
from stock_spec import KEYS, SPEC
from stock_scoring import inspect


def weight_drift(original,resumed,key):
    def flat(x):
        if isinstance(x,list):
            for item in x:
                yield from flat(item)
        else:
            require(type(x) in (float,int),"invalid parameter")
            yield x
    a,b=(load(directory/"train"/key/"final.json")["actor"] for directory in (original,resumed))
    require(set(a)==set(b) and "model" in a,"different actor schema")
    diff=[abs(i-j) for name in sorted(set(a)-{"model"}) for i,j in zip(flat(a[name]),flat(b[name]),strict=True)]
    return dict(parameters=len(diff),changed=sum(d!=0 for d in diff),max_abs=max(diff))


def validated(root, key):
    study = load(root/"study.json")
    identity = study["identity"]
    require(identity == digest(study["design"]), "bad registration")
    if key in KEYS[1:]:
        inspect(root,key,identity)
        plan = SPEC
    else:
        require(key in NAMES[1:], "unknown study model")
        verify_train(root,key,identity)
        plan = STUDY
    d = root/"train"/key
    runs, blocks = [], []
    for start in range(0,plan["epochs"],plan["block"]):
        marker = load(d/f"done-{start:03}.json")
        blocks.append(dict(start=start, stamp=digest(marker), ema=marker["ema"], workers=marker["workers"]))
        for epoch in range(start,start+plan["block"]):
            rows = read_rows(d/marker["dir"]/f"{epoch:03}.jsonl.gz")
            runs.append(rows)
    return dict(identity=identity, blocks=blocks, model=blocks[-1]["ema"]), runs


def compare(original, resumed, key):
    a,x = validated(original,key)
    b,y = validated(resumed,key)
    require(a["identity"] == b["identity"], "study identity mismatch")
    shared = 0
    for i,j in zip(a["blocks"],b["blocks"],strict=True):
        if i["stamp"] != j["stamp"]:
            break
        shared += 1
    require(0 < shared < len(a["blocks"]), "need a matching checkpoint and an independent continuation")
    start = a["blocks"][shared]["start"]
    epochs, total = [], Counter()
    for i,(u,v) in enumerate(zip(x[start:],y[start:],strict=True),start+1):
        row = Counter(teams=0, identical=0, matching_steps=0, original_steps=0, resumed_steps=0)
        for p,q in zip(u,v,strict=True):
            require(all(p[k]==q[k] for k in ("seed","index","priority","lane","initial","version")),
                    "unmatched trial")
            row.update(teams=1, original_steps=p["steps"], resumed_steps=q["steps"])
            if p["moves"] == q["moves"] and p["trace"] == q["trace"]:
                require(p["steps"] == q["steps"] and p["result"] == q["result"], "trial ended differently")
                row.update(identical=1,matching_steps=p["steps"])
        total.update(row)
        epochs.append(dict(epoch=i,**row))
    report = dict(schema="duo-continue/1", model=key, original=a, resumed=b, shared_epochs=start,
                  drift=weight_drift(original,resumed,key),
                  same_ema=a["model"]==b["model"], totals=dict(total), epochs=epochs)
    return {**report,"sha256":digest(report)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--resumed",type=Path,required=True)
    p.add_argument("--model",choices=(*KEYS[1:],*NAMES[1:]),required=True)
    p.add_argument("--result",type=Path,required=True)
    args = p.parse_args()
    doc = compare(args.original,args.resumed,args.model)
    args.result.parent.mkdir(exist_ok=True,parents=True)
    with args.result.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(doc,f,allow_nan=False,indent=2)
        f.write("\n")
    print(args.model,"shared initial batches",doc["shared_epochs"],"new trials",doc["totals"],
          "same EMA",doc["same_ema"])
