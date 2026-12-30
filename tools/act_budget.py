"""Estimate the cost of a full matched panel from development timings only.

Reads metadata for completed dev-128 blocks. No gameplay, scores or holdout files.
The suggestion does not start simulations or modify a registration.
"""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

from act_base import ROOT,BATCH,SIZES,load,require
from act_audit import FOLDERS
from act_dev import N
from act_plan import STREAMS


def proxy(key):
    if key in ("base","card","potion"):
        return "merged"
    for r in STREAMS:
        if key in {f"{c}-{r}" for c in "GBEP"}:
            return f"{key[0]}-{STREAMS[0]}"
    return key


def groups():
    return [(sub,k) for sub,keys,_ in FOLDERS for k in keys]


def times(out):
    by = {}
    for sub,k in groups():
        q = proxy(k)
        if q in by:
            continue
        path = out/sub/f"dev-{N}"/q
        files = [path/f"done-{j:03}.json" for j in range(N//BATCH)]
        if not all(x.is_file() for x in files):
            continue
        marks = [load(x) for x in files]
        require(all(m["offset"]==i*BATCH and m["key"]==q and m["calls"]>0 and m["seconds"]>0 and
                    isfinite(m["seconds"]) and m["id"]==marks[0]["id"] for i,m in enumerate(marks)),
                "inconsistent development batch")
        by[q] = [sum(m["seconds"] for m in marks),sum(m["calls"] for m in marks)]
    return by


def estimate(by,minutes,margin):
    require(by and minutes>0 and 0<=margin<1 and isfinite(minutes),"need development timings and a budget")
    require(all(n>0 and s>0 and isfinite(n/s) for s,n in by.values()),"bad timings")
    use = Counter(proxy(k) for _,k in groups())
    missing = sorted(set(use)-set(by))
    require(set(by)<=set(use),"unexpected policy timing")
    all_secs = [s/N for s,n in by.values()]
    all_calls = [n/N for s,n in by.values()]
    # The most recently measured two policies reflect current host speed.
    latest = [q for q in ("mirror-B","visible-B","focus-deck","deck-B","deck-E") if q in by][-2:] or list(by)[-2:]
    latest_sps = sum(by[q][1] for q in latest)/sum(by[q][0] for q in latest)
    observed = sum(c*(by[k][0]/N if k in by else median(all_secs)) for k,c in use.items())
    steps = sum(c*(by[k][1]/N if k in by else median(all_calls)) for k,c in use.items())
    seconds = max(observed,steps/latest_sps)
    size = min(SIZES["test"],int(minutes*60*(1.-margin)/(seconds*BATCH))*BATCH)
    return dict(policies=sum(use.values()),blocks=N//BATCH,measured=len(by),missing=missing,latest=latest,
                per_seed=seconds,observed=observed,estimated_steps=steps,recent_sps=latest_sps,
                size=size,trials=size*sum(use.values()),minutes=size*seconds/60,
                full_minutes=SIZES["test"]*seconds/60)


def display(x):
    print(f"每个独立种子评测 {x['policies']} 份策略。已读取 {x['measured']} 份开发计时。")
    if x["missing"]:
        print("尚无计时，按中位数估算　"+"、".join(x["missing"]))
    print("速度参照　"+"、".join(x["latest"])+f"　每秒 {x['recent_sps']:.1f} 次决策")
    print(f"一套相同开局约 {x['per_seed']:.1f} 秒，容量上限预计 {x['full_minutes']/60:.2f} 小时。")
    if x["size"]:
        print(f"可参考的规模为 {x['size']} 个种子、{x['trials']:,} 局，预计采样 {x['minutes']/60:.2f} 小时。")
    else:
        print("给出的预算不足以覆盖所有策略的一个批次。")
    print("这是单宿主采样估计。启动、等待内存、统计、复放和发布需要另留时间。未读取留出成绩或更改登记。")


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--minutes",type=float,required=True)
    p.add_argument("--margin",type=float,default=.12)
    a = p.parse_args()
    display(estimate(times(a.out),a.minutes,a.margin))
