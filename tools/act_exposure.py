"""How many distinct seeds, exact prefixes and opportunities to compare outcomes did PPO see?"""
import argparse
from collections import Counter
from pathlib import Path
from act_base import ROOT,load,require,agreement,read_rows,digest,atomic,token
from act_proof import RELEASE,valid_hash,read_head
from act_plan import STREAMS,BLOCK,LANES,training
from act_continue import BUNDLE,REP,publish,reserve

TARGET = ROOT/"docs/ACTS-EXPOSURES.md"
REPS = (*STREAMS,REP)
GOALS = ("boss","early")


def folders(out,rep,goal):
    if rep==REP:
        return out/"continue/learn"/goal,BUNDLE/goal
    return out/"learn"/str(rep)/goal,RELEASE/str(rep)/goal


def collect(local,record):
    rep,goal = record["rep"],record["goal"]
    groups = []
    for j,proof in enumerate(record["proof"]):
        mark = load(local/f"done-{j:03}.json")
        require(mark["study"]==record["study"] and mark["first"]==j*BLOCK and mark["after"]==proof[2],
                "different training evidence")
        rows = read_rows(agreement(local,mark)/"games.jsonl.gz")
        require(digest([r["trace"] for r in rows])==proof[0],"episodes changed")
        for pos in range(0,len(rows),LANES[goal]):
            part = rows[pos:pos+LANES[goal]]
            i = part[0]["index"]
            opening,outcomes,traces = None,[],[]
            for lane,r in enumerate(part):
                require(r["index"]==i and r["lane"]==lane and r["replica"]==rep and r["target"]==goal and
                        r["split"]=="train" and r["seed"]==token("train",i),"mixed lanes")
                targets = [(k,f) for k,f in enumerate(r["fights"]) if
                           (f["act"]==1 and f["room"]=="Boss" if goal=="boss" else f["act"]==2)]
                k,f = targets[0]
                prefix = r["starts"][k]["prefix"]
                require(f["step"]==r["prefix_actions"] and (opening is None or prefix==opening),"different opening")
                opening = prefix
                outcomes.append("".join("1" if f["status"]=="won" else "0" for k,f in targets[:(1 if goal=="boss" else 2)]))
                traces.append(r["trace"])
            groups.append([i,opening,outcomes,traces])
    return dict(study=record["study"],goal=goal,rep=rep,groups=groups)


def analyze(d,record):
    rep,goal = record["rep"],record["goal"]
    require(set(d)=={"rep","goal","study","groups"} and all(d[k]==record[k] for k in ("rep","goal","study")),
            "different study or phase")
    n = LANES[goal]
    counts,attempts = Counter(),Counter()
    successful,openings = set(),set()
    off = 0
    for j,p in enumerate(record["proof"]):
        refs = []
        for line in record["curve"][j*BLOCK:(j+1)*BLOCK]:
            g = line["games"]
            ids = set()
            seq = []
            for _ in range(g["teams"]//n):
                i,op,results,traces = d["groups"][off]
                off += 1
                require(type(i) is int and 0<=i<8192 and i not in ids and valid_hash(op) and
                        len(results)==len(traces)==n and all(valid_hash(t) for t in traces) and
                        all(1<=len(y)<=(1 if goal=="boss" else 2) and set(y)<=set("01") for y in results),
                        "invalid group")
                ids.add(i)
                openings.add((i,op))
                counts[i] += n
                if any(y[0]=="1" for y in results):
                    successful.add(i)
                attempts.update(groups=1,mixed=int(len({y[0] for y in results})>1),
                                first=sum(y[0]=="1" for y in results),both=results.count("11"))
                refs.extend(traces)
                seq.extend(results)
            require(len(seq)==g["teams"] and sum(map(len,seq))==g["attempts"] and
                    sum(y.count("1") for y in seq)==g["wins"],"group outcomes do not match the curve")
        require(digest(refs)==p[0],"changed order or training traces")
    require(off==len(d["groups"]) and len(counts)<=record["size"] and len(openings)<=record["starts"] and
            sum(counts.values())==record["totals"]["teams"],"exposure count mismatch")
    return dict(pool=record["size"],seeds=len(counts),starts=len(openings),teams=sum(counts.values()),
                successful=len(successful),max_repeat=max(counts.values()),**attempts)


def report(all_stats):
    lines = ["# 定向训练时，模型实际练到了多少种开局","",
        "以下都是训练数据，含重复尝试。来源种子指可抽到的原始队局。一个种子可通过不同操作到达几个开战状态。"
        "按完整前缀去重后，仍可多次练习同一开战状态。","",
        "| 训练流 | 范围 | 可用种子 | 抽到种子 | 不同开场 | 尝试 | 目标首战胜 | 曾胜种子 | 最多重复 | 同组有胜有败 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (rep,goal),v in all_stats.items():
        label = "首领" if goal=="boss" else "第二幕开局"
        row = " | ".join(str(v[k]) for k in ("pool","seeds","starts","teams","first","successful","max_repeat"))
        lines.append(f"| {rep} | {label} | {row} | {v['mixed']}/{v['groups']} |")
    lines += ["",
        "“曾胜种子”是至少打赢过一次目标首战的不同训练种子数。“最多重复”按同一种子总尝试次数计。"
        "“同组有胜有败”比较同一轮、同一开场的三次首领尝试或四次第二幕尝试。"
        "即使某组全败，剩余血量、战斗进度和后续得分仍可能提供训练信号。","",
        "第二幕成绩以第一场战斗取胜为本表的计数口径，完整训练成本另按目标战斗数统计。"
        "9911 是从 9901 出发的单条续训流。不同训练流使用相同的基线采集库，不能把本表各行当作独立样本相加。","",
        "使用 `python -B -S tools/act_exposure.py` 可核对每轮胜场、每个批次的训练轨迹摘要和表格。"
        "重新验证同开场、同一席与合法动作仍需本机原始记录。","",
        "[训练方法](ACTS.md) · [三条训练流](ACTS-TRAINING.md) · [留出成绩](results-acts/) · [续训成绩](results-acts-continue/)",""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    p.add_argument("--reps",nargs="+",type=int,choices=REPS,default=REPS)
    p.add_argument("--goals",nargs="+",choices=GOALS,default=GOALS)
    a = p.parse_args()
    lock,bank = training()
    stats = {}
    for rep in a.reps:
        if rep==REP:
            publish(lock,reserve(lock,bank)[0])
        for goal in a.goals:
            if rep!=REP:
                read_head(RELEASE,lock,rep,goal)
            local,dest = folders(a.export or Path("."),rep,goal)
            record = load(dest/"final.json")
            path = dest/"exposure.json"
            if a.export:
                data = collect(local,record)
                analyze(data,record)
                if not path.exists():
                    atomic(path,data)
                require(load(path)==data,"changed coverage")
            stats[rep,goal] = analyze(load(path),record)
            print(rep,goal,stats[rep,goal],flush=True)
    if tuple(a.reps)==REPS and tuple(a.goals)==GOALS:
        raw = report(stats).encode("utf-8")
        if a.export and not TARGET.exists():
            TARGET.write_bytes(raw)
        require(TARGET.read_bytes()==raw,"coverage table drift")


if __name__=="__main__":
    main()
