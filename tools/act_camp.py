"""Check whether upgrade options are explored and whether they survive greedy deployment."""
import argparse
from collections import Counter
from pathlib import Path

from act_base import agreement, digest, headroom, load, read_rows, require, token
from act_prep_spec import DEST, LANES, N, indices
from act_report import TARGET, data_file
from stock_scoring import verify_native

OUT = TARGET/"audit"
FIELDS = ("menus","sampled","heal","smith","mend","other","empty","by0","by1")
LABELS = ("control","sample")
EVAL = ("long-E","ready-deck","ready-camp","ready-both","deck-E")
SMITH = "CHOOSE_OPTION/REST_OPTION/SMITH"


def choices(r):
    last = next((f["step"] for f in r["fights"] if f["act"]==1 and f["room"]=="Boss"),r["steps"])
    applied = dict(r["prep"])
    c = Counter(dict.fromkeys(FIELDS,0))
    for m in r["menu"]:
        if m["act"]!=1 or m["step"]>=last or m["kind"]!="REST" or SMITH not in m["options"]:
            continue
        selected = m["move"]
        seat = m["seat"]
        require(seat in (0,1) and selected in m["options"],"unrecognized camp choice")
        mode = selected.split("/")[-1].lower()
        c["menus"] += 1
        c[mode if mode in ("heal","smith","mend") else "other"] += 1
        c["empty"] += int(mode=="heal" and m["after_hp"]<=m["hp"])
        c["sampled"] += int(applied.get(m["step"])=="resources")
        c[f"by{seat}"] += 1
    return c


def gather(out,study):
    folder = out/"ready/learn"
    parts = []
    for t,proof in enumerate(study["proof"]):
        headroom(out)
        mark = load(folder/f"done-{t:03}.json")
        block = agreement(folder,mark)
        rows = read_rows(block/"games.jsonl.gz")
        require(mark["epoch"]==t and mark["study"]==study["study"] and mark["line"]==study["curve"][t]
                and mark["after"]==proof[2] and digest([x["trace"] for x in rows])==proof[0],
                "different preparation batch")
        verify_native(block,rows,[proof[1]])
        counters = {k:Counter() for k in LABELS}
        expected = [(i,j) for i in indices(t) for j in range(LANES)]
        for (i,lane),r in zip(expected,rows,strict=True):
            require((r["seed"],r["index"],r["lane"],r["version"],r["split"],r["ascension"])==
                    (token("train",i),i,lane,t,"train",10),"different training group")
            counters["sample" if lane else "control"].update(choices(r))
        parts.append(counters)
        if (t+1)%16==0:
            print("Checked",t+1,"of",N,"training batches",flush=True)
    return dict(source=digest(study),epochs=parts)


def validate(obj,study):
    require(set(obj)=={"source","epochs"} and obj["source"]==digest(study)
            and len(obj["epochs"])==len(study["curve"])==N,"wrong training run")
    for data,line in zip(obj["epochs"],study["curve"],strict=True):
        require(set(data)==set(LABELS),"missing training arm")
        for k,row in data.items():
            require(set(row)==set(FIELDS) and all(type(x) is int and x>=0 for x in row.values()) and
                    row["menus"]==row["by0"]+row["by1"]==sum(row[a] for a in ("heal","smith","mend","other"))
                    and row["empty"]<=row["heal"] and row["sampled"]<=row["menus"]
                    and row["sampled"]<=(line["games"]["resources"] if k=="sample" else 0),"inconsistent prompts")


def sums(obj,key,start=0,stop=N):
    c = Counter()
    for epoch in obj["epochs"][start:stop]:
        c.update(epoch[key])
    return c


def render(obj,audit):
    s,c = (sums(obj,k) for k in ("sample","control"))
    selected = [j+1 for j,e in enumerate(obj["epochs"]) if e["sample"]["smith"]]
    def row(name,v):
        return f"| {name} | "+" | ".join(str(v[k]) for k in FIELDS[:7])+" |"
    lines = ["# 休息处有升级选项，模型会选吗","",
             "只看第一幕首领前，同时存在升级选项的休息处提示。每次由当前席作一次选择，"
             "同队、同一休息处可能有多次提示。点升级只表示接受这个选项。若后续另有选卡提示，不重复计入。","",
             "## 训练时","",
             "使用最初联合训练战后选牌、休息处和商店的 96 轮。每轮 8 个训练开局，"
             "每个开局各跑一次冻结参照和三次采样。参照不在菜单采样。"
             "学习提示数是表中实际计入该阶段 PPO 的次数。空疗是自疗后本席生命没有增加。","",
             "| 训练轮次 | 有升级选项 | 学习提示数 | 自疗 | 选升级 | 帮队友 | 其他 | 空疗 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|",row("冻结参照",c)]
    for j in range(0,N,16):
        lines.append(row(f"采样 {j+1} 至 {j+16}",sums(obj,"sample",j,j+16)))
    lines += [row("采样合计",s),""]
    if selected:
        lines += [f"采样中有 {len(selected)} 轮至少一次选择升级，最后一次发生在第 {selected[-1]} 轮。"
                  f"全部 {s['menus']:,} 次可升级提示中，第一席收到 {s['by0']:,} 次，第二席收到 {s['by1']:,} 次。",""]
    lines += ["## 独立开局，单步贪心","",
              "| 策略 | 有升级选项 | 自疗 | 选升级 | 其他 | 空疗 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k in EVAL:
        g = Counter(audit["groups"][k])
        lines.append(f"| {k} | {g['camp']} | {g['heal']} | {g['smith']} | "
                     f"{g['camp']-g['heal']-g['smith']} | {g['no_gain']} |")
    lines += ["","## 能说明什么","",
              "训练时存在探索，不代表最终评分会让升级排在首位。原实验使用整队回报，"
              "同一局中还会调整拿牌和购物，不能直接按是否选择升级分组来判断升级的因果效果。"
              "在相同开场分别尝试不同休息处动作需要另做训练对照。","",
              "公开脚本核对计数、训练轮次和来源摘要。每次选择的原始回执留在本机。"
              "训练分母为重复对局的提示，正式评测的分母为每份策略各 640 局中的提示。","",
              "[逐轮计数](camp.json) · [完整动作审计](README.md) · [整备消融](../../results-acts-ready/README.md) · "
              "[早期两种治疗对照](../../REST.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(src=None):
    study = load(DEST)
    audit = load(OUT/"counters.json")
    require(audit["split"]=="test" and audit["n"]==640,"need official action counts")
    obj = gather(src,study) if src else load(OUT/"camp.json")
    validate(obj,study)
    for name,blob in (("camp.json",data_file(obj)),("CAMP.md",render(obj,audit))):
        f = OUT/name
        if src and not f.exists():
            f.write_bytes(blob)
        require(f.read_bytes()==blob,"different camp report")
    print("PASS",len(obj["epochs"]),"preparation epochs",sums(obj,"sample"))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
