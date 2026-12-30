"""Account for full games, replayed actions and time using the existing public receipts."""
import argparse
from collections import Counter
from math import isfinite
from act_base import ROOT, MODE, load, require
from act_plan import STREAMS
from act_report import TARGET, data_file
from act_audit import read_scores, FOLDERS
from mode_probe import ZERO

MODEL = ROOT/"models/acts-v2"
PHASES = (
    ("合并策略采集训练库",("bank",)),
    ("三条训练流，通用战斗",tuple(f"{i}/climb/final" for i in STREAMS)),
    ("三条训练流，第一幕首领",tuple(f"{i}/boss/final" for i in STREAMS)),
    ("三条训练流，补充开局",tuple(f"{i}/scout/summary" for i in STREAMS)),
    ("三条训练流，第二幕开头",tuple(f"{i}/early/final" for i in STREAMS)),
    ("续训，首领前战斗",("continue/climb/final",)),
    ("续训，第一幕首领",("continue/boss/final",)),
    ("续训，第二幕开头",("continue/early/final",)),
    ("首领前选牌与整备",("ready",)),
    ("自模仿，第一幕首领",("rescue/boss",)),
    ("自模仿，第二幕开头",("rescue/early",)),
    ("首领成对扰动",("mirror",)),
    ("修正敌人血量回报",("visible/final",)),
    ("单独续训选牌",("focus",)),
    ("新牌组，首领开局采集",("adapt/bank-boss",)),
    ("新牌组，首领专训",("adapt/boss/final",)),
    ("新牌组，第二幕开局采集",("adapt/bank-early",)),
    ("新牌组，第二幕专训",("adapt/early/final",)),
)
TITLES = {"":"主实验","path":"选路","continue":"续训","ready":"首领前整备","rescue":"自模仿",
          "mirror":"成对扰动","visible":"回报修正","focus":"单练选牌","adapt":"适应新牌组"}


def record(k):
    v = load(MODEL/(k+".json"))
    blocks = v["batches"] if k=="bank" else v["proof"]
    total = Counter()
    for block in blocks:
        c = block[1]
        require(c["mode"]==MODE and c["teams"]==c["wins"]+c["deaths"] and c["decisions"]>=c["teams"]>0
                and all(c[z]==0 for z in ZERO),"unclean native collection")
        total.update(teams=c["teams"],steps=c["decisions"])
    seconds = sum(b[2] for b in blocks) if k=="bank" else v["seconds"]
    if isinstance(seconds,list):
        require(len(seconds)==len(blocks) and all(x>0 for x in seconds),"missing collection times")
        seconds = sum(seconds)
    require(isfinite(seconds) and seconds>0,"missing runtime")
    total.update(seconds=seconds)
    if k.startswith("adapt/bank-"):
        require(len(v["rows"])==total["teams"] and sum(x[2] for x in v["rows"])==total["steps"],
                "different training source bank")
    else:
        g = v.get("totals",v.get("games"))
        require(all(g[t]==total[t] for t in ("teams","steps")),"different training totals")
        total.update(prefix=g.get("prefix",0))
    require(0<=total["prefix"]<=total["steps"],"prefix accounting")
    return total


def training():
    groups = {}
    claimed = set()
    for label,keys in PHASES:
        t = Counter(teams=0,steps=0,prefix=0,seconds=0.)
        for k in keys:
            require(k not in claimed,"double counting")
            claimed.add(k)
            t.update(record(k))
        groups[label] = dict(t)
    return groups


def evaluation():
    scores,n,split = read_scores(False)
    audit = load(TARGET/"audit/counters.json")
    require(audit["n"]==n and audit["split"]==split and
            audit["sources"]=={k:doc["digest"] for k,doc in scores.items()},"different action audit")
    groups = {}
    for folder,policies,_ in FOLDERS:
        z = Counter(teams=0,steps=0,prefix=0,seconds=0.)
        for name in policies:
            g = audit["groups"][name]
            require(g["steps"]==sum(x["steps"] for x in scores[name]["rows"]) and g["teams"]==n
                    and isfinite(g["seconds"]) and g["seconds"]>0,"different evaluation counts")
            z.update(teams=n,steps=g["steps"],seconds=g["seconds"])
        groups[TITLES[folder]] = dict(z)
    require(sum(v["teams"] for v in groups.values())==n*len(scores),"test coverage")
    return groups


def total(groups):
    t = Counter()
    for v in groups.values():
        t.update(v)
    return dict(t)


def table(groups):
    lines = ["| 阶段 | 完整队局 | 受理决策 | 其中复放前缀 | 计时分钟 | 步/秒 |",
             "|---|---:|---:|---:|---:|---:|"]
    for label,v in [*groups.items(),("合计",total(groups))]:
        lines.append(f"| {label} | {v['teams']:,} | {v['steps']:,} | {v.get('prefix',0):,} | "
                     f"{v['seconds']/60:,.1f} | {v['steps']/v['seconds']:.1f} |")
    return lines


def render(train,test):
    t,e = total(train),total(test)
    lines = ["# 本轮用了多少算力","",
             f"训练阶段含开局采集共 {t['teams']:,} 局、{t['steps']:,} 次受理决策。"
             f"其中有 {t['prefix']:,} 次（{t['prefix']/t['steps']:.1%}）用于沿原始操作重新走到目标战。"
             "正式推理从第一层开始，每个合法决策按当下局面重新打分。","",
             f"正式评测有 {e['teams']:,} 个策略与种子组合、{e['steps']:,} 次受理决策。"
             f"完整批次计时合计 {e['seconds']/3600:.2f} 小时，平均每秒 {e['steps']/e['seconds']:.1f} 步。"
             "两席各操作一次计两步，整支队伍只计一局。","",
             "## 训练和开局采集","",
             "以下包括同一开局重试、参照局和只采集开场的对局。它们可能使用同一个种子。受理决策涵盖整局，"
             "其中只有目标阶段的一部分决定用于学习。选路拟合复用合并策略的采集记录，没有额外增加对局。","",
             *table(train),"",
             "## 留出评测","",*table(test),"",
             "## 怎样读计时","",
             "- 同一台电脑仅运行一个低优先级离线宿主，策略在 CPU 上单线程前向。计时取各自已完整落盘的批次，"
             "用总步数除以总秒数。阶段间的等待、重新启动、发布、开发集、复盘与分席复验不计入。"
             "这些时间不能直接当成从开始到交付的墙钟耗时。",
             "- 训练计时按各阶段回执的秒数汇总。首领与第二幕的定向训练包含按真实操作前缀复放的时间，"
             "复放中已经确定的动作不算作新的采样决策。自模仿采用采集秒数，不计另行拟合示范的耗时。",
             "- 单练选牌时一次已完成的批次含长时间停顿，这里按原始计时保留。"
             "用该行估算连续训练速度会明显偏低。"
             "第 50 轮的未完成尝试未并入计数，详见[逐轮计时与恢复](../ACTS-TIMING.md)。",
             "- 只计算修复后的本轮实验。父模型、独立药水和选牌模型之前的训练，旧版宿主的排查与重跑均不计入。",
             "","[每组数据](cost.json) · [逐步复核](audit/README.md) · [训练回执](../../models/acts-v2/) · "
             "[分机重跑](../COOP.md#两台电脑各复现-16-份策略)",""]
    return "\n".join(lines).encode("utf-8")


def export(write=False):
    a,b = training(),evaluation()
    for name,blob in (("cost.json",data_file(dict(training=a,test=b))),("COST.md",render(a,b))):
        f = TARGET/name
        if write and not f.exists():
            f.write_bytes(blob)
        require(f.read_bytes()==blob,"different compute report")
    print("PASS activity totals",total(a),total(b))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--training-only",action="store_true")
    a = p.parse_args()
    if a.training_only:
        require(not a.write,"need test audit before writing")
        print("\n".join(table(training())))
    else:
        export(a.write)
