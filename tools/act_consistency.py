"""Descriptive repeatability diagnostics of locked agents on two disjoint panels. No pooled estimates."""
import argparse
from collections import Counter
from statistics import median

import act_cross as x
import act_factor as f
from act_base import ROOT,digest,load,require
from act_robust import BOSSES,movement
from act_report import rate,show,data_file
from act_encounter_report import describe
from act_confirm_report import interval,verdict
from act_seat_panel import keep

OUT = ROOT/"docs/results-acts"
KEYS = ("deck-E","rest-combat","vs-early")
PAIRS = (KEYS[:2],KEYS[1:])
COHORT = ("遭遇测试及补充","药水与选牌复验")


def failure(r):
    if r["enter"]:
        return "after"
    if r["boss"]:
        return "boss"
    return r["outcome"] if r["outcome"] in ("normal","elite") else "other"


def attrition(rows):
    n = len(rows)
    result = describe(rows)
    exp = sum(r["fight2"] for r in rows)
    failed = Counter(failure(r) for r in rows)
    require(n==sum(failed.values()) and failed["after"]==result["enter"] and
            failed["boss"]+result["enter"]==result["boss"],"inconsistent entries")
    per = 128
    require(n and n%per==0 and [r["index"] for r in rows]==list(range(n)) and
            all(r["priority"]==r["index"]%2 for r in rows),"incomplete subgroups")
    chunks = [sum(r["enter"] for r in rows[i:i+per]) for i in range(0,n,per)]
    by_seat = [sum(r["enter"] for r in rows[s::2]) for s in range(2)]
    require(sum(by_seat)==sum(chunks)==result["enter"],"overlapping subgroups")
    denied = Counter()
    for r in rows:
        final = set(r["last_enemy"].split("+"))
        if failure(r)=="elite":
            for cue in ("PHROG_PARASITE","PHANTASMAL_GARDENER"):
                denied[cue] += int(cue in final)
        if r["enter"] and not r["both2"]:
            denied["TUNNELER"] += int("TUNNELER" in final)
    return dict(n=n,entry=result["rate"],seen=result["boss"],cleared=result["enter"],
                conditional=result["conditional"],fight2=exp,first2=result["first2"],both2=result["both2"],
                act3=result["act3"],win=result["win"],best=result["best"],bosses=result["bosses"],
                death=failed,spread=chunks,priority=by_seat,targets=denied)


def switches(a,b,t):
    d = movement(a,b,"enter")
    eff = t["effect"]
    require(d["p"]==t["p"] and d["gain"]==eff["improved"] and d["loss"]==eff["regressed"] and
            d["n"]==eff["n_seeds"] and abs(d["points"]-eff["change"]*100)<1e-10,"mismatched comparison")
    def missed(losers,winners):
        names = Counter(failure(l) for l,w in zip(losers,winners,strict=True) if l["enter"]<w["enter"])
        return [names[k] for k in ("normal","elite","other","boss")]
    gained = missed(a,b)
    dropped = missed(b,a)
    require(sum(gained)==d["gain"] and sum(dropped)==d["loss"],"unexplained flips")
    return dict(gained=gained,dropped=dropped,effect=eff,adjusted=t["adjusted"],positive=t["positive"])


def evaluate():
    identity,prev,_,_,_ = x.binding()
    old = load(x.TARGET/"test.json")
    prior = x.validate(old,identity,prev)
    ref = f.study()[0]
    curr = load(f.TARGET/"test.json")
    newer = f.validate(curr,ref)
    require(load(f.PLAN)["design"]["deployment"]==load(x.e.TEST)["identity"],"different deployment")
    cases = {}
    seen = set()
    for label,rows,doc,folder in zip(COHORT,(prior,newer),(old,curr),(x.TARGET,f.TARGET),strict=True):
        stats = load(folder/"effects.json")
        require(doc["id"]==stats["id"] and doc["digest"]==stats["source"],"outside study")
        starts = {r["seed"] for r in rows[KEYS[0]]}
        require(len(starts)==len(rows[KEYS[0]]) and seen.isdisjoint(starts),"duplicate starts")
        seen.update(starts)
        groups = {k:attrition(rows[k]) for k in KEYS}
        pairs = []
        for a,b in PAIRS:
            tests = [v for v in stats["pairs"].values() if (v["a"],v["b"])==(a,b)]
            require(len(tests)==1,"missing predeclared test")
            pairs.append(switches(rows[a],rows[b],tests[0]))
        cases[label] = dict(source=doc["digest"],groups=groups,pairs=pairs)
    return cases


def report(cases):
    lines = ["# 换一批开局，双猎手能稳定通过第一幕吗","",
             "标准 A10，原路线策略 `rest-combat` 使用药水与奖励选牌、资源整备、新休息处和五种战斗专训。"
             "`vs-early` 在此基础上再换新路线。`deck-E` 是先前练过首领和第二幕的参照。"
             "两批均从正式开局打到自然胜负，权重相同。第一批的补充组沿用原开局，第二批完全独立。"
             "这里分批复核已经登记的两项变化，其他拆分只用来定位失败位置。没有合并分母、重训或挑选权重。","",
             "## 最重要的结果","",
             "| 开局 | 策略 | 看到首领 | 实际进二幕和 Wilson 95% 区间 | 二幕首战胜 | 二幕连赢两战 | 到第三幕 | 通关 | 最远层 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,panel in cases.items():
        for k,g in panel["groups"].items():
            lines.append(f"| {name} | {k} | {g['seen']} | {interval(g['entry'])} | {g['first2']} | "
                         f"{g['both2']} | {g['act3']} | {g['win']} | {g['best']} |")
    lines += ["","二幕连赢两战要求赢下实际遇到的前两场战斗。按各批已经过幕的队伍算，`rest-combat` 的二幕连胜比例依次为 "+
              "、".join(interval(c["groups"]["rest-combat"]["conditional"]) for c in cases.values())+"。","",
              "## 过幕的净变化能否复现","",
              "| 改动 | 批次 | 新增 | 失去 | 净变化和 95% 区间，百分点 | 校正 p | 判断 |",
              "|---|---|---:|---:|---:|---:|---|"]
    for j,(a,b) in enumerate(PAIRS):
        for name,panel in cases.items():
            t = panel["pairs"][j]
            lines.append(f"| {a} → {b} | {name} | {sum(t['gained'])} | {sum(t['dropped'])} | "
                         f"{show(t['effect'])} | {t['adjusted']:.4g} | {verdict(t)} |")
    lines += ["","第一项同时增加资源整备、新休息处和五种战斗专训。第二项只改路线。"
              "每个开局的两局配对重抽 5,000 次得到差值的单项区间。校正 p 沿用对应方案的五项 Holm 校正，"
              "第一批九项一起校正的结果见[补充报告](../results-acts-cross/)。","",
              "## 没过第一幕时卡在哪里","",
              "| 开局 | 策略 | 首领前普通战 | 首领前精英 | 首领前其他 | 已见首领未进二幕 | 已过幕 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name,panel in cases.items():
        for k,g in panel["groups"].items():
            v = Counter(g["death"])
            lines.append(f"| {name} | {k} | {v['normal']} | {v['elite']} | {v['other']} | {v['boss']} | {v['after']} |")
    lines += ["","对 `rest-combat` 单看本次针对性训练的敌人。下面的战败数只数结束整局的最后一战，不能拿来估计单次遇敌胜率。",""]
    for name,panel in cases.items():
        g = panel["groups"]["rest-combat"]
        hits = Counter(g["targets"])
        lines += [f"- {name}见首领前输给精英 {g['death'].get('elite',0)} 局。"
                  f"其中异蛙寄生虫 {hits['PHROG_PARASITE']} 局、花园幽灵鳗 {hits['PHANTASMAL_GARDENER']} 局。"
                  f"进二幕后未连赢两战 {g['cleared']-g['both2']} 局，其中地道虫 {hits['TUNNELER']} 局。"]
    lines += ["","| 第一幕首领 | "+" | ".join(cases)+" |","|---|---:|---:|"]
    bosses = [v["groups"]["rest-combat"]["bosses"] for v in cases.values()]
    for enemy in sorted(set().union(*bosses)):
        def count(v):
            won,n = v.get(enemy,(0,0))
            return f"{won}/{n}（{won/n:.1%}）" if n else "未遇到"
        lines.append(f"| {BOSSES.get(enemy,enemy)} | "+" | ".join(map(count,bosses))+" |")
    lines += ["","上表只数 `rest-combat` 实际见到各类首领的队局，分别列出战胜数和遇到数。"
              "进入首领前的血量、牌组和遗物并未固定。不同首领的条件胜率不能直接用来判断更换策略的效果。","",
              "## 同一开局，一边过幕、另一边输在哪里","",
              "| 批次 | 改动 | 过幕的一方 | 另一方首领前普通战败 | 精英败 | 其他败 | 见首领后未过 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for name,panel in cases.items():
        for j,(a,b) in enumerate(PAIRS):
            for winner,field in ((b,"gained"),(a,"dropped")):
                line = panel["pairs"][j][field]
                lines.append(f"| {name} | {a} → {b} | {winner} | "+" | ".join(map(str,line))+" |")
    lines += ["","每一行只考虑一方过幕、另一方没能过幕的开局。两次走到首领时，准备状态可能已经不同。"
              "要单看敌人策略的局部变化，请看[同开场逐战核对](../results-acts-encounter/)。","",
              "## 不同开局之间的波动","",
              "| 批次 | 策略 | 甲优先时通过 | 乙优先时通过 | 组数 | 每 128 局最低 / 中位 / 最高过幕数 |",
              "|---|---|---:|---:|---:|---:|"]
    for name,panel in cases.items():
        for k,g in panel["groups"].items():
            v = g["spread"]
            a,b = g["priority"]
            lines.append(f"| {name} | {k} | {a}/{g['n']//2} | {b}/{g['n']//2} | {len(v)} | "
                         f"{min(v)} / {median(v):g} / {max(v)} |")
    lines += ["","按公开种子原顺序连续分组，每组 128 个不同开局。双方优先权按开局编号交替，"
              "两种优先权下的开局不同。表格只反映这组权重在不同开局上的波动，不能估计交换行动顺序或重复训练的效果。","",
              "用 `python -B -S tools\\act_consistency.py` 从公开成绩复算。","",
              "[第一批原测试](../results-acts-encounter/) · [同开局补充](../results-acts-cross/) · "
              "[第二批独立测试](../results-acts-factor/) · [分组数据](repeatability.json)",""]
    return "\n".join(lines).encode("utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    data = evaluate()
    keep(OUT/"REPEATABILITY.md",report(data),a.write)
    keep(OUT/"repeatability.json",data_file(data),a.write)
    print("PASS two disjoint test cohorts, repeated deployments and stage-specific losses",digest(data))
