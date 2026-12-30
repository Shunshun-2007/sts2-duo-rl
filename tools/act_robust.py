"""Secondary diagnostics on the fixed scores. Holm family is limited to raw-action comparisons."""
import argparse
from collections import Counter
from statistics import median
from act_audit import comparisons, read_scores
from act_base import require
from act_report import TARGET, data_file
from act_stability import exact
from act_scores import aligned

CONTEXT = ("long-E","ready-deck","ready-both","deck-E")
BOSSES = {
    "CEREMONIAL_BEAST":"仪式兽",
    "KIN_FOLLOWER+KIN_FOLLOWER+KIN_PRIEST":"同族神官和两名信徒",
    "LAGAVULIN_MATRIARCH":"乐加维林族母",
    "SOUL_FYSH":"灵魂异鱼",
    "VANTOM":"墨影幻灵",
    "WATERFALL_GIANT":"瀑布巨兽",
}


def holm(values):
    require(values and all(0<=x<=1 for x in values),"invalid p values")
    out = [0.]*len(values)
    prior = 0.
    for rank,i in enumerate(sorted(range(len(values)),key=values.__getitem__)):
        prior = max(prior,min(1.,values[i]*(len(values)-rank)))
        out[i] = prior
    return out


def movement(a,b,metric):
    c = Counter()
    for x,y in zip(a,b,strict=True):
        require(all(x[k]==y[k] for k in ("seed","index","priority")),"different starts")
        c[x[metric],y[metric]] += 1
    add,drop = c[0,1],c[1,0]
    require(sum(c.values())==len(a)>0,"empty or unmatched comparison")
    return dict(n=len(a),kept=c[1,1],gain=add,loss=drop,neither=c[0,0],
                points=(add-drop)*100/len(a),p=exact(add,drop))


def tests(runs):
    entries = []
    for (a,b),scope in comparisons(runs).items():
        metric = "both2" if scope=="early" else "enter"
        if scope in ("early","boss"):
            aligned(runs[a],runs[b],scope)
        m = movement(runs[a],runs[b],metric)
        entries.append(dict(a=a,b=b,scope=scope,metric=metric,**m))
    for item,p in zip(entries,holm([e["p"] for e in entries]),strict=True):
        item["adjusted"] = p
    return entries


def split(group):
    require(group,"empty policy scores")
    by_foe = {}
    for foe in sorted({x["boss_enemy"] for x in group if x["boss"]}):
        subset = [x for x in group if x["boss_enemy"]==foe]
        lost = [x for x in subset if not x["boss_win"]]
        by_foe[foe] = dict(appear=len(subset),lost=len(lost),won=len(subset)-len(lost),
                          entry_hp=median(x["boss_hp"] for x in subset),
                          rounds=median(x["boss_turns"] for x in lost) if lost else None)
    before = Counter(x["outcome"] for x in group if not x["boss"])
    reached = sum(v["appear"] for v in by_foe.values())
    lost = sum(v["lost"] for v in by_foe.values())
    passed = sum(x["enter"] for x in group)
    other = reached-lost-passed
    require(reached+sum(before.values())==len(group) and other>=0,"missing first-act exits")
    return dict(n=len(group),before=dict(before),reached=reached,lost=lost,other=other,
                passed=passed,foes=by_foe)


def boss_changes(a,b):
    aligned(a,b,"boss")
    groups = {}
    for k in sorted({x["boss_enemy"] for x in a if x["boss"]}):
        rows = [(x,y) for x,y in zip(a,b,strict=True) if x["boss_enemy"]==k]
        left,right = zip(*rows,strict=True)
        m = movement(left,right,"enter")
        groups[k] = {field:m[field] for field in ("n","kept","gain","loss","neither")}
    check = movement(a,b,"enter")
    for field in ("kept","gain","loss"):
        require(sum(v[field] for v in groups.values())==check[field],"non-boss outcome changed")
    return groups


def compute(runs):
    counts = {k:split(runs[k]) for k in CONTEXT}
    arms = tests(runs)
    flips = {p["b"]:boss_changes(runs[p["a"]],runs[p["b"]]) for p in arms if p["scope"]=="boss"}
    return dict(comparisons=arms,exits=counts,same_openings=flips)


def name(k):
    return BOSSES.get(k,k)


def render(obj):
    comparisons_ = obj["comparisons"]
    e = obj["exits"]
    n = e["deck-E"]["n"]
    m = len(comparisons_)
    lines = ["# 哪些改动有把握，哪些仍需复验","",
             f"同一批 {n} 个双静默猎手标准 A10 开局。这里做两项补充检查，按敌人核对首领专训的胜负变化，"
             "再考虑一次比较多项改动带来的偶然波动。只使用已公布的成绩，不调整权重。","",
             "## 第一幕有多少局倒在路上，多少局输给首领","",
             "每一行独立计数。路上三列、输给首领、赢后未过幕、进入第二幕相加等于全部开局。"
             "尚未发生的首领战不计作首领战败。","",
             "| 策略 | 普通战 | 精英 | 路上其他 | 输给首领 | 赢后未过幕 | 进入第二幕 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k,v in e.items():
        prior = Counter(v["before"])
        other = sum(prior.values())-prior["normal"]-prior["elite"]
        lines.append(f"| {k} | {prior['normal']} | {prior['elite']} | {other} | "
                     f"{v['lost']} | {v['other']} | {v['passed']} |")
    lines += ["","## 每种首领有什么差别","",
              "各项均为实际打赢局数 / 遇到局数。这四项策略依次为沿新路线续训、加选牌、"
              "在选牌上加休息处和商店、只在选牌上重练两段战斗。最后两项是不同分支。","",
              "| 开场阵容 | "+" | ".join(CONTEXT)+" |","|---|"+"---:|"*len(CONTEXT)]
    foes = sorted({enemy for t in e.values() for enemy in t["foes"]})
    for foe in foes:
        cells = []
        for k in CONTEXT:
            item = e[k]["foes"].get(foe)
            cells.append(f"{item['won']} / {item['appear']}" if item else "—")
        lines.append(f"| {name(foe)} | "+" | ".join(cells)+" |")
    lines += ["","选牌和整备会改变抵达首领的队伍、牌组与生命。下表只看同一首领开局，逐对核对进入该战的全部操作和观察摘要。"
              "每格为新过幕局数 / 失去的过幕局数。零比零也可能是双方全败。"
              "完整表格及入场生命、败局回合数中位数见[数据](robustness.json)。","",
              "| 对照 → 换首领权重 | "+" | ".join(map(name,foes))+" |","|---|"+"---:|"*len(foes)]
    for pair in comparisons_:
        if pair["scope"]!="boss":
            continue
        group = obj["same_openings"][pair["b"]]
        cells = [f"{group[k]['gain']} / {group[k]['loss']}" if k in group else "—" for k in foes]
        lines.append(f"| {pair['a']} → {pair['b']} | "+" | ".join(cells)+" |")
    lines += ["","## 多个改动放在一起比较，证据有多强","",
              f"以下只纳入[逐步核对](audit/README.md)里的全部 {m} 对策略。只换第二幕战斗时看能否连赢开头两战，"
              "其余看能否通过第一幕。以全部开局为分母，新增和失去按同一开局配对。"
              "差值的单位是百分点。该表是事后诊断，不替代[原先登记的主比较](README.md)。","",
              "每对使用精确双侧 McNemar 检验。没有胜负翻转时保守记 p 为 1，一同计入 Holm 校正。"
              f"最后一列同时考虑这 {m} 项比较，按校正值从小到大排列。该校正不覆盖其他指标、按敌人拆分的描述或三份训练流的合并比较。"
              "即使校正值小于 0.05，也只反映这批开局与现有权重，没有涵盖重新训练的波动。","",
              "| 对照 → 新策略 | 指标 | 新增 | 失去 | 差值 | 双侧 p | Holm 校正后 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for p in sorted(comparisons_,key=lambda v:(v["adjusted"],v["p"])):
        metric = "二幕连胜" if p["metric"]=="both2" else "过幕"
        lines.append(f"| {p['a']} → {p['b']} | {metric} | {p['gain']} | {p['loss']} | "
                     f"{p['points']:+.2f} | {p['p']:.4g} | {p['adjusted']:.4g} |")
    lines += ["","当翻转很少时，精确检验与重抽得到的区间可能给出不同印象。"
              "校正后没有足够证据区分两组，仍然可能存在实际增益或损失。","",
              "[训练流程](../ACTS.md) · [沿途增益](JOURNEY.md) · [三条训练流的一致性](STABILITY.md) · "
              "[第二幕按敌人复核](audit/ENCOUNTERS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(write=False):
    data,n,_ = read_scores(False)
    obj = compute({k:v["rows"] for k,v in data.items()})
    require(len(obj["comparisons"])==37,"changed comparison family")
    for file,blob in (("robustness.json",data_file(obj)),("ROBUSTNESS.md",render(obj))):
        path = TARGET/file
        if write and not path.exists():
            path.write_bytes(blob)
        require(path.read_bytes()==blob,"different sensitivity analysis")
    print("PASS",n,"matched seeds, Holm family of",len(obj["comparisons"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    export(parser.parse_args().write)
