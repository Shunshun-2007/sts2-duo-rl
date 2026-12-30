"""Secondary contrasts along one prespecified deployment path. No model selection or fresh runs."""
import argparse
from collections import Counter
from act_base import require
from act_audit import read_scores
from act_report import TARGET,rate,confidence,data_file,show
from act_scores import contrast,aligned

# Keep one branch even when a different arm scores higher. This is a secondary view, not the primary test.
PATH = (
    ("base","原始策略"),
    ("merged","合并药水与选牌"),
    ("G-9901","加通用战斗"),
    ("B-9901","加第一幕首领专训"),
    ("E-9901","加第二幕开头两战专训"),
    ("P-9901","加第一幕选路"),
    ("long-G","按新路线续训沿途战斗"),
    ("long-B","续训第一幕首领"),
    ("long-E","续训第二幕开头两战"),
    ("ready-deck","只换首领前选牌"),
    ("deck-B","按新牌组重练首领"),
    ("deck-E","按新牌组重练第二幕"),
)
EXTRAS = (("base","potion"),("base","card"),("potion","merged"),("card","merged"),
          ("ready-deck","focus-deck"),("merged","deck-E"),("base","deck-E"))
ENDPOINTS = {"enter":"boss","both2":"fight2"}


def change(a,b,metric):
    """Partition flips by how far the failing policy got, without conditioning the measured effect."""
    exposure = ENDPOINTS[metric]
    c = Counter()
    require(len(a)==len(b)>0,"unequal panels")
    for x,y in zip(a,b,strict=True):
        require(all(x[k]==y[k] for k in ("seed","index","priority")) and
                all(r[metric]<=r[exposure] for r in (x,y)),"invalid seed pair or progression")
        if x[metric]==y[metric]:
            c["kept" if x[metric] else "neither"] += 1
        else:
            failed,side = (x,"gain") if y[metric] else (y,"loss")
            c[side+"_reached" if failed[exposure] else side+"_before"] += 1
    gain,loss = (c[q+"_reached"]+c[q+"_before"] for q in ("gain","loss"))
    require(sum(c.values())==len(a) and c["kept"]+gain==sum(r[metric] for r in b)
            and c["kept"]+loss==sum(r[metric] for r in a),"flip totals")
    return {k:c[k] for k in ("gain_before","gain_reached","loss_before","loss_reached","kept","neither")}


def calculate(runs):
    keys = [k for k,_ in PATH]
    n = len(runs[keys[0]])
    levels = {}
    for k in keys:
        g = runs[k]
        require(len(g)==n,"changed seed count")
        levels[k] = dict(boss=sum(r["boss"] for r in g),enter=rate(sum(r["enter"] for r in g),n),
                         fight2=sum(r["fight2"] for r in g),both2=rate(sum(r["both2"] for r in g),n),
                         floor=sum(r["floor"] for r in g)/n,best=max(r["floor"] for r in g))
    effects = []
    for x,y in [*zip(keys,keys[1:]),*EXTRAS]:
        a,b = runs[x],runs[y]
        if y in ("B-9901","long-B","deck-B") or (x=="deck-B" and y=="deck-E"):
            aligned(a,b,"early" if y=="deck-E" else "boss")
        if y in ("E-9901","long-E"):
            aligned(a,b,"early")
        outcomes = {k:change(a,b,k) for k in ENDPOINTS}
        effects.append(dict(a=x,b=y,outcomes=outcomes,effects=contrast([a],[b],tuple(ENDPOINTS))))
    return dict(n=n,levels=levels,comparisons=effects)


def markdown(d):
    n = d["n"]
    v = d["levels"]["deck-E"]
    full = d["comparisons"][-1]
    lines = ["# 从合并药水和选牌，到重新训练两段战斗","",
             f"标准 A10 双静默猎手。沿事先选定的训练路径，每份策略都从同一批 {n} 个开局各打一次。"
             "第一幕通过按实际进入第二幕计算。第二幕开头连胜要求进入后最先遇到的两场战斗都赢。","",
             f"这条路线的终点是 `deck-E`。进第二幕的比例为 {confidence(v['enter'])}，"
             f"连赢第二幕前两战的比例为 {confidence(v['both2'])}。与原始策略相比，"
             f"第一幕通过率变化 {show(full['effects']['enter'])} 个百分点。","",
             "这是从 9901 延伸的补充比较。路线在查看留出成绩前确定，不按最高分拼接。"
             "每一步沿用之前已训练的组件。正文中的原始模型为 full-9101。"
             "主实验比较三条训练流的 E 与合并策略，见[三条训练流的结果](README.md)。","",
             "## 走到哪一步","",
             "| 依次改变的内容 | 策略 | 见首领 | 进第二幕 | 二幕遇战 | 二幕连胜 | 平均层 | 最远 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k,desc in PATH:
        t = d["levels"][k]
        def outcome(name):
            q = t[name]
            return f"{q['n']}（{q['rate']:.1%}）"
        lines.append(f"| {desc} | {k} | {t['boss']} | {outcome('enter')} | {t['fight2']} | "
                     f"{outcome('both2')} | {t['floor']:.2f} | {t['best']} |")
    lines += ["","## 同一个开局，哪边多赢了","",
              "每格均按全部开局计数。新增和失去分别列出，防止净变化掩盖两边都有的退步和进步。"
              "变化列的单位是百分点，方括号为 95% 区间。分隔行之后是单项开关和跨阶段比较。","",
              "| 对照 → 新策略 | 过幕新增 / 失去 | 过幕变化 | 二幕连胜新增 / 失去 | 连胜变化 |",
              "|---|---:|---:|---:|---:|"]
    for j,pair in enumerate(d["comparisons"]):
        if j==len(PATH)-1:
            lines.append("| **补充比较** | | | | |")
        cells = []
        for k in ENDPOINTS:
            z = pair["outcomes"][k]
            cells += [f"{z['gain_before']+z['gain_reached']} / {z['loss_before']+z['loss_reached']}",
                      show(pair["effects"][k])]
        lines.append(f"| {pair['a']} → {pair['b']} | "+" | ".join(cells)+" |")
    lines += ["","## 多过的第一幕从哪里来","",
              "按失败那边是否见到首领分组。新增过幕的局中，有多少原先在路上出局，有多少原本已经到首领？"
              "失去过幕的局也按同样的口径分组。每行六个数加起来等于全部开局。","",
              "| 处理后的策略 | 路上失败变过幕 | 已见首领变过幕 | 过幕变路上失败 | 过幕变见首领未过 | 都过 | 都没过 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for p in d["comparisons"][:len(PATH)-1]:
        lines.append(f"| {p['b']} | "+" | ".join(map(str,p["outcomes"]["enter"].values()))+" |")
    lines += ["","改动选牌或路线后，即使两边都进了首领战，牌组、血量和敌人也可能不同。"
              "要单看首领策略的作用，请用[开战前完全一致的比较](STABILITY.md)。","",
              "单组比例使用 Wilson 区间。差值以开局为单位成对重抽 5,000 次。未估计再次训练的波动，"
              "也未对多次比较校正。某项在两边都没有成功时，重抽区间会收缩到零，不能据此证明两种策略等效。","",
              "[配对明细](journey.json) · [逐步核对](audit/README.md) · [运行方法](../ACTS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(write=False):
    scores,n,_ = read_scores(False)
    d = calculate({k:v["rows"] for k,v in scores.items()})
    for name,raw in (("journey.json",data_file(d)),("JOURNEY.md",markdown(d))):
        path = TARGET/name
        if write and not path.exists():
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"different cumulative comparison")
    print("PASS fixed deployment path",n,"matched seeds")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    export(p.parse_args().write)
