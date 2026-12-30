"""Secondary diagnostics for sparse outcomes. Never treat training replicas as independent seeds."""
from collections import Counter
from math import comb
import argparse
from act_base import require,load
from act_plan import STREAMS
from act_scores import aligned
from act_report import TARGET,data_file
from act_audit import read_scores
from act_rescue_report import TRIPLES

COMPARE = [(f"G-{r}",f"B-{r}",f"E-{r}") for r in STREAMS]+[
           ("long-G","long-B","long-E"),*TRIPLES,("ready-deck","deck-B","deck-E")]
REFERENCES = ("merged","E-9901","P-9901","long-E","ready-deck","ready-both","ready-sil-E","mirror-B","visible-B","focus-deck","deck-E")
METRICS = {"boss":"走到第一幕首领","enter":"通过第一幕","both2":"赢下第二幕前两场"}


def replicate(runs,keys,k):
    groups = list(zip(*(runs[key] for key in keys),strict=True))
    require(groups and len(keys)==3 and all(len({(r["index"],r["seed"],r["priority"]) for r in g})==1
             for g in groups),"replica seed mismatch")
    c = Counter(sum(r[k] for r in g) for g in groups)
    return [c[i] for i in range(4)]


def exact(gain,loss):
    """Exact two-sided binomial test of equal switch probabilities among discordant pairs."""
    n = gain+loss
    return min(1.,2*sum(comb(n,k) for k in range(min(gain,loss)+1))/(2**n))


def switches(left,right,phase):
    aligned(left,right,phase)
    exposure,key = ("boss","enter") if phase=="boss" else ("fight2","both2")
    pairs = [(x,y) for x,y in zip(left,right,strict=True) if x[exposure]]
    counts = Counter((x[key],y[key]) for x,y in pairs)
    gain,loss = counts[0,1],counts[1,0]
    return dict(n=len(pairs),kept=counts[1,1],gained=gain,lost=loss,neither=counts[0,0],
                changed=sum(x["trace"]!=y["trace"] for x,y in pairs),p=exact(gain,loss) if gain+loss else None)


def breakdown(rows):
    enemies = sorted(set(r["boss_enemy"] for r in rows if r["boss"]))
    table = {}
    for k in enemies:
        v = [r for r in rows if r["boss_enemy"]==k]
        table[k] = [sum(r["boss_win"] for r in v),len(v)]
    stages = Counter()
    for r in rows:
        bucket = ("win" if r["win"] else "third" if r["act3"] else "later" if r["both2"] else
                  "opening" if r["enter"] else "boss" if r["boss"] else
                  "elite" if r["outcome"]=="elite" else "normal" if r["outcome"]=="normal" else "other")
        stages[bucket] += 1
    require(sum(stages.values())==len(rows),"failure denominators")
    return dict(foes=table,stages=dict(stages))


def summarize(runs):
    replicated = {k:{p:replicate(runs,[f"{p}-{r}" for r in STREAMS],k)
                     for p in ("G","B","E","P")} for k in METRICS}
    paired = {}
    for a,b,e in COMPARE:
        paired[b] = switches(runs[a],runs[b],"boss")
        paired[e] = switches(runs[b],runs[e],"early")
    paired["mirror-B"] = switches(runs["long-E"],runs["mirror-B"],"boss")
    paired["visible-B"] = switches(runs["long-E"],runs["visible-B"],"boss")
    return dict(replicated=replicated,paired=paired,backgrounds={k:breakdown(runs[k]) for k in REFERENCES})


def text(d,n):
    lines = ["# 第一幕的过关表现有多稳定","",
        f"每种策略都用相同的 {n} 个双静默猎手标准 A10 开局。以下只做补充诊断，"
        "主指标和置信区间见[完整配对实验](README.md)。","",
        "## 换一条训练流，还能过同一局吗","",
        "对每个种子分别看 9901、9902、9903 三份权重。表内每行四列加起来等于开局数。"
        "每一份都只按贪心走一遍，不能在游戏中挑三份里分数最好的一份。三份权重共用同一合并策略和部分训练资料。","",
        "| 目标 | 阶段 | 都未达成 | 一份达成 | 两份达成 | 三份都达成 |",
        "|---|---|---:|---:|---:|---:|"]
    for key,name in METRICS.items():
        for p,values in d["replicated"][key].items():
            lines.append(f"| {name} | {p} | "+" | ".join(map(str,values))+" |")
    lines += ["","G 是通用战斗训练，B 替换首领，E 再替换第二幕前两场，P 在 E 上加选路。"
              "续训、整备、自模仿和成对扰动都只从第一条训练流延伸，没有三份重复。","",
              "## 在相同起点，有多少败局真的变成胜局","",
              "首领比较看能否进第二幕，第二幕比较看能否连赢开头两战。每组只看实际遇到该战的开局。"
              "两份策略必须在进入目标战前的观察与操作完全一致。轨迹变化可能换了打法但没有改变胜负。","",
              "| 对照 → 替换 | 目标 | 同开场 | 轨迹改变 | 都成功 | 失败变成功 | 成功变失败 | 都失败 | 双侧 p |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    pairs = [pair for a,b,e in COMPARE for pair in ((a,b,"首领"),(b,e,"二幕"))]
    for x,y,k in [*pairs,("long-E","mirror-B","首领"),("long-E","visible-B","首领")]:
        u = d["paired"][y]
        cells = [str(u[name]) for name in ("n","changed","kept","gained","lost","neither")]
        p = "—" if u["p"] is None else f"{u['p']:.4g}"
        lines.append(f"| {x} → {y} | {k} | "+" | ".join(cells)+f" | {p} |")
    lines += ["","p 值使用精确 McNemar 检验，只以两边胜负不同的开局为分母，未校正多重比较。"
              "没有胜负变化时用横线表示。即使经验重采样的区间缩到零，也不能据此判定两种策略等效。","",
              "## 全局走到哪一步","",
              "每局只归入一列。首领列包含到达首领但未进第二幕的所有局。进入第二幕后，"
              "按尚未连赢开头两战、已经连赢但止步第二幕、进入第三幕后失败以及全局获胜划分。","",
              "| 策略 | 首领前普通战 | 首领前精英 | 首领前其他 | 首领 | 二幕开头 | 二幕后续 | 三幕失败 | 全局胜 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,g in d["backgrounds"].items():
        v = Counter(g["stages"])
        lines.append(f"| {name} | "+" | ".join(str(v[k]) for k in
                    ("normal","elite","other","boss","opening","later","third","win"))+" |")
    foes = sorted({x for g in d["backgrounds"].values() for x in g["foes"]})
    lines += ["","## 首领阵容分布","",
        "表格显示打赢次数与实际遇到次数，按开场敌人的标识组合分组。选路、整备会改变抵达首领的队伍，"
        "比较首领评分器本身请用上面的同开场表。","",
        "| 首领战开场 | "+" | ".join(REFERENCES)+" |","|---|"+"---:|"*len(REFERENCES)]
    for foe in foes:
        vals = [" / ".join(map(str,d["backgrounds"][k]["foes"].get(foe,()))) or "—" for k in REFERENCES]
        lines.append(f"| {foe} | "+" | ".join(vals)+" |")
    lines += ["","[统计数据](stability.json) · [动作核对](audit/README.md) · [方法与复现](../ACTS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(write=False):
    items,n,_ = read_scores(False)
    d = summarize({k:v["rows"] for k,v in items.items()})
    for name,b in (("stability.json",data_file(d)),("STABILITY.md",text(d,n))):
        f = TARGET/name
        if write and not f.exists():
            f.write_bytes(b)
        require(f.read_bytes()==b,"different stability report")
    print("PASS",n,"paired seeds, matched battles and repeatability")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    export(p.parse_args().write)
