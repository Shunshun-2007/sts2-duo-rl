"""Publish and verify the separate 2,048-seed result without pooling the original study."""
from pathlib import Path
import argparse
from collections import Counter

from act_confirm import (study,KEYS3,PAIRS,N,TARGET,LOCAL,validate,results,require,load,ACTORS)
from act_report import data_file,show,table
from act_robust import BOSSES


def interval(v):
    return "—" if not v else (f"{v['n']}/{v['total']}（{100*v['rate']:.2f}%，"
                              f"{100*v['ci95'][0]:.2f}% 至 {100*v['ci95'][1]:.2f}%）")


def details(rows):
    early = Counter()
    exits = Counter()
    bosses = {}
    for r in rows:
        if r["boss"]:
            v = bosses.setdefault(r["boss_enemy"],[0,0])
            v[0] += r["boss_win"]
            v[1] += 1
        if r["enter"] and not r["both2"]:
            early[r["last_enemy"] or "OTHER"] += 1
        exits[("after" if r["enter"] else "boss" if r["boss"] else
               r["outcome"] if r["outcome"] in ("elite","normal") else "other")] += 1
    return dict(appearances=exits,first_losses=early,bosses=bosses)


def summary(docs):
    rows = {k:v["rows"] for k,v in docs.items()}
    d = results(rows)
    d["registry"] = docs[KEYS3[0]]["id"]
    d["sources"] = {k:v["digest"] for k,v in docs.items()}
    d["seconds"] = {k:sum(v["seconds"]) for k,v in docs.items()}
    d["breakdown"] = {k:details(r) for k,r in rows.items()}
    return d


def verdict(t):
    return ("有正向证据" if t["positive"] else "有负向证据" if t["adjusted"]<.05 and
            t["effect"]["change"]<0 else "差异尚不确定")


def report(d,prior):
    g = d["groups"]
    v = g["deck-E"]
    lines = ["# 换一批独立开局，首领与第二幕训练的收益还在吗","",
             f"双静默猎手，标准 A10。每份已冻结策略各打 {N:,} 个新开局，共 {len(g)*N:,} 局。"
             "运行前已公开种子、权重和两项检验。三种策略都使用原选牌、药水、商店和选路权重。"
             "首领替换以前的动作必须一致，第二幕替换也必须一直到第二幕第一战开场都相同。"
             "本次未做训练、搜索或真实联机。","",
             f"最终路线 `deck-E` 进入第二幕 {interval(v['entered'])}。进入第二幕后有 {v['fight2']} 局遇战，"
             f"{v['first2']} 局赢首战、{v['both2']} 局开头连胜两战。"
             f"按所有开局计算的连胜比例为 {interval(v['early'])}。","",
             "## 两个预先登记的比较","",
             "首领专训看是否通过第一幕，第二幕专训看是否连赢该幕最早的两场战斗。"
             "按同一开局一一配对，差值使用全部开局作分母，单位为百分点。"
             "相同开场数只包含两边都遇到目标战的开局。","",
             "| 比较 | 相同开场 | 轨迹改变 | 新增 | 失去 | 变化及 95% 区间 | 精确双侧 p | Holm 校正 | 结论 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for x,y,s,m in PAIRS:
        t = d["pairs"][s]
        delta = t["effect"]
        lines.append(f"| {x} → {y} | {t['exposed']} | {t['changed']} | {delta['improved']} | "
                     f"{delta['regressed']} | {show(delta)} | {t['p']:.4g} | {t['adjusted']:.4g} | {verdict(t)} |")
    lines += ["","差值区间按开局配对重抽 5,000 次，每项单列。检验只看不同胜负方向的配对，"
              "使用双侧精确 McNemar 检验和 Holm 校正。校正后 p 小于 0.05 且方向为正才判为有正向证据。"
              "区间未对多重比较调整。单组比例使用 Wilson 95% 区间。","",
              "## 同一模型换种子，分开看","",
              "首批 640 局已用于观察问题与确定复验对象。下表的两列各用自己的开局数作分母。"
              "只比较相同权重能否在不同种子上保留效果，不能据此估计换一条训练流的波动。","",
              "| 策略 | 原评测过幕 | 新开局过幕 | 原评测二幕连胜 | 新开局二幕连胜 |",
              "|---|---:|---:|---:|---:|"]
    for k,v in g.items():
        a,b = prior[k]["enter"],prior[k]["both2"]
        lines.append(f"| {k} | {a}/640 | {v['enter']}/{N} | {b}/640 | {v['both2']}/{N} |")
    lines += ["","## 新开局走到了哪","",
              "| 策略 | 见首领 | 进入第二幕 | 二幕遇战 | 首战胜 | 连胜两战 | 进第三幕 | 全局胜 | 平均层 | 最远 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in g.items():
        lines.append(f"| {k} | {v['boss']} | {v['enter']} | {v['fight2']} | {v['first2']} | {v['both2']} | "
                     f"{v['act3']} | {v['win']} | {v['mean_floor']:.2f} | {v['best']} |")
    lines += ["","只看遇到目标战的相同开场，分子为达成目标的队局数。",""]
    for x,y,s,m in PAIRS:
        q = d["pairs"][s]
        n = q["exposed"]
        text = "过幕" if s=="boss" else "二幕连胜"
        if n:
            lines.append(f"- {text}由 {g[x][m]}/{n}（{g[x][m]/n:.2%}）"
                         f"变为 {g[y][m]}/{n}（{g[y][m]/n:.2%}）。")
    lines += ["","## 第一幕遇到各个首领时，胜场和出场数","",
              "两边都使用相同的首领前策略。第二幕专训不可能改变第一幕，"
              "每个首领只计算这组开局一次。按开场阵容分组仅作描述。","",
              "| 首领阵容 | 原选牌 ready-deck | 重练首领 deck-B |","|---|---:|---:|"]
    prior_boss = d["breakdown"]["ready-deck"]["bosses"]
    new_boss = d["breakdown"]["deck-B"]["bosses"]
    for k in sorted(prior_boss):
        a,n = prior_boss[k]
        b,m = new_boss[k]
        require(n==m,"boss exposure differs")
        lines.append(f"| {BOSSES.get(k,k)} | {a} / {n} | {b} / {m} |")
    t = d["breakdown"]["deck-E"]
    v = t["appearances"]
    count = sum(q["steps"] for q in g.values())
    secs = sum(d["seconds"].values())
    lines += ["",f"`deck-E` 在首领前止于普通战 {v['normal']} 局、精英战 {v['elite']} 局、其他 {v['other']} 局。"
              f"到了首领但未进第二幕有 {v['boss']} 局。"
              f"进入第二幕后未连赢开头两战的 {sum(t['first_losses'].values())} 局中，"
              f"最后一次战斗为地道虫的有 {t['first_losses']['TUNNELER']} 局。","",
              f"单个离线宿主共受理 {count:,} 次决策。正式批次合计 {secs/3600:.2f} 小时，"
              f"平均每秒 {count/secs:.1f} 次受理决策。已完成批次的原生错误、截断、中止和动作拒绝均为零。"
              "原始动作与本机游戏数据未发布。","",
              "[登记与复现](../ACTS-CONFIRM.md) · [逐局 CSV](teams.csv) · [完整统计](effects.json) · "
              "[每份策略的记录](scores/) · [原评测](../results-acts-adapt/README.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(src=None):
    reg,_ = study()
    origin = src/LOCAL/"share" if src else TARGET/"scores"
    docs = {k:load(origin/(k+".json")) for k in KEYS3}
    groups = {k:validate(doc,reg,k) for k,doc in docs.items()}
    prior = {}
    for k in KEYS3:
        old = load(ACTORS[k][1]/"scores"/(k+".json"))["rows"]
        prior[k] = {t:sum(a[t] for a in old) for t in ("enter","both2")}
    data = summary(docs)
    files = {f"scores/{k}.json":data_file(v) for k,v in docs.items()}
    files.update({"effects.json":data_file(data),"teams.csv":table(groups),"README.md":report(data,prior)})
    for name,blob in files.items():
        f = TARGET/name
        if src and not f.exists():
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(blob)
        require(f.read_bytes()==blob,"different confirmation report")
    for k,t in data["pairs"].items():
        print("PASS",k,verdict(t),t["effect"],"adjusted",t["adjusted"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
