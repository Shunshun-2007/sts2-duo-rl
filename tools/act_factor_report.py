"""Fresh team-level, four-cell removal analysis and two locked deployment references."""
import argparse
from collections import Counter
from statistics import mean

import act_factor as f
from act_base import load,require
from act_scores import contrast
from act_report import show,data_file,table
from act_confirm_report import interval,verdict
from act_stability import exact
from act_robust import holm
from act_encounter_report import describe,timing
from act_cross_report import interaction

TITLES = {"no-extra":"两种评分都关","potions-only":"只开药水评分","offers-only":"只开选牌评分",
          "rest-combat":"两种评分都开","deck-E":"先前固定的战斗和选牌","vs-early":"再换新路线"}


def analyze(d,groups):
    pairs = {}
    for a,b,key in f.PRIMARY:
        v = contrast([groups[a]],[groups[b]],("enter","both2"))
        eff = v["enter"]
        pairs[key] = dict(a=a,b=b,effect=eff,early=v["both2"],p=exact(eff["improved"],eff["regressed"]),
                          changed=sum(r["trace"]!=s["trace"] for r,s in zip(groups[a],groups[b],strict=True)))
    for z,q in zip(pairs.values(),holm([u["p"] for u in pairs.values()]),strict=True):
        z.update(adjusted=q,positive=bool(q<.05 and z["effect"]["change"]>0))
    edges = {}
    for a,b,k in f.EDGES:
        key = a+"_"+b
        counts = Counter(str(t[1]) if t else "same" for t in d["edges"][key])
        require(sum(counts.values())==len(groups[a]),"missing decisions")
        edges[key] = dict(a=a,b=b,scope=k,unchanged=counts["same"],seat0=counts["0"],seat1=counts["1"])
    delta = interaction(groups,("no-extra","potions-only"),("offers-only","rest-combat"))
    measures = [(t,v["decisions"]) for g in d["groups"].values()
                for t,v in zip(g["seconds"],g["native"],strict=True)]
    duration = sum(t for t,n in measures)
    steps = sum(n for t,n in measures)
    cost = dict(teams=sum(len(rows) for rows in groups.values()),steps=steps,seconds=duration,
                rate=steps/duration,**timing(measures))
    stats = {}
    for k in f.ARMS:
        rows = groups[k]
        stats[k] = dict(**describe(rows),potions=sum(r["uses"]>0 for r in rows),
                        picked=sum(r["picks"]>0 for r in rows),battles=mean(r["battles"] for r in rows))
    return dict(id=d["id"],source=d["digest"],groups=stats,pairs=pairs,interaction=delta,edges=edges,cost=cost)


def report(s):
    groups = s["groups"]
    result = groups["rest-combat"]
    n = result["n"]
    lines = ["# 固定练好的双猎手，药水和选牌各自还起多大作用","",
             f"标准 A10。全部六组从同一批新的 {n:,} 个开局出发，单步贪心，打到自然胜负。"
             "这批和此前同样是 2,048 局的首领复验没有任何相同开局。"
             "本次计划与全部参数在五种遭遇的正式测试前已锁定。","",
             f"两组增量都开的 `rest-combat` 进入第二幕 {interval(result['rate'])}，"
             f"从开局算进入第二幕并连赢两场为 {interval(result['early_rate'])}。"
             f"只看已进入第二幕的队伍，连胜比例为 {interval(result['conditional'])}。"
             "比例后列 Wilson 95% 区间。","",
             "## 固定战斗、整备、路线和休息处，只开关两类评分","",
             "两项全关的队伍仍能从合法动作中喝药和拿牌。基础策略和商店等已有模块保持不变。"
             "药水项改变拿药、购买、使用和丢弃时的评分。选牌项一起开关通用战后选牌和第一幕追加的奖励选牌评分。"
             "因此测到的是部署时这些增量的贡献。","",
             "| 药水增量 | 选牌增量 | 进入二幕 | 过幕率 | 赢二幕首战 | 二幕连赢两战 | 用过药的队局 | 共用药 | 共选奖励牌 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,(item,card) in f.MODES.items():
        v = groups[k]
        a = "开" if item in ("potion","merged") else "关"
        b = "开" if card=="ready-both" else "关"
        lines.append(f"| {a} | {b} | {v['enter']} | {v['enter']/n:.2%} | {v['first2']} | {v['both2']} | "
                     f"{v['potions']} | {v['uses']:,} | {v['picks']:,} |")
    lines += ["","用药要求瓶子实际离开该席库存，奖励牌按宿主接受的拿牌动作计数。"
              "走得远的队伍通常有更多使用机会，次数本身不能代替效果估计。","",
              "## 同一开局的五项过幕比较","",
              "| 改动 | 改前 → 改后 | 轨迹改变 | 新增 | 失去 | 变化和 95% 区间，百分点 | 双侧 p | 校正 p | 判断 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    labels = dict(both="一起启用药水与选牌",potion="已有选牌，再加药水",offer="已有药水，再加选牌",
                  progress="整备、休息处和专训合计",route="完整组合再加新选路")
    for key,p in s["pairs"].items():
        v = p["effect"]
        lines.append(f"| {labels[key]} | {p['a']} → {p['b']} | {p['changed']} | {v['improved']} | "
                     f"{v['regressed']} | {show(v)} | {p['p']:.4g} | {p['adjusted']:.4g} | {verdict(p)} |")
    lines += ["",f"各项分母均为 {n:,} 个开局。区间按完整队局配对重抽 5,000 次，分别计算。"
              "五项双侧精确 McNemar 检验一起做 Holm 校正。只在方向为正且校正 p 小于 0.05 时记为有正向证据。","",
              "以下两项和交互变化只作描述。"]
    for k,label in (("potions-only","药水"),("offers-only","选牌")):
        delta = groups[k]["enter"]-groups["no-extra"]["enter"]
        lines += [f"- 相对两项全关，单独开启{label}评分后，过幕净变化为 {delta:+d} 局（{delta/n*100:+.2f} 个百分点）。"]
    lines += [f"- 有选牌时的药水增益减去无选牌时的药水增益，得到 {show(s['interaction'])} 个百分点。"
              "同一开局的四个结果一起重抽。","",
              "## 最远到哪，卡在哪里","",
              "| 策略 | 说明 | 首领前普通战败 | 首领前精英败 | 见首领 | 首领未过 | 进二幕 | 过幕率 | 二幕连胜 | 三幕 | 通关 | 平均层 | 最远 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in groups.items():
        v = Counter(r["appearances"])
        lines.append(f"| {k} | {TITLES[k]} | {v['normal']} | {v['elite']} | {r['boss']} | {v['boss']} | "
                     f"{r['enter']} | {r['enter']/n:.2%} | {r['both2']} | {r['act3']} | {r['win']} | "
                     f"{r['mean']:.2f} | {r['best']} |")
    lines += ["","## 第一处分歧由哪个席位产生","",
              "| 单项替换 | 不变 | 猎手甲先改变 | 猎手乙先改变 |","|---|---:|---:|---:|"]
    for v in s["edges"].values():
        lines.append(f"| {v['a']} → {v['b']} | {v['unchanged']} | {v['seat0']} | {v['seat1']} |")
    t = s["cost"]
    lines += ["","同一开局第一次改变动作时，必须属于该模块可作用的决策。"
              "未改变的对局要求完整轨迹摘要和成绩一致。","",
              f"共 {t['teams']:,} 次完整队局、{t['steps']:,} 次接受的动作。累计采样 {t['seconds']/3600:.2f} 小时，"
              f"平均每秒 {t['rate']:.1f} 步，分批速度中位数为每秒 {t['median_rate']:.1f} 步。"
              "只检验已经冻结的参数，没有从头重训。不能推断重新训练的波动或真实联机表现。","",
              "[复现与比较计划](../ACTS-FACTOR.md) · [全量成绩表](teams.csv) · [复算摘要](effects.json)",""]
    return "\n".join(lines).encode("utf8")


def export(write):
    identity = f.study()[0]
    d = load(f.TARGET/"test.json")
    rows = f.validate(d,identity)
    s = analyze(d,rows)
    for filename,data in (("README.md",report(s)),("effects.json",data_file(s)),
                          ("teams.csv",table({k:rows[k] for k in f.ARMS}))):
        path = f.TARGET/filename
        if write and not path.exists():
            with path.open("xb") as out:
                out.write(data)
        require(path.read_bytes()==data,"stale removal results "+filename)
    for r in s["pairs"].values():
        print("PASS",r["a"],r["b"],show(r["effect"]),r["adjusted"],verdict(r))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    export(p.parse_args().write)
