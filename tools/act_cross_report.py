"""Supplementary, paired analysis. Reuse the registered starts without increasing the denominator."""
import argparse
from collections import Counter
from statistics import mean

import act_cross as x
from act_base import load,require
from act_scores import contrast
from act_report import data_file,table,show
from act_confirm_report import verdict,interval
from act_encounter_report import describe
from act_stability import exact
from act_robust import holm
from metrics0 import bootstrap

NAMES = {"deck-E":"原战斗和选牌","joined":"原路线和休息处","new-rest":"只加新休息处",
         "joined-combat":"原菜单再加战斗专训","rest-combat":"新休息处和战斗专训",
         "joint":"新菜单两项全开","vs-early":"两项全开和战斗专训"}
GROUPS = ("deck-E",*(k for pair in x.GRID for k in pair))


def interaction(rows,left,right,metric="enter"):
    a,b = left
    c,d = right
    delta = []
    for r,s,t,u in zip(rows[a],rows[b],rows[c],rows[d],strict=True):
        require(len({(v["index"],v["seed"],v["priority"]) for v in (r,s,t,u)})==1,"unpaired interaction")
        delta.append((u[metric]-t[metric])-(s[metric]-r[metric]))
    return dict(change=mean(delta),ci95=bootstrap(delta),n=len(delta))


def original(prev):
    result = []
    for a,b,name,metric in x.e.PAIRS:
        gained = lost = 0
        for r,s in zip(prev[a],prev[b],strict=True):
            gained += int(s[metric]>r[metric])
            lost += int(s[metric]<r[metric])
        result.append(dict(a=a,b=b,key=name,metric=metric,p=exact(gained,lost)))
    return result


def analyze(doc,groups,prev):
    pairs = {}
    for a,b,key in x.PRIMARY:
        d = contrast([groups[a]],[groups[b]],("enter","both2"))
        v = d["enter"]
        changed = sum(u["trace"]!=z["trace"] for u,z in zip(groups[a],groups[b],strict=True))
        pairs[key] = dict(a=a,b=b,changed=changed,p=exact(v["improved"],v["regressed"]),
                          effect=v,early=d["both2"])
    previous = original(prev)
    tested = [*previous,*pairs.values()]
    for record,q in zip(tested,holm([d["p"] for d in tested]),strict=True):
        record["nine"] = q
    for record,q in zip(pairs.values(),holm([d["p"] for d in pairs.values()]),strict=True):
        record.update(adjusted=q,positive=bool(q<.05 and record["effect"]["change"]>0))
    edges = {}
    for a,b,k in x.EDGES:
        name = a+"_"+b
        first = Counter("same" if v is None else v[-1] for v in doc["edges"][name])
        require(sum(first.values())==len(groups[a]),"lost starts")
        edges[name] = dict(a=a,b=b,scope=k,first=first)
    interactions = {k:interaction(groups,p,q) for p,q,k in
                    ((x.GRID[0],x.GRID[1],"camp"),(x.GRID[1],x.GRID[2],"route"))}
    steps = sum(r["steps"] for k in x.ARMS for r in groups[k])
    seconds = sum(sum(d["seconds"]) for d in doc["groups"].values())
    return dict(id=doc["id"],source=doc["digest"],groups={k:describe(groups[k]) for k in GROUPS},
                pairs=pairs,original=previous,edges=edges,interactions=interactions,
                cost=dict(steps=steps,teams=sum(len(groups[k]) for k in x.ARMS),seconds=seconds,rate=steps/seconds))


def report(s):
    g = s["groups"]
    selected = g["rest-combat"]
    ref = s["pairs"]["combined"]
    n = selected["n"]
    page = ["# 固定原路线，再比较休息处和五种战斗专训","",
            f"双静默猎手，标准 A10。全部比较使用同一批 {n:,} 个开局，"
            "沿用[五种遭遇主实验](../results-acts-encounter/)的种子和三份已有成绩。"
            "新增四种部署，未增加独立样本。查看 32 个开发开局后单独登记，原四项主检验保持不变。","",
            f"预先指定的 `rest-combat` 进入第二幕 {interval(selected['rate'])}，"
            f"相对 `deck-E` 净变化 {show(ref['effect'])} 个百分点，{verdict(ref)}。"
            "这一组保留原路线，并加入整备、新休息处和五种战斗专训。","",
            f"从开局算，这个组合进入第二幕并连赢前两战 {interval(selected['early_rate'])}。"
            f"仅在进入第二幕的队伍中看，连胜比例为 {interval(selected['conditional'])}。"
            "各个比例后列 Wilson 95% 区间。","",
            "## 三种菜单下，打完第一幕的队局数","",
            "| 菜单 | 原战斗 | 五种专训 | 过幕净变化 |",
            "|---|---:|---:|---:|"]
    for (a,b),label in zip(x.GRID,("原路线与原休息处","保留原路线，换休息处","换路线和休息处"),strict=True):
        u,v = g[a]["enter"],g[b]["enter"]
        page.append(f"| {label} | {u} / {n} | {v} / {n} | {v-u:+d} 局 |")
    page += ["","六种配置都使用 `ready-both` 整备。旧版 `deck-E` 的整备不同，另作参照。"
             "第二幕战斗不会影响第一幕过幕。","",
             "## 五项补充检验","",
             "| 配对 | 轨迹改变 | 新增过幕 | 失去过幕 | 净变化和 95% 区间，百分点 | 双侧 p | 校正五项 | 校正九项 | 五项结论 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for p in s["pairs"].values():
        u = p["effect"]
        page.append(f"| {p['a']} → {p['b']} | {p['changed']} | {u['improved']} | {u['regressed']} | "
                    f"{show(u)} | {p['p']:.4g} | {p['adjusted']:.4g} | {p['nine']:.4g} | {verdict(p)} |")
    page += ["","按全部开局做双侧精确 McNemar 检验。新增五项为单独的 Holm 校正组，"
             "校正后 p 小于 0.05 且为正向变化才记为补充正向证据。最后还把原四项与新增五项合并校正，"
             "作为敏感性检查。差异区间来自 5,000 次按完整开局配对重抽。","",
             "只看原四项在九项校正中的 p 值，"+ "，".join(
                 f"{p['a']} → {p['b']} 为 {p['nine']:.4g}" for p in s["original"])+"。","",
             "## 菜单是否改变了战斗专训的效果","",
             "对每个开局分别算出换菜单前后的专训效果，再用后者减前者。正值代表专训的效果在新菜单下更好。"
             "每次重抽保持同一个开局的四个结果在一起。以下只作描述，不据此选模型。","",
             f"- 换休息处，保持原路线，专训效果的变化为 {show(s['interactions']['camp'])} 个百分点。",
             f"- 换路线，保持新休息处，专训效果的变化为 {show(s['interactions']['route'])} 个百分点。","",
             "## 整局进度与失败位置","",
             "| 策略 | 说明 | 首领前普通战败 | 首领前精英败 | 见到首领 | 未过首领 | 进二幕 | 过幕率 | 二幕首战胜 | 连赢两战 | 三幕 | 通关 | 最远 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,v in g.items():
        p = Counter(v["appearances"])
        page.append(f"| {key} | {NAMES[key]} | {p['normal']} | {p['elite']} | {v['boss']} | {p['boss']} | "
                    f"{v['enter']} | {v['enter']/n:.2%} | {v['first2']} | {v['both2']} | {v['act3']} | {v['win']} | {v['best']} |")
    page += ["","## 动作核对","",
             "| 仅改变一项的配对 | 检查区域 | 至少一次动作不同 | 全程相同 |",
             "|---|---|---:|---:|"]
    labels = {"rest":"休息处","route":"选路","combat":"五种战斗"}
    for d in s["edges"].values():
        same = d["first"].get("same",0)
        page.append(f"| {d['a']} → {d['b']} | {labels[d['scope']]} | {n-same} | {same} |")
    c = s["cost"]
    page += ["",f"新增 {c['teams']:,} 个完整队局，{c['steps']:,} 步，用时 {c['seconds']/3600:.2f} 小时，"
             f"每秒约 {c['rate']:.1f} 步。上述对照没有重训参数。结果仅适用于本机离线宿主与已冻结策略。","",
             "[补充登记与复现](../ACTS-CROSS.md) · [逐队成绩](teams.csv) · [复算摘要](effects.json)",""]
    return "\n".join(page).encode("utf8")


def export(write):
    identity,prev,_,_,_ = x.binding()
    doc = load(x.TARGET/"test.json")
    rows = x.validate(doc,identity,prev)
    s = analyze(doc,rows,prev)
    for name,blob in (("README.md",report(s)),("teams.csv",table({k:rows[k] for k in GROUPS})),
                      ("effects.json",data_file(s))):
        path = x.TARGET/name
        if write and not path.exists():
            with path.open("xb") as out:
                out.write(blob)
        require(path.read_bytes()==blob,"stale cross results "+name)
    for v in s["pairs"].values():
        print("PASS",v["a"],v["b"],show(v["effect"]),v["adjusted"],verdict(v))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    export(p.parse_args().write)
