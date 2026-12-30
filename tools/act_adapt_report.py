"""Test the two adapted specialists against the same pre-boss deck policy."""
import argparse
from pathlib import Path
from act_base import ROOT,require,load
from act_adapt import (training,continued,prep,reserve,seal,menu_test,REF,KEYS,GOALS,PUBLIC,COUNT,matched)
from act_eval import validate
from act_scores import contrast,conditioned
from act_prep_report import OUT as READY
from act_report import data_file,table,per_policy,show,FULL,confidence

OUT = ROOT/"docs/results-acts-adapt"


def training_pairs(before,after,seen):
    """Two greedy bank passes around the boss update. No sampled lane is a greedy win."""
    matched(after,before)
    ids = {x[0] for x in before if x[3]}
    require(seen<=ids and len(before)==len({x[0] for x in before}),"sampled nonexistent or duplicate seed")
    def summary(part):
        return dict(n=len(part),old=sum(a[5] for a,b in part),new=sum(b[5] for a,b in part),
                    gain=sum(b[5]>a[5] for a,b in part),loss=sum(b[5]<a[5] for a,b in part))
    groups = list(zip(before,after,strict=True))
    unseen = ids-seen
    result = {"all":summary(groups),
              "trained":summary([(a,b) for a,b in groups if a[0] in seen]),
              "other":summary([(a,b) for a,b in groups if a[0] in unseen])}
    require(all(result["all"][k]==result["trained"][k]+result["other"][k]
                for k in ("old","new","gain","loss")),"changed outside the first boss")
    return result


def calculate(runs):
    report = dict(groups={k:per_policy(v) for k,v in runs.items()},effects={},matched={})
    b,e = KEYS
    for a,k in ((REF,b),(b,e),(REF,e)):
        report["effects"][k+"_"+a] = contrast([runs[a]],[runs[k]],FULL)
    for a,k,phase,label in ((REF,b,"boss","enter"),(b,e,"early","both2")):
        x,y = runs[a],runs[k]
        pair = conditioned(x,y,phase)
        pair.update(better=sum(v[label]>u[label] for u,v in zip(x,y,strict=True)),
                    worse=sum(v[label]<u[label] for u,v in zip(x,y,strict=True)),
                    changed=sum(u["trace"]!=v["trace"] for u,v in zip(x,y,strict=True)))
        report["matched"][k] = pair
    return report


def brief(d,n):
    b,e = KEYS
    lines = ["# 换过选牌策略后，重新训练战斗能再走多远","",
        f"标准 A10 双静默猎手。每份权重都在相同的 {n} 个独立留出开局上从头打到自然胜负。"
        "固定药水、选牌、选路、休息处、商店和沿途战斗。新首领模型只在第一幕首领出场，"
        "新第二幕模型只负责第二幕实际发生的前两场战斗。每步按最高分行动，不做搜索。","",
        "| 策略 | 见首领 | 进第二幕 | 过幕率与 95% 区间 | 二幕遇战 | 二幕首胜 | 二幕连胜 | 到第三幕 | 整局胜 | 均层 | 最远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,m in d["groups"].items():
        t = m["totals"]
        lines.append(f"| {k} | {t['boss']} | {t['enter']} | {confidence(m['rates']['enter'])} | "
                     f"{t['fight2']} | {t['first2']} | {t['both2']} | {t['act3']} | {t['win']} | "
                     f"{t['floor']/n:.2f} | {t['best']} |")
    lines += ["","## 相同战斗开场下的学习效果","",
        "首领行比较是否进入第二幕，第二幕行比较是否连胜开头两战。先核对从开局到目标战开始时的完整前缀。"
        "未遇到目标战的对局必须全程相同。只以相同开场数作分母的条件比例与以所有开局作分母的总体比例分列。","",
        "| 替换内容 | 同开场 | 轨迹改变 | 新增成功 | 失去成功 | 条件差（百分点） | 总体差（百分点） |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for a,k,metric,title in ((REF,b,"enter","首领"),(b,e,"both2","第二幕")):
        q = d["matched"][k]
        v = show(q["effects"][metric]) if q["n"] else "未遇到"
        m = d["effects"][k+"_"+a]
        lines.append(f"| {title}（{a} → {k}） | {q['n']} | {q['changed']} | {q['better']} | "
                     f"{q['worse']} | {v} | {show(m[metric])} |")
    lines += ["","单组采用 Wilson 区间。差值的 95% 区间按团队种子配对重抽 5,000 次。"
              "这是开发集上观察到选牌收益后预先登记的一次追加训练。没有校正多次比较，也未估计重新训练的波动。","",
              "## 训练覆盖","",
              f"单独留出 {COUNT} 个新训练开局，用原牌组策略打完一遍，重练首领后再打同一批。"
              "第二幕只用后一遍实际遇到的战斗。训练时会反复还原开场，正式胜率只计另一批留出种子。","",
              "| 训练阶段 | 可用开场 | 实际练到 | 尝试 | 曾赢过的种子 | 目标首战胜 | 两战都胜 | 有胜有败的组 | 学习决策 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for goal,title in zip(GOALS,("第一幕首领","第二幕前两战"),strict=True):
        s,t = [load(PUBLIC/goal/(file+".json")) for file in ("summary","final")]
        both = s["both"] if goal=="early" else "—"
        lines.append(f"| {title} | {s['pool']} | {s['starts']} | {s['teams']} | {s['successful']} | "
                     f"{s['first']} | {both} | {s['mixed']} / {s['groups']} | {t['totals']['eligible']:,} |")
    lines += ["","### 在训练库中重打相同的开局","",
              "下表是两遍从头贪心打到自然胜负的训练数据。第一遍产生首领开场，第二遍只替换了首领权重。"
              "后两行按第一幕首领开场有没有被抽到更新中拆分，合计只覆盖见过首领的队伍。"
              "未抽中的开场仍来自训练库，不能加入上面的独立评测。","",
              "| 训练来源 | 开局 | 原来过幕 | 重练后过幕 | 新增 | 失去 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k,title in (("all","全部训练开局"),("trained","抽到过的首领开场"),("other","未抽到的首领开场")):
        u = d["training"][k]
        lines.append(f"| {title} | {u['n']} | {u['old']} | {u['new']} | {u['gain']} | {u['loss']} |")
    lines += ["","[训练记录](../../models/acts-v2/adapt/) · [训练登记](../evidence/acts-adapt.json) · "
              "[测试登记](../evidence/acts-adapt-test.json) · [逐局对照](teams.csv) · [全部统计](effects.json) · "
              "[选牌与整备](../results-acts-ready/README.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(src=None):
    lock,bank = training()
    prior,_ = continued(lock,bank)
    ready = prep(prior)
    reg = seal(lock,prior,ready,reserve(lock,prior,ready))
    runs = {REF:validate(load(READY/"scores"/(REF+".json")),menu_test(lock,prior,ready),REF)}
    n = reg["design"]["teams"]
    folder = src/"adapt"/f"test-{n}"/"share" if src else OUT/"scores"
    require({f.stem for f in folder.glob("*.json")}==set(KEYS),"adapted arm list")
    data = {k:load(folder/(k+".json")) for k in KEYS}
    runs.update({k:validate(v,reg,k) for k,v in data.items()})
    report = calculate(runs)
    seen = {g[0] for g in load(PUBLIC/"boss/exposure.json")["groups"]}
    report["training"] = training_pairs(load(PUBLIC/"bank-boss.json")["rows"],
                                         load(PUBLIC/"bank-early.json")["rows"],seen)
    files = {"effects.json":data_file(report),"teams.csv":table(runs),"README.md":brief(report,n)}
    files.update({"scores/"+k+".json":data_file(v) for k,v in data.items()})
    for name,raw in files.items():
        path = OUT/name
        if src and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"adaptation report drift")
    print("PASS",n,"paired deck-adaptation seeds")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
