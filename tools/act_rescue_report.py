"""Paired real-reset effects of two self-imitation substitutions on two fixed backgrounds."""
from pathlib import Path
import argparse
from act_base import ROOT,load,require
from act_plan import training
from act_eval import validate
from act_report import per_policy,table,data_file,show,confidence,FULL
from act_scores import contrast,conditioned
from act_continue import seal as long_test,reserve as continued
from act_prep import seal as ready_test
from act_prep_spec import reserve as prep_study
from act_continue_report import OUT as LONG
from act_prep_report import OUT as READY
from act_rescue import ARMS,DEST,GOALS,reserve,seal

OUT = ROOT/"docs/results-acts-rescue"
TRIPLES = (("long-E",*ARMS[:2]),("ready-both",*ARMS[2:]))


def calculate(runs):
    groups = {k:per_policy(v) for k,v in runs.items()}
    effects,matched = {},{}
    for a,b,e in TRIPLES:
        for x,y in ((a,b),(b,e),(a,e)):
            effects[y+"_"+x] = contrast([runs[x]],[runs[y]],FULL)
        for phase,x,y in (("boss",a,b),("early",b,e)):
            score = conditioned(runs[x],runs[y],phase)
            metric = "enter" if phase=="boss" else "both2"
            pairs = list(zip(runs[x],runs[y],strict=True))
            score.update(better=sum(v[metric]>u[metric] for u,v in pairs),
                         worse=sum(v[metric]<u[metric] for u,v in pairs),
                         changed=sum(v["trace"]!=u["trace"] for u,v in pairs))
            matched[y] = score
    return dict(groups=groups,effects=effects,matched=matched)


def brief(d,n):
    lines = ["# 从败局学到的打法，换一局还有效吗","",
        f"标准 A10 双静默猎手，固定 {n} 个留出开局。每组每个开局单次贪心至自然胜负。"
        "在原续训策略和增强整备策略上分别替换战斗评分器。B 只替换首领战，E 再替换第二幕前两场。"
        "同一次训练得到的参数用于两种战前准备方式。","",
        "| 策略 | 到首领 | 第一幕通过率 | 第二幕遇战 | 首战胜 | 连赢两战 | 到第三幕 | 全局胜 | 均层 | 最远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for triple in TRIPLES:
        for k in triple:
            g = d["groups"][k]
            t = g["totals"]
            lines.append(f"| {k} | {t['boss']} | {confidence(g['rates']['enter'])} | {t['fight2']} | "
                         f"{t['first2']} | {t['both2']} | {t['act3']} | {t['win']} | {t['floor']/n:.2f} | {t['best']} |")
    lines += ["","## 在完全相同的战斗开场比较","",
        "首领行以进入第二幕为成功，第二幕行以开头连续两胜为成功。新增和损失是同一种子在两个策略间的胜负变化。"
        "各组先检查干预前的完整轨迹和开场，没有遇到该战斗的开局全程必须一致。","",
        "| 对照 → 替换 | 同开场 | 轨迹改变 | 新增 | 损失 | 同开场成功率差 | 整局成功率差 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for a,b,e in TRIPLES:
        for x,y,key in ((a,b,"enter"),(b,e,"both2")):
            stats = d["matched"][y]
            cond = show(stats["effects"][key]) if stats["n"] else "未遇到"
            effect = d["effects"][y+"_"+x]
            lines.append(f"| {x} → {y} | {stats['n']} | {stats['changed']} | {stats['better']} | "
                         f"{stats['worse']} | {cond} | {show(effect[key])} |")
    lines += ["","比例差以百分点计。方括号为按种子配对重采样 5,000 次的 95% 区间。"
        "本次只有一条自模仿训练流，区间没有计入重新训练的波动，也没有校正多次比较。"
        "第二幕开局少时，零差异不能证明两者等效。","",
        "## 只用真正赢下目标战的尝试做示范","",
        "| 战斗 | 可选失败种子 | 选用种子 | 训练重试 | 赢回目标战 | 至少赢一次的种子 | 保留示范 | 学习动作 | 参数更新 | 总步数 | 其中重放 | 分钟 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for goal,name in zip(GOALS,("首领","第二幕"),strict=True):
        item = load(DEST/(goal+".json"))
        t = item["totals"]
        duration = (item["seconds"]+item["fit_seconds"])/60
        lines.append(f"| {name} | {item['available']} | {item['sources']} | {t['teams']} | {t['wins']} | "
                     f"{t['recovered']} | {t['kept']} | {t['taught']:,} | {len(item['curve'])} | "
                     f"{t['steps']:,} | {t['prefix']:,} | {duration:.1f} |")
    lines += ["", "先还原团队的真实致死战开场，再独立采样八次。第二幕若败于第二场，第一场按原记录完整复放。"
         "每个种子最多保留两次成功战斗，训练先对种子等权，再对该种子内的示范等权。"
         "重试数和救回的战斗只用于说明训练覆盖，均未计入正式胜率。","",
         f"使用两组已发布参照，另执行 {n*len(ARMS):,} 局离线正式对局。全部核对受理动作和自然终局。"
         "没有宿主错误、中断或映射故障。","",
         "[示范来源与覆盖](../ACTS-DEMONSTRATIONS.md) · [训练登记](../evidence/acts-rescue-v2.json) · [测试登记](../evidence/acts-rescue-test.json) · "
         "[完整统计](effects.json) · [逐局 CSV](teams.csv) · [分组成绩](scores/) · [方法](../ACTS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(src=None,dest=OUT):
    lock,bank = training()
    prior,_ = continued(lock,bank)
    ready = prep_study(prior)
    reg = reserve(ready)
    study = seal(lock,prior,ready,reg)
    n = study["design"]["teams"]
    runs = {}
    for folder,control,k in ((LONG,long_test(lock,prior),"long-E"),(READY,ready_test(lock,prior,ready),"ready-both")):
        runs[k] = validate(load(folder/"scores"/(k+".json")),control,k)
    origin = src/"rescue"/f"test-{n}"/"share" if src else dest/"scores"
    require({p.name for p in origin.glob("*.json")}=={k+".json" for k in ARMS},"rescue scope")
    data = {k:load(origin/(k+".json")) for k in ARMS}
    runs.update({k:validate(v,study,k) for k,v in data.items()})
    report = calculate(runs)
    files = {"effects.json":data_file(report),"teams.csv":table(runs),"README.md":brief(report,n)}
    files.update({"scores/"+k+".json":data_file(v) for k,v in data.items()})
    for name,raw in files.items():
        path = dest/name
        if src and not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"changed rescue report "+name)
    print("PASS",n,"paired seeds and matched rescue effects")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
