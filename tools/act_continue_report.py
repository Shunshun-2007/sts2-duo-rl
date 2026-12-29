"""One longer training stream, nested substitutions and paired specialist checks."""
from pathlib import Path
import argparse
from act_base import ROOT,require,load
from act_plan import training
from act_continue import LONG,BASE,BUNDLE,ROUNDS,reserve,seal
from act_eval import validate
from act_path_eval import path_test,FILE
from act_path_report import OUT as PARENT
from act_report import per_policy,show,confidence,FULL,table,data_file
from act_scores import conditioned,contrast
from act_progress import summarize,STAGE

OUT = ROOT/"docs/results-acts-continue"
BASELINE = f"P-{BASE}"
PAIRS = ((BASELINE,LONG[0],"加练首领前"),(LONG[0],LONG[1],"加练首领"),
         (LONG[1],LONG[2],"加练第二幕"),(BASELINE,LONG[2],"三段合计"))


def calculate(runs):
    return dict(groups={k:per_policy(rows) for k,rows in runs.items()},
           effects={b+"_"+a:contrast([runs[a]],[runs[b]],FULL) for a,b,_ in PAIRS},
           boss=conditioned(runs[LONG[0]],runs[LONG[1]],"boss"),
           early=conditioned(runs[LONG[1]],runs[LONG[2]],"early"))


def brief(d,n):
    groups = d["groups"]
    lines = ["# 在新路线上继续训练，效果如何","",
        f"固定从第一条训练流 {BASELINE} 开始，替换顺序依次为沿途战斗、首领、第二幕前两战。四种策略各用相同的 {n} 个标准 A10 双猎手开局。从正常开局到自然胜负，单步贪心。","",
        "| 策略 | 至少四胜 | 打赢精英 | 到首领 | 首领胜 | 到第二幕 | 遇第二幕战斗 | 首战胜 | 连赢两场 | 到第三幕 | 全局胜 | 均层 | 最远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,g in groups.items():
        t = g["totals"]
        v = [t[key] for key in ("four","elite","boss","boss_win","enter","fight2","first2","both2","act3","win")]
        lines.append(f"| {k} | "+" | ".join(map(str,v))+f" | {t['floor']/n:.2f} | {t['best']} |")
    lines += ["","## 配对效果","",
        "方括号为按游戏种子配对重采样 5,000 次的 95% 区间。比例的差以百分点计。只做了一条续训流，没有估计换初始模型后的波动，也未校正多重比较。","",
        "| 相对改动 | 第一幕通过率 | 到首领 | 第二幕首战胜 | 第二幕连赢两战 | 平均到达层 |",
        "|---|---:|---:|---:|---:|---:|"]
    for a,b,name in PAIRS:
        effects = d["effects"][b+"_"+a]
        lines.append("| "+name+" | "+" | ".join(show(effects[k],k!="floor") for k in
                     ("enter","boss","first2","both2","floor"))+" |")
    g,b,e = [groups[k]["totals"] for k in LONG]
    lines += ["","## 只看完全相同的开场","",
              f"- 第一幕首领共有 {d['boss']['n']} 个匹配开场。只替换首领策略，进入第二幕从 {g['enter']} 局变为 {b['enter']} 局。",
              f"- 第二幕首战共有 {d['early']['n']} 个匹配开场。只替换第二幕策略，首战胜从 {b['first2']} 局变为 {e['first2']} 局，连赢两场从 {b['both2']} 局变为 {e['both2']} 局。",
              "- 两组都核对首次可干预前的完整前缀。没有到达目标战斗的开局，要求所有决策和最终成绩也一致。",""]
    for k,group in groups.items():
        lines.append(f"**{k}** 第一幕通过率为 {confidence(group['rates']['enter'])}。"
                     f"见到首领后的胜率为 {confidence(group['conditional']['boss'])}。"
                     f"第二幕遇战后的首战胜率为 {confidence(group['conditional']['first2'])}。\n")
    lines += ["## 训练成本","",
        "下面是实际训练样本。多次复放同一个开场时，不能将尝试次数当成独立开局数。首尾各取八轮，沿途看四胜率，另两段看目标战胜率。","",
        "| 范围 | 来源种子 | 尝试次数 | 开头八轮 | 最后八轮 | 学习动作 | 参数更新 | 含重放总步数 | 步/秒 | 分钟 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for goal in ROUNDS:
        item = load(BUNDLE/goal/"final.json")
        t = summarize(goal,item["curve"],item["seconds"])
        lines.append(f"| {STAGE[goal]} | {item['size'] or t['teams']} | {t['teams']} | {t['first']} | {t['last']} | "
                     f"{t['eligible']:,} | {t['updates']} | {t['steps']:,} | {t['sps']:.1f} | {item['seconds']/60:.1f} |")
    steps = sum(groups[k]["totals"]["steps"] for k in LONG)
    lines += ["",f"新增 {n*len(LONG):,} 个策略与种子组合、{steps:,} 次受理决策，沿用路线实验的一组参照。"
              "无宿主错误、截断、中止、放弃、顺序冲突和映射异常。仅本机离线回环。","",
              "[训练登记](../evidence/acts-continue.json) · [测试登记](../evidence/acts-continue-test.json) · "
              "[逐局 CSV](teams.csv) · [完整统计](effects.json) · [策略分数](scores/) · [方法](../ACTS.md)",""]
    return "\n".join(lines)


def export(source=None,dest=OUT):
    lock,bank = training()
    reg,_ = reserve(lock,bank)
    study = seal(lock,reg)
    primary = path_test(lock,load(FILE))
    n = study["design"]["teams"]
    runs = {BASELINE:validate(load(PARENT/"scores"/(BASELINE+".json")),primary,BASELINE)}
    folder = source/"continue"/f"test-{n}"/"share" if source else dest/"scores"
    require({f.name for f in folder.glob("*.json")}=={k+".json" for k in LONG},"wrong continued models")
    data = {k:load(folder/(k+".json")) for k in LONG}
    runs.update({k:validate(v,study,k) for k,v in data.items()})
    report = calculate(runs)
    outputs = {"effects.json":data_file(report),"teams.csv":table(runs),
               "README.md":brief(report,n).encode("utf-8")}
    for k,v in data.items():
        outputs["scores/"+k+".json"] = data_file(v)
    for name,raw in outputs.items():
        path = dest/name
        if source and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"continuation report changed "+name)
    print("PASS",n,"paired seeds",report["effects"][LONG[-1]+"_"+BASELINE]["enter"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
