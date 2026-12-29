"""Recalculate the separate, paired analysis of learned routing using Python's standard library."""
from pathlib import Path
import argparse
from act_base import ROOT,load,require
from act_plan import training,STREAMS
from act_proof import RELEASE
from act_path import FILE,verify
from act_eval import lock_test,validate
from act_path_eval import PATH_KEYS,path_test
from act_scores import contrast
from act_report import TARGET,per_policy,show,confidence,FULL,table,data_file

OUT = ROOT/"docs/results-acts-path"
CONTROLS = ("merged",*(f"E-{r}" for r in STREAMS))
COMPS = (("E","P","保留战斗训练，只改变路线"),
         ("merged","M","合并策略只改变路线"),
         ("M","P","同用新路线，加入战斗训练"),
         ("merged","P","合并策略加战斗训练和路线"))


def calculate(runs):
    def group(name,num):
        return [runs[f"{name}-{rep}" if name in ("E","P") else name] for rep in STREAMS[:num]]
    effects = {}
    for a,b,_ in COMPS:
        reps = 1 if b=="M" else len(STREAMS)
        effects[b+"-"+a] = contrast(group(a,reps),group(b,reps),FULL)
    return dict(arms={k:per_policy(rows) for k,rows in runs.items()},changes=effects)


def brief(d,n,cv):
    groups = d["arms"]
    names = {"merged":"合并","M":"合并＋路线"}
    for rep in STREAMS:
        names.update({f"E-{rep}":f"战斗 {rep}",f"P-{rep}":f"战斗＋路线 {rep}"})
    lines = ["# 走哪条路更容易过第一幕","",
        f"补充消融与[主实验](../results-acts/)逐种子配对。每组 {n} 个标准 A10 双猎手开局，均为单步贪心。战斗组已包含合并后的药水、选牌、通用战斗、首领和第二幕专训。只给第一幕的路线投票增加一个从训练记录拟合的评分器。","",
        "| 策略 | 精英战出局 | 到首领 | 打赢首领 | 通过第一幕 | 第二幕首战胜 | 连赢两场 | 到第三幕 | 全局胜 | 平均层 | 最高层 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,g in groups.items():
        t = g["totals"]
        nums = [t["outcomes"].get("elite",0)]+[t[m] for m in ("boss","boss_win","enter","first2","both2","act3","win")]
        lines.append(f"| {names[k]} | "+" | ".join(map(str,nums))+f" | {t['floor']/n:.2f} | {t['best']} |")
    lines += ["","## 改变路线的效果","",
        "按配对的种子重采样 5,000 次。三条训练流的差先在同一种子上取平均，方括号内为 95% 区间。比例差以百分点计。","",
        "| 改动 | 第一幕通过率 | 到首领 | 第二幕首战胜 | 第二幕连赢两场 | 赢过精英 | 平均层 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for a,b,name in COMPS:
        e = d["changes"][b+"-"+a]
        lines.append("| "+name+" | "+" | ".join(show(e[k],k!="floor") for k in
                     ("enter","boss","first2","both2","elite","floor"))+" |")
    lines += ["","## 路线组的分母",""]
    for key in PATH_KEYS:
        r = groups[key]
        lines.append(f"- **{names[key]}** 的全开局第一幕通过率为 {confidence(r['rates']['enter'])}，"
                     f"首领到场后的胜率为 {confidence(r['conditional']['boss'])}，"
                     f"第二幕遇战后首战胜率为 {confidence(r['conditional']['first2'])}。")
    steps = sum(groups[k]["totals"]["steps"] for k in PATH_KEYS)
    lines += ["",
        "改变路线会改变遇到的敌人、队伍血量和构筑。到达首领后的胜率只作描述，不能用来单独衡量首领战术。此处为补充实验，未校正多重比较。","",
        f"训练集包含 {cv['n']:,} 次非首领房间的实际到访。按整局划分的四折交叉验证中，忽略房间类型的目标均方误差为 {cv['blind']:.4f}，加入显示类型后为 {cv['with_type']:.4f}。该数字衡量目标预测误差，实际胜率见上表。","",
        f"本页新增 {len(PATH_KEYS)*n:,} 次队局和 {steps:,} 次受理决策，沿用主实验四个对照组。新增队局的宿主错误、截断、中止、放弃、顺序和映射异常均为 0。本地无头测试，未连入真实联机房。","",
        "[方法](../ACTS.md) · [登记](../evidence/acts-path-test.json) · [逐局 CSV](teams.csv) · [完整统计](effects.json) · [分组记录](scores/)",""]
    return "\n".join(lines)


def export(source=None,dest=OUT):
    lock,bank = training()
    d = load(FILE)
    verify(d,bank,load(RELEASE/"bank.json"))
    reg = path_test(lock,d)
    main = lock_test(lock)
    n = reg["design"]["teams"]
    folder = source/"path"/f"test-{n}"/"share" if source else dest/"scores"
    require({p.name for p in folder.glob("*.json")}=={k+".json" for k in PATH_KEYS},"path models missing")
    runs = {k:validate(load(TARGET/"scores"/(k+".json")),main,k) for k in CONTROLS}
    data = {k:load(folder/(k+".json")) for k in PATH_KEYS}
    runs.update({k:validate(v,reg,k) for k,v in data.items()})
    report = calculate(runs)
    outputs = {"effects.json":data_file(report),"teams.csv":table(runs),
               "README.md":brief(report,n,d["cv"]).encode("utf-8")}
    for k,item in data.items():
        outputs["scores/"+k+".json"] = data_file(item)
    for name,raw in outputs.items():
        path = dest/name
        if source and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"changed path report "+name)
    print("PASS",n,"paired seeds",report["changes"]["P-E"]["enter"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
