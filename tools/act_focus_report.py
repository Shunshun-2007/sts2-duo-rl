"""A single new training run compared against the published deck-only reference."""
import argparse
from pathlib import Path
from act_base import ROOT,load,require
from act_focus import (training,continued,prep_reserve,prep_panel,reserve,seal,KEY,REF,DEST,N)
from act_prep_report import OUT as PREP
from act_eval import validate
from act_scores import contrast
from act_report import table,confidence,per_policy,FULL,data_file,show

OUT = ROOT/"docs/results-acts-focus"


def report(d,n):
    x = load(DEST)
    t = x["totals"]
    text = ["# 选牌单独续训，能否再多过几局","",
        f"标准 A10，双静默猎手，{n} 个独立留出种子。两套共享策略使用同一份药水、战斗、选路、"
        "休息处与商店策略。唯一改动是第一幕首领前卡牌奖励的选择权重。每个种子各打一次，行动取合法候选中分数最高的一项。","",
        "| 策略 | 到首领 | 打赢首领 | 通过第一幕 | 过幕率与 95% 区间 | 二幕首战胜 | 二幕前两战胜 | 进入第三幕 | 全局胜 | 平均层 | 最远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,g in d["groups"].items():
        a = g["totals"]
        text.append(f"| {k} | {a['boss']} | {a['boss_win']} | {a['enter']} | {confidence(g['rates']['enter'])} | "
                    f"{a['first2']} | {a['both2']} | {a['act3']} | {a['win']} | {a['floor']/n:.2f} | {a['best']} |")
    text += ["","## 同一开局的变化","",
        f"继续训练后，新增 {d['gain']} 局过幕，失去 {d['loss']} 局，两边都过了 {d['kept']} 局。"
        f"合计 {d['changed']} 局的动作轨迹发生变化。首个变化必须在规定的选牌范围内，"
        "可单独查看[动作审计](../results-acts/audit/CHOICES.md)。","",
        "| 与原选牌相比 | 变化与 95% 区间 |","|---|---:|"]
    for key,title in (("enter","过幕率（百分点）"),("boss","见首领率（百分点）"),("first2","二幕首战胜率（百分点）"),
                      ("both2","二幕连胜率（百分点）"),("floor","平均楼层")):
        text.append(f"| {title} | {show(d['effects'][key],key!='floor')} |")
    text += ["","所有比率均用完整开局数作分母。单组使用 Wilson 区间，效应按种子配对重抽 5,000 次。"
             "只有一条训练流，未校正多次比较。表中只计有完整宿主回执的正式评测对局。","",
             "## 训练与评测的区别","",
             "开发集的 128 个相同开局中，原续训模型有 7 局过幕，仅更换选牌后有 23 局过幕。"
             "因此追加本组实验。训练另用了第一条训练流未用过的训练索引 3200 至 3967。"
             f"保留整备模型的最终平均权重，重置优化器，固定训练 {N} 轮。"
             "每个开局一局原选牌参照、三局只在战后选牌时采样。其他操作全程贪心。"
             "同开局其他三局的平均回报作为基线，按小组比较进入第二幕、进度和战斗表现。","",
             f"训练有 {t['mixed']}/{t['control']} 组出现不同的过幕结果。受理 {t['steps']:,} 次操作，"
             f"参与更新的选牌有 {t['offer']:,} 次，其中甲 {t['seat0']:,} 次、乙 {t['seat1']:,} 次。"
             f"完整批次的计时合计 {x['seconds']/60:.1f} 分钟，含第 49 轮的长时间停顿。"
             "第 50 轮首次运行连接中断，按相同种子从上一轮重新开始，未采用中断批次。"
             "计时详情见[各轮耗时](../ACTS-TIMING.md)。"
             "训练样本不计入上表。","",
             "[原整备消融](../results-acts-ready/README.md) · [训练登记](../evidence/acts-focus.json) · "
             "[权重](../../models/acts-v2/focus.json) · [测试登记](../evidence/acts-focus-test.json) · "
             "[逐局对照](teams.csv) · [统计结果](effects.json)",""]
    return "\n".join(text).encode("utf-8")


def export(src=None):
    lock,bank = training()
    reg,_ = continued(lock,bank)
    ready = prep_reserve(reg)
    study = seal(lock,reg,ready,reserve(lock,reg,ready))
    n = study["design"]["teams"]
    old = validate(load(PREP/"scores"/(REF+".json")),prep_panel(lock,reg,ready),REF)
    folder = src/"focus"/f"test-{n}"/"share" if src else OUT/"scores"
    require({f.name for f in folder.glob("*.json")}=={KEY+".json"},"unexpected policy")
    data = load(folder/(KEY+".json"))
    new = validate(data,study,KEY)
    runs = {REF:old,KEY:new}
    pairs = list(zip(old,new,strict=True))
    d = dict(groups={k:per_policy(v) for k,v in runs.items()},effects=contrast([old],[new],FULL),
             changed=sum(a["trace"]!=b["trace"] for a,b in pairs),
             gain=sum(a["enter"]<b["enter"] for a,b in pairs),loss=sum(a["enter"]>b["enter"] for a,b in pairs),
             kept=sum(a["enter"]==b["enter"]==1 for a,b in pairs))
    files = {"effects.json":data_file(d),"teams.csv":table(runs),"README.md":report(d,n),
             "scores/"+KEY+".json":data_file(data)}
    for name,raw in files.items():
        p = OUT/name
        if src and not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(raw)
        require(p.read_bytes()==raw,"different focused deck evidence")
    print("PASS",n,"paired deck continuation games",d["effects"]["enter"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
