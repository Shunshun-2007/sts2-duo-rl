"""Paired effect of changing only the first-boss head to a deterministic-policy optimizer."""
from pathlib import Path
import argparse

from act_base import ROOT,load,require
from act_plan import training
from act_continue import reserve as base,seal as reference
from act_mirror import reserve,seal,KEY,REF,DEST
from act_eval import validate
from act_continue_report import OUT as PARENT
from act_report import data_file,show,confidence,table,per_policy,FULL
from act_scores import contrast,conditioned

OUT = ROOT/"docs/results-acts-mirror"


def brief(r,n):
    d = load(DEST)
    h = d["totals"]
    t = r["groups"][KEY]["totals"]
    lines = ["# 直接训练贪心策略对第一幕首领有没有帮助","",
        f"固定 {REF}，仅更换首领战的 102 个公开特征权重。每个模型各打 {n} 局完整标准 A10。"
        "每个种子只有一次正式尝试。两组均从正常开局开始，两席独立使用同一份权重。","",
        "| 策略 | 第一幕通过率 | 见到首领后打赢 | 第二幕首战赢 | 第二幕连赢两场 | 最远 |",
        "|---|---|---|---:|---:|---:|"]
    for k,g in r["groups"].items():
        x = g["totals"]
        lines.append(f"| {k} | {confidence(g['rates']['enter'])} | {confidence(g['conditional']['boss'])} | "
                     f"{x['first2']} | {x['both2']} | {x['best']} |")
    lines += ["",f"**第一幕通过率变化**　{show(r['effects']['enter'])} 个百分点。"
              f"有 {r['gain']} 局由失败变成功，{r['loss']} 局由成功变失败。","",
              f"两组有完全相同的 {r['boss']['n']} 个第一幕首领开场。未到首领的对局全部决策和结果相同。"
              "只做了一次额外训练。方括号为按开局配对重采样 5,000 次的 95% 区间，未校正多重比较或不同训练流的波动。",""]
    if r["boss"]["n"]:
        b = r["boss"]["effects"]
        lines += [f"限定实际见到首领的开场，过幕率变化 {show(b['enter'])} 个百分点。"
                  f"平均战斗长度变化 {show(b['boss_turns'],False)} 回合。",""]
    lines += ["## 训练时为什么同一局要打两次","",
        f"沿用续训采集的 {len(d['ids'])} 个训练开场。每对从同一开场出发。把同一个参数变化分别加到和减去当前权重，"
        "每局按最高分行动。比较剩余血量和胜负，综合 16 对才更新一次。保留最后的移动平均。","",
        f"训练共 {h['teams']//2:,} 对。{h['changed']:,} 对改变了轨迹，{h['unequal']:,} 对改变了训练得分，"
        f"{h['discordant']} 对改变了胜负。{h['binary']} 对缺少完整可见血量，两边都只按首领胜负计分。"
        f"首领战共 {h['wins']} 胜，{h['teams']-h['wins']} 败。"
        f"在 {len(d['curve'])} 次更新中，有 {d['active']} 次至少一对存在得分差异。","",
        f"两席分别参与 {h['seat0']:,} 和 {h['seat1']:,} 个可出牌的多选决策。"
        f"计入从开局重放的 {h['prefix']:,} 步，采样共 {h['steps']:,} 步，"
        f"{d['seconds']/60:.1f} 分钟，平均每秒 {h['steps']/d['seconds']:.1f} 步。"
        "公开数字可重新计算全部扰动、更新与最终权重。原始游戏轨迹只在本机核对。","",
        f"正式评测新增 {t['steps']:,} 次受理动作，无宿主错误、截断、顺序或映射异常。本机离线回环。","",
        "[训练登记](../evidence/acts-mirror-v2.json) · [训练记录](../../models/acts-v2/mirror.json) · "
        "[测试登记](../evidence/acts-mirror-test.json) · [每局对照](teams.csv) · [完整统计](effects.json) · "
        "[方法](../ACTS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(src=None):
    lock,bank = training()
    reg,_ = base(lock,bank)
    study = seal(lock,reg,reserve(reg))
    n = study["design"]["teams"]
    old = validate(load(PARENT/"scores"/(REF+".json")),reference(lock,reg),REF)
    folder = src/"mirror"/f"test-{n}"/"share" if src else OUT/"scores"
    require({f.name for f in folder.glob("*.json")}=={KEY+".json"},"extra mirrored results")
    data = load(folder/(KEY+".json"))
    new = validate(data,study,KEY)
    runs = {REF:old,KEY:new}
    d = dict(boss=conditioned(old,new,"boss"),groups={k:per_policy(rows) for k,rows in runs.items()},
             effects=contrast([old],[new],FULL),
             gain=sum(a["enter"]<b["enter"] for a,b in zip(old,new,strict=True)),
             loss=sum(a["enter"]>b["enter"] for a,b in zip(old,new,strict=True)))
    outputs = {"effects.json":data_file(d),"teams.csv":table(runs),"README.md":brief(d,n),
               "scores/"+KEY+".json":data_file(data)}
    for name,raw in outputs.items():
        p = OUT/name
        if src and not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(raw)
        require(p.read_bytes()==raw,"changed "+name)
    print("PASS",n,"matched games",d["effects"]["enter"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
