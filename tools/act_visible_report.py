"""Paired sensitivity of the first-boss PPO credit to an unavailable public health reading."""
from pathlib import Path
import argparse
from act_base import ROOT,require,load
from act_plan import training
from act_continue import reserve as continued,seal as parent_test
from act_continue_report import OUT as PARENT
from act_visible import reserve,seal,REF,KEY,DEST
from act_eval import validate
from act_report import data_file,table,show,confidence,per_policy,FULL
from act_scores import contrast,conditioned

OUT = ROOT/"docs/results-acts-visible"


def report(d,n):
    info = load(DEST/"changes.json")
    train = load(DEST/"final.json")
    t = train["totals"]
    s = train["seconds"]
    first = f"第 {info['first']} 轮" if info["first"] is not None else "没有触发修正"
    text = ["# 看不见敌人生命时，训练奖励要不要改","",
        "当模拟器返回负数表示敌人血量不可读，旧版 PPO 计算奖励时把负的合计值截到 0。"
        "这可能在没有击杀时给出过高的伤害奖励。胜负始终按原生结算。此前的三条训练流和续训保留原口径。","",
        "本组从相同权重、相同 128 轮训练开场、相同采样随机流重跑。只改学习器在战斗结束后使用的公开读数。"
        "任一敌人血量不可见时，沿用上一帧完整可读的敌方总生命。开场即不可读时，整战不发敌方血量进度奖励。"
        "每个比较都使用相同的开场摘要，策略从未接收修正后的数值。","",
        f"首轮涉及缺失值的更新为{first}。共 {info['attempts']} 次尝试、{info['seeds']} 个种子、"
        f"{info['frames']:,} 帧受影响。{info['cold']} 次开场不可读。"
        f"两次训练各含 {t['teams']:,} 次重复尝试，原首领训练 {info['original']} 胜，修正后 {info['corrected']} 胜。"
        f"本次含重放 {t['steps']:,} 步，采样与学习用时 {s/60:.1f} 分钟，每秒 {t['steps']/s:.1f} 步。"
        "训练中的重复开场不计入评测。","",
        f"## 独立标准 A10 双静默猎手评测，每种策略 {n} 局","",
        "| 策略 | 第一幕通过率 | 见到首领后打赢 | 第二幕首战胜 | 第二幕连赢两场 | 最远 |",
        "|---|---|---|---:|---:|---:|"]
    for k,g in d["groups"].items():
        a = g["totals"]
        text.append(f"| {k} | {confidence(g['rates']['enter'])} | {confidence(g['conditional']['boss'])} | "
                    f"{a['first2']} | {a['both2']} | {a['best']} |")
    text += ["",f"固定 {REF}，只替换第一幕首领评分器。第一幕通过率变化 {show(d['effects']['enter'])} 个百分点。"
        f"同开场 {d['boss']['n']} 局。新增 {d['gain']} 局过幕，失去 {d['loss']} 局。"
        "未到首领的所有轨迹完全一致。每个开局按最高分行动直到自然胜负。无中断和宿主错误。","",
        "方括号是按开局配对重采样 5,000 次的 95% 区间。这是发现问题后追加的一次敏感性分析。"
        "无法据此估计更换训练流的波动。没有校正多重比较。","",
        "[训练协议](../evidence/acts-visible-v2.json) · [逐组记录](../../models/acts-v2/visible/exposure.json) · "
        "[测试协议](../evidence/acts-visible-test.json) · [开局对照](teams.csv) · [统计结果](effects.json)",""]
    return "\n".join(text).encode("utf-8")


def export(src=None):
    lock,bank = training()
    reg,_ = continued(lock,bank)
    study = seal(lock,reg,reserve(reg))
    n = study["design"]["teams"]
    old = validate(load(PARENT/"scores"/(REF+".json")),parent_test(lock,reg),REF)
    folder = src/"visible"/f"test-{n}"/"share" if src else OUT/"scores"
    require({f.name for f in folder.glob("*.json")}=={KEY+".json"},"unexpected model")
    data = load(folder/(KEY+".json"))
    new = validate(data,study,KEY)
    runs = {REF:old,KEY:new}
    d = dict(boss=conditioned(old,new,"boss"),groups={k:per_policy(rows) for k,rows in runs.items()},
             effects=contrast([old],[new],FULL),
             gain=sum(a["enter"]<b["enter"] for a,b in zip(old,new,strict=True)),
             loss=sum(a["enter"]>b["enter"] for a,b in zip(old,new,strict=True)))
    files = {"effects.json":data_file(d),"teams.csv":table(runs),"README.md":report(d,n),
             "scores/"+KEY+".json":data_file(data)}
    for name,raw in files.items():
        p = OUT/name
        if src and not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(raw)
        require(p.read_bytes()==raw,"different sensitivity evidence")
    print("PASS",n,"paired credit sensitivity games",d["effects"]["enter"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
