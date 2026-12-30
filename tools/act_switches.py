"""Readable 2 x 2 potion / card ablation. Use the existing scores and exact same effects as the main report."""
import argparse
from act_base import require,load
from act_plan import training
from act_eval import lock_test,validate
from act_report import TARGET,COMPARISONS,FULL,contrast,interaction,show,confidence,per_policy

LABELS = {"base":"原始模型","potion":"只加药水","card":"只加选牌","merged":"两项都加"}
CHECKS = (("four","至少四胜"),("elite","至少一次精英胜"),("boss","见第一幕首领"),("enter","过第一幕"))


def effects(runs):
    d = {b+"-"+a:contrast([runs[a]],[runs[b]],FULL) for a,b,_ in COMPARISONS if a in LABELS and b in LABELS}
    d["interaction"] = interaction(runs)
    return d


def report(runs,d):
    n = len(runs["base"])
    rows = ["# 药水与选牌合并以后，哪些开局走得更远","",
            f"标准 A10 双静默猎手，每份模型都从同样的 {n} 个开局各打一次。"
            "两项开关只控制额外训练的评分器，原模型也能选择药水和卡牌。"
            "这四组都没有叠加后续的战斗或路线训练。","",
            "| 策略 | 至少四胜 | 至少一次精英胜 | 见首领 | 通过第一幕与 95% 区间 | 平均层 | 每局用药 | 每局拿牌 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,title in LABELS.items():
        group = per_policy(runs[k])
        t = group["totals"]
        rows.append(f"| [{title}](scores/{k}.json) | {t['four']} | {t['elite']} | {t['boss']} | "
                    f"{confidence(group['rates']['enter'])} | {t['floor']/n:.2f} | {t['uses']/n:.2f} | {t['picks']/n:.2f} |")
    rows += ["","至少四胜和精英胜按完整游戏累计。用药只统计宿主确认消耗的药水，拿牌统计卡牌奖励中的选牌操作。"
             "两项均为全程总数除以全部开局数，走得更远也会增加使用机会。","",
             "## 加入每个组件，净变化有多大","",
             "每格是同种子做差的平均值与 95% 配对区间。前四列单位为百分点，最后一列为层。","",
             "| 改动 | 至少四胜 | 精英胜 | 见首领 | 过第一幕 | 平均层 |",
             "|---|---:|---:|---:|---:|---:|"]
    pairs = [(a,b,title) for a,b,title in COMPARISONS if a in LABELS and b in LABELS]
    for a,b,title in [*pairs,("","","交互效应")]:
        current = d[b+"-"+a if a else "interaction"]
        cells = [show(current[k]) for k,_ in CHECKS]+[show(current["floor"],False)]
        rows.append(f"| {title} | "+" | ".join(cells)+" |")
    rows += ["","交互效应等于“已有药水时增加选牌的变化”减去“原模型增加选牌的变化”。"
             "区间跨零时，当前样本还不足以判断两项叠加是否有额外收益。","",
             "## 哪边获益，哪边退步","",
             "每格是改动后新达标的局数 / 原先达标而改动后没达标的局数。"
             "例如一个开局从没见到首领变为见到首领，只计入该列左侧一次。不同列可以包含同一局。","",
             "| 改动 | 至少四胜 | 精英胜 | 见首领 | 过第一幕 | 楼层更远 / 更近 |",
             "|---|---:|---:|---:|---:|---:|"]
    for a,b,title in pairs:
        entry = d[b+"-"+a]
        cells = [f"{entry[k]['improved']} / {entry[k]['regressed']}" for k in (*[q[0] for q in CHECKS],"floor")]
        rows.append(f"| {title} | "+" | ".join(cells)+" |")
    rows += ["","单组比例使用 Wilson 区间。差值按开局配对重抽 5,000 次，仅作分项诊断，未校正多次比较。"
             "两边都没有成功的指标，重抽差值恒为零。这种情况不能证明总体成功率为零或两套策略完全等效。","",
             "[测试登记](../evidence/acts-test.json) · [合并方式和复现步骤](../ACTS.md)",""]
    return "\n".join(rows).encode("utf-8")


def main(write=False):
    lock,_ = training()
    panel = lock_test(lock)
    runs = {k:validate(load(TARGET/"scores"/(k+".json")),panel,k) for k in LABELS}
    result = effects(runs)
    full = TARGET/"effects.json"
    if full.exists():
        main_effects = load(full)["effects"]
        require(all(main_effects[k]==v for k,v in result.items()),"four-way effects do not match main report")
    raw = report(runs,result)
    path = TARGET/"SWITCHES.md"
    if write and not path.exists():
        path.write_bytes(raw)
    require(path.read_bytes()==raw,"changed potion/card report")
    print("PASS 2 x 2 intervention",panel["design"]["teams"],"paired team seeds")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    main(p.parse_args().write)
