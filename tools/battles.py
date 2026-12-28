"""Rebuild the two A10 holdout battle tables without the game, Python packages or checkpoints."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"training/sts2-duo/route"))
from campaign import HOLDOUT, PLAN, require, load
from compare_scores import confirmed
from report_duo import battle_path


def stats(rows):
    path = battle_path(rows)
    passed, deaths, rooms = Counter(), Counter({0:path["outside"]}), Counter()
    for i,s in enumerate(path["stages"],1):
        passed[i] = s["won"]
        deaths[i] = s["lost"]
        for k in ("Monster","Elite","Boss"):
            rooms[i,k] = s[k]
    return passed,deaths,rooms


def section(folder, mode):
    scores = {}
    locked = None
    group = "test-"+mode
    for k in HOLDOUT:
        if k.startswith("act1-") and mode=="Dread":
            continue
        doc = confirmed(load(folder/"scores"/group/(k+".json")))
        sig, rows = doc["identity"], doc["rows"]
        require(sig["key"]==k and sig["mode"]==mode and sig["split"]=="test" and
                len(rows)==PLAN["test"] and sig["lock"], "wrong holdout")
        ids = [(r["index"],r["seed"],r["first_priority"]) for r in rows]
        stamp = (sig["campaign"],sig["lock"],ids)
        if locked is None:
            locked = stamp
        require(stamp==locked, "different panel or policies")
        scores[k] = rows
    title = "标准" if mode=="Standard" else "恐惧"
    text = [f"## {title} A10", "", "### 每个模型有多少局赢到了这里", "",
        "| 模型 | 第 2 战 | 第 3 战 | 第 4 战 | 第 5 战 | 第 6 战 | 击败精英 | 进入第二幕 | 整局胜利 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,rows in scores.items():
        wins,_,_ = stats(rows)
        counts = [wins[i] for i in range(2,7)] + [sum(r["elites_won"]>0 for r in rows),
                  sum(r["highest_act"]>=2 for r in rows), sum(r["result"]=="win" for r in rows)]
        text.append(f"| [{key}](results-a10/scores/{group}/{key}.json) | "+" | ".join(map(str,counts))+" |")
    rows = scores["full-9101"]
    wins, deaths, rooms = stats(rows)
    text += ["","### 整局 PPO 模型在哪一战出局","","只看同一份 `full-9101`。死亡列按最后一战所在房间分类。", "",
        "| 第几战 | 打到这里 | 获胜 | 战败 | 该战胜率 | 普通战败 | 精英战败 | 首领战败 | 其他战败 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i in sorted(set(wins) | (set(deaths)-{0})):
        n = wins[i]+deaths[i]
        last = [rooms[i,k] for k in ("Monster","Elite","Boss")]
        cells = [i,n,wins[i],deaths[i],f"{wins[i]/n:.1%}",*last,deaths[i]-sum(last)]
        text.append("| "+" | ".join(map(str,cells))+" |")
    text += ["",f"战斗内出局 {sum(deaths.values())-deaths[0]} 局，战斗外出局 {deaths[0]} 局。", "",
             "### 和历史策略比，哪些种子走得更远", "",
             "每格是一类种子的数量。新旧模型在同一个种子上可能选择不同路线，遇到不同敌人。", "",
             "| 门槛 | 都赢到这里 | 只有整局 PPO 赢到 | 只有历史策略赢到 | 都没赢到 |",
             "|---|---:|---:|---:|---:|"]
    for i in (4,5,6):
        pairs = Counter((u["fights_won"]>=i,v["fights_won"]>=i)
                        for u,v in zip(scores["prior"],rows,strict=True))
        text.append(f"| 赢下第 {i} 战 | {pairs[True,True]} | {pairs[False,True]} | "
                    f"{pairs[True,False]} | {pairs[False,False]} |")
    return text


def build(folder):
    lines = ["# 双静默猎手 · 队伍是在哪一战出局的", "",
             f"每种模式下，各模型都跑完同一批 {PLAN['test']} 个留出种子。每个种子只打一局，按团队计。"
             "战斗编号按这队实际进入战斗的先后排列。商店、休息处和奖励界面不单独计为一战。", "",
             "第一张表从全部队局出发。第二张表的分母只含打到该战的队局，后面的队伍已经过筛选。"
             "第三张表把每个种子的新旧结果并排比较。不同门槛会重复计算同一局，各行不能相加。", "",
             "[回到整体结果和置信区间](results-a10/) · [复核脚本](../tools/battles.py)", ""]
    for mode in ("Standard","Dread"):
        lines += section(folder,mode) + [""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true",help="compare with the published Markdown")
    args = p.parse_args()
    text = build(ROOT/"docs/results-a10")
    if args.check:
        require(text == (ROOT/"docs/BATTLES.md").read_text(encoding="utf-8"), "battle table mismatch")
        print("PASS both holdout battle tables.")
    else:
        print(text,end="")
