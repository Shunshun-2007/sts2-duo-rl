"""Read completed local blocks without loading the host or model. Rebuild the public training tables."""
from collections import Counter
import argparse
from pathlib import Path
from act_base import ROOT, require, load, BATCH
from act_plan import training, STREAMS, EPOCHS, BLOCK, BANK
from act_proof import RELEASE, publish, KEYS
from act_path_eval import PATH_KEYS,DEV_KEYS
from act_continue import ROUNDS,LONG,REP
from act_prep_spec import SCOPES,N
import act_rescue as rescue
import act_mirror as mirror

STAGE = {"climb":"沿途战斗","boss":"第一幕首领","early":"第二幕前两战"}
DEST = ROOT/"docs/ACTS-TRAINING.md"


def count(lines):
    t = Counter()
    for r in lines:
        t.update(r["games"])
    return t


def window(items,goal):
    t = count(items)
    n = t["teams"]
    success,attempts = (t["four"],n) if goal=="climb" else (t["wins"],t["attempts"])
    return f"{success}/{attempts}（{100*success/attempts:.1f}%）" if attempts else "无战斗"


def summarize(goal,lines,seconds):
    t = count(lines)
    changed = sum(r["events"]["greedy_changed"] for r in lines)
    return dict(**t,updates=sum(r["ppo"]["updates"] for r in lines),
                change=changed/t["eligible"],sps=t["steps"]/seconds,
                policy_sps=(t["steps"]-t["prefix"])/seconds,active_sps=t["eligible"]/seconds,
                min_grad=min(r["ppo"]["grad"] for r in lines),max_kl=max(r["ppo"]["kl"] for r in lines),
                err=max(r["ppo"]["max_error"] for r in lines),first=window(lines[:8],goal),last=window(lines[-8:],goal))


def throughput(files):
    marks = [load(f) for f in sorted(files)]
    if not marks:
        return 0,""
    require(all(m["offset"]==i*BATCH and m["seconds"]>0 and m["calls"]>0
                for i,m in enumerate(marks)),"missing batch or invalid timing")
    secs = sum(m["seconds"] for m in marks)
    steps = sum(m["calls"] for m in marks)
    return len(marks)*BATCH,f"　{steps:,} 次决策，平均每秒 {steps/secs:.1f} 步"


def progress(out,reps):
    print("只读已完成批次。训练中可重复同一开局，正式成绩另算。")
    done,rate = throughput((out/"bank").glob("done-*.json"))
    print(f"初始训练库 {done}/{BANK} 局{rate}")
    for rep in reps:
        for goal in EPOCHS:
            folder = out/"learn"/str(rep)/goal
            marks = [load(f) for f in sorted(folder.glob("done-*.json"))]
            if not marks:
                continue
            require(all(m["first"]==i*BLOCK and m["goal"]==goal and m["rep"]==rep and len(m["curve"])==BLOCK
                        for i,m in enumerate(marks)),"invalid progress sequence")
            lines = [v for m in marks for v in m["curve"]]
            t = summarize(goal,lines,sum(m["seconds"] for m in marks))
            sample = f"{t['teams']} 个新开局" if goal=="climb" else f"{marks[0]['size']} 个来源种子，{t['teams']} 次尝试"
            print(f"{rep} {STAGE[goal]}　{len(lines)}/{EPOCHS[goal]} 轮　{sample}　"
                  f"近 {min(8,len(lines))} 轮{'四胜' if goal=='climb' else '目标战获胜'} {t['last']}　"
                  f"有效学习动作 {t['eligible']:,}　每秒 {t['sps']:.1f} 步")
        scout = out/"learn"/str(rep)/"scout"
        if (scout/"summary.json").is_file():
            g = load(scout/"summary.json")["games"]
            print(f"{rep} 额外训练开局 {g['teams']} 局，其中 {g['enter']} 局到第二幕，{g['early']} 局实际遇战。")
    for goal,budget in ROUNDS.items():
        folder = out/"continue/learn"/goal
        marks = [load(f) for f in sorted(folder.glob("done-*.json"))]
        if marks:
            require(all(m["first"]==i*BLOCK and m["goal"]==goal and m["rep"]==REP and len(m["curve"])==BLOCK
                        for i,m in enumerate(marks)),"invalid continuation sequence")
            lines = [v for m in marks for v in m["curve"]]
            t = summarize(goal,lines,sum(m["seconds"] for m in marks))
            print(f"续训 {STAGE[goal]}　{len(lines)}/{budget} 轮　{t['teams']} 次尝试　"
                  f"有效学习动作 {t['eligible']:,}　每秒 {t['sps']:.1f} 步")
    prep = [load(f) for f in sorted((out/"ready/learn").glob("done-*.json"))]
    if prep:
        require(all(m["epoch"]==i and m["seconds"]>0 for i,m in enumerate(prep)),"bad preparation order")
        total = sum(m["line"]["games"]["steps"] for m in prep)
        games = sum(m["line"]["games"]["teams"] for m in prep)
        sps = total/sum(m["seconds"] for m in prep)
        print(f"首领前整备　{len(prep)}/{N} 轮　{games} 次尝试　{total:,} 次决策　每秒 {sps:.1f} 步")
    for goal in rescue.GOALS:
        marks = [load(f) for f in sorted((out/"rescue/learn"/goal).glob("done-*.json"))]
        if marks:
            require(all(m["batch"]==i and m["goal"]==goal for i,m in enumerate(marks)),"rescue order")
            n = marks[0]["sources"]
            done = min(n,len(marks)*rescue.WIDTH)
            print(f"自模仿 {STAGE[goal]}　已核对 {done}/{n} 个开场，重试 {done*len(rescue.TEMPS)} 次")
    marks = [load(f) for f in sorted((out/"mirror/learn").glob("done-*.json"))]
    if marks:
        require(all(m["epoch"]==i and len(set(m["indices"]))==mirror.SEEDS and m["seconds"]>0
                    for i,m in enumerate(marks)),"paired optimizer order")
        sources = {x for m in marks for x in m["indices"]}
        print(f"首领成对扰动　{len(marks)}/{mirror.EPOCHS} 轮，已使用 {len(sources)} 个来源，"
              f"{len(marks)*mirror.SEEDS} 对，{sum(m['seconds'] for m in marks)/60:.1f} 分钟")
    marks = [load(f) for f in sorted((out/"visible/learn").glob("done-*.json"))]
    if marks:
        require(all(m["first"]==i*BLOCK and m["goal"]=="boss" and m["rep"]==REP
                    for i,m in enumerate(marks)),"credit sensitivity order")
        frames = sum(x[2] for m in marks for v in m["curve"] for x in v["ppo"]["unreadable"])
        print(f"首领奖励修正　{len(marks)*BLOCK}/{ROUNDS['boss']} 轮，遇到不可见读数 {frames:,} 次")
    focus = [load(f) for f in sorted((out/"focus/learn").glob("done-*.json"))]
    if focus:
        from act_focus import N as rounds,indices
        require(all(m["epoch"]==i and m["line"]["indices"]==indices(i) and m["seconds"]>0
                    for i,m in enumerate(focus)),"focus order")
        games = count([m["line"] for m in focus])
        print(f"单独续训第一幕选牌　{len(focus)}/{rounds} 轮，{games['control']} 个开局，"
              f"{games['offer']} 次选牌，每秒 {games['steps']/sum(v['seconds'] for v in focus):.1f} 步")
    from act_adapt import KEYS as adapted,GOALS,COUNT
    for goal in GOALS:
        path = out/"adapt/learn"
        past = list((path/("runs-"+goal)).glob("done-*.json"))
        marks = [load(f) for f in sorted((path/goal).glob("done-*.json"))]
        if past:
            require(len(past)*BATCH<=COUNT and all(m["goal"]==goal and m["first"]==j*BLOCK
                    for j,m in enumerate(marks)),"bad adaptation sequence")
            print(f"新牌组 {STAGE[goal]}　已采集 {len(past)*BATCH}/{COUNT} 局，已训练 {len(marks)*BLOCK}/{ROUNDS[goal]} 轮")
    for root,keys in ((out,KEYS),(out/"path",DEV_KEYS),(out/"continue",LONG),(out/"ready",SCOPES),
                      (out/"rescue",rescue.ARMS),(out/"mirror",(mirror.KEY,)),(out/"visible",("visible-B",)),
                      (out/"focus",("focus-deck",)),(out/"adapt",adapted)):
        for pat,label in (("dev-*","开发"),("test-*","留出")):
            for panel in sorted(root.glob(pat)):
                keys_here = PATH_KEYS if pat=="test-*" and root==out/"path" else keys
                for k in keys_here:
                    n,rate = throughput((panel/k).glob("done-*.json"))
                    if n:
                        print(f"{label} {k}　{n}/{panel.name.split('-')[-1]} 局{rate}")
    if (out/"STOP").exists():
        print("已检测到停止标记。")


def report():
    publish(None,STREAMS)
    lines = ["# 训练过程与资源开销","",
             "这里统计训练成本。单个开场可以反复练习。每次尝试只计一支队伍，双方动作分开记录。"
             "模型强度请看[独立评测](ACTS.md)。","",
             "## 三条训练流","",
             "沿途战斗列出每局是否至少赢四场。首领和第二幕专训按目标战的胜场数除以目标战总场数。"
             "第二幕的一次尝试最多提供两场战斗。首尾各取八轮，抽到的开局和牌组可能不同。","",
             "| 训练流 | 训练范围 | 可用种子 | 尝试 | 开头八轮 | 最后八轮 | 甲有效动作 | 乙有效动作 | 参数更新 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    costs = []
    checks = []
    additional = []
    for rep in STREAMS:
        folder = RELEASE/str(rep)
        for goal in EPOCHS:
            item = load(folder/goal/"final.json")
            curve,elapsed = item["curve"],item["seconds"]
            t = summarize(goal,curve,elapsed)
            size = item["size"] or t["teams"]
            lines.append(f"| {rep} | {STAGE[goal]} | {size} | {t['teams']} | {t['first']} | {t['last']} | "
                         f"{t['seat0']:,} | {t['seat1']:,} | {t['updates']} |")
            costs.append(f"| {rep} | {STAGE[goal]} | {t['steps']:,} | {t['prefix']:,} | {t['eligible']:,} | "
                         f"{t['sps']:.1f} | {t['policy_sps']:.1f} | {t['active_sps']:.1f} | {elapsed/60:.1f} |")
            checks.append(f"| {rep} | {STAGE[goal]} | {t['change']*100:.1f}% | {t['min_grad']:.5f} | "
                          f"{t['max_kl']:.5f} | {t['err']:.2g} |")
        s = load(folder/"scout/summary.json")
        g = s["games"]
        additional.append(f"- {rep} 额外运行 {g['teams']} 个训练开局，其中 {g['enter']} 局进入第二幕，"
                          f"{g['early']} 局实际遇战，耗时 {s['seconds']/60:.1f} 分钟。")
    bank = load(RELEASE/"bank.json")
    h = bank["games"]
    seconds = sum(t[2] for t in bank["batches"])
    lines += ["","## 单宿主速度","",
              "总步速包含从开局重放的已核对动作。策略步速只统计实际运行网络的动作。学习步速只统计目标段内有可打牌且存在选择的动作。"
              "各阶段时间计入宿主启动、采样、优化和写入区块的开销，单列初始采集和补充开局。","",
              "| 训练流 | 范围 | 受理动作 | 重放动作 | 用于学习 | 总步/秒 | 策略步/秒 | 学习步/秒 | 分钟 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|",*costs,"",
              f"- 共享的初始训练库共 {h['teams']} 局，{h['steps']:,} 个动作，"
              f"采样 {seconds/60:.1f} 分钟，平均每秒 {h['steps']/seconds:.1f} 步。",*additional,
              "","## 学习检查","",
              "改选比例指在实际采到的目标决策上，当前模型的最高分行动和冻结合并模型不同的比例。"
              "没有为此再开一局。更新前误差是重新计算的行为分数与采样时记录的分数最大绝对差。","",
              "| 训练流 | 范围 | 改选比例 | 每轮最大梯度范数的最小值 | 轮末最大 KL | 更新前误差 |",
              "|---|---|---:|---:|---:|---:|",*checks,"",
              "[公开数值权重和曲线](../models/acts-v2/) · [重新计算](../tools/act_progress.py)",""]
    return "\n".join(lines)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--reps",type=int,nargs="+",choices=STREAMS,default=STREAMS)
    p.add_argument("--report",action="store_true")
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    if a.report or a.verify:
        data = report().encode("utf-8")
        if a.report and not DEST.exists():
            DEST.write_bytes(data)
        require(DEST.read_bytes()==data,"training table drift")
        print("PASS training tables")
    else:
        progress(a.out,a.reps)
