"""Read the training logs and the fixed panel. No simulation or model inference."""
import argparse
from statistics import mean

import act_practice as q
import act_practice_stats as stats
import act_duel_report as fmt
from act_base import load,require
from act_practice import G,E,B,H,W

NAMES = {W:"预选组合",G:"两项常规",E:"只换难例精英",B:"只换难例首领",H:"两项难例"}


def training(docs,plan):
    lines = ["# 继续练习的两种办法","",
             "[实验方法](../ACTS-PRACTICE.md) · [训练和评测登记](../evidence/acts-practice-train.json) · "
             "[逐批记录](updates.csv) · [模型与训练证据](../../models/acts-v2/duel/practice/)","",
             "两种练习都从相同的预选模型出发，优化器与价值估计重置。精英用原评分，首领用拆分评分。"
             "每组每个房间固定取最后一次更新的滑动平均。","",
             "| 训练开场 | 房间 | 不同开场 | 更新 | 轨迹 | 受理动作 | 采样甲 / 乙 | 用时，分钟 | 动作/秒 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    for k in q.KINDS:
        for room,doc in docs[k].items():
            seen = set()
            steps,seconds,totals = 0,0.,[0,0]
            for block in doc["blocks"]:
                steps += block["native"]["decisions"]
                seconds += block["seconds"]
                batch = []
                for update in block["updates"]:
                    jobs,v = update["games"],update["ppo"]
                    seen.update(row[0] for row in jobs)
                    seats = [sum(row[j] for row in jobs) for j in (5,6)]
                    for j,count in enumerate(seats):
                        totals[j]+=count
                    batch.append(dict(mode=k,room=room,update=v["epoch"],actions=sum(z[3] for z in jobs),
                        sampled_0=seats[0],sampled_1=seats[1],wins=sum(z[7] for z in jobs),
                        entries=sum(z[8] for z in jobs),down=sum(z[14] for z in jobs),
                        kl=v["kl"],gradient=v["grad"],saturated=v["saturation"],ema=v["ema"]))
                require(sum(v["actions"] for v in batch)==block["native"]["decisions"],"unmatched steps")
                details.extend(batch)
            n = q.UPDATES*q.u.GROUP*q.u.LANES
            label = "难例" if k==q.HARD else "常规"
            lines.append(f"| {label} | {fmt.ROOM[room]} | {len(seen)} | {q.UPDATES} | {n:,} | "
                         f"{steps:,} | {totals[0]:,} / {totals[1]:,} | {seconds/60:.2f} | {steps/seconds:.1f} |")
    lines += ["","总动作包含复放固定开场的动作。采样甲、乙只列真正由对应席位在目标战斗中采样的选择。"
              "时间按训练批次内部计时相加，不含等候、重读和评测。两组打的敌人不同，不能用训练胜率判断哪套模型更强。","",
              "## 练习对手的选择依据","",
              "| 房间 | 遭遇 | 训练开场战绩 | 胜率 | 是否进入难例池 |","|---|---|---:|---:|---|"]
    for room,spec in plan["selection"].items():
        for key,w,n in spec["ranking"]:
            lines.append(f"| {fmt.ROOM[room]} | {fmt.enemy(key)} | {w}/{n} | {w/n:.2%} | "
                         f"{'是' if key in spec['targets'] else '否'} |")
    lines += ["","## 训练中的异常检查","",
              f"核验 {len(details)} 次更新的双席采样数、相对开场、优化器链和新旧策略差异。"
              f"平均 KL 为 {mean(v['kl'] for v in details):.5f}，共 {sum(v['actions'] for v in details):,} 个受理动作。"
              "逐批记录没有写入手牌、原始状态或游戏资源。"]
    return {"training.md":fmt.as_text(lines),"updates.csv":fmt.sheet(details)}


def teams(groups):
    data = []
    for i,base in enumerate(groups[W]):
        item = dict(index=i,seed=base["team"]["seed"],priority=base["team"]["priority"])
        for k in q.ARMS:
            s = groups[k][i]["team"]
            for v in ("enter","boss","boss_win","floor","outcome"):
                item[k+"_"+v] = s[v]
        data.append(item)
    return fmt.sheet(data)


def test(groups,doc,plan):
    result = stats.results(groups,plan,doc)
    summary = result["groups"]
    changes = result["tests"]
    lines = ["# 集中练两类最难的敌人，能否多过第一幕","",
             "[实验设计](../ACTS-PRACTICE.md) · [训练](training.md) · [正式权重登记](../evidence/acts-practice-test.json) · "
             "[逐局对照](teams.csv) · [统计明细](effects.json) · [测试记录](test.json)","",
             f"双静默猎手，标准 A10，游戏 0.115.0。每个模型从头打完 {q.N:,} 个相同新开局。"
             "双常规与双难例训练预算相同，预选组合没有接受追加训练。"
             "各组均为单步贪心，不搜索，无单人老师。","",
             f"双难例过幕 {fmt.ci(summary[H]['entry'])}，较未追加的预选组合变化 {fmt.delta(changes[0])} 个百分点，"
             f"较同预算的双常规变化 {fmt.delta(changes[2])} 个百分点。","",
             "| 组合 | 实际过幕率和 95% 区间 | 首次精英胜 | 见首领 | 12 回合内胜首领 | 二幕连胜两场 | 三幕 | 通关 | 最远 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,g in summary.items():
        lines.append(f"| {NAMES[k]} | {fmt.ci(g['entry'])} | {g['first']['wins']}/{g['first']['n']} | "
                     f"{g['boss']['n']} | {g['fast']} | {g['both2']} | {g['act3']} | {g['win']} | {g['farthest']} |")
    lines += ["","## 事先登记的五项比较","",
              "前三行比较从第一层开始最终过幕的比例。后两行只看难例池中的对手，要求两边开战状态相同。","",
              "| 对照 | 目标 | 配对数 | 左 → 右 | 新增 | 失去 | 变化和区间，百分点 | 校正后 p | 判断 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for v in changes:
        label = "尚不确定" if v["holm"]>=.05 else "有提升证据" if v["diff"]>0 else "有下降证据"
        lines.append(f"| {NAMES[v['x']]} → {NAMES[v['y']]} | {fmt.GOAL[v['metric']]} | {v['n']} | "
                     f"{v['left']['success']} → {v['right']['success']} | {v['plus']} | {v['minus']} | "
                     f"{fmt.delta(v)} | {v['holm']:.4g} | {label} |")
    lines += ["","各组过幕率给出 Wilson 区间。差异按开局配对重抽 5,000 次给出逐项 95% 区间，"
              "五项双侧精确 McNemar 检验一起做 Holm 校正。下列分组仅用于描述，不能单凭某个敌人的变化判定模型优劣。","",
              "## 难例和其他对手分别怎样变化","",
              "| 只换一个房间 | 目标 | 敌人分组 | 开场 | 之前 | 之后 | 变化和区间，百分点 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for x,y,room in q.SQUARE:
        for part,v in result["strata"][x+"|"+y].items():
            lines.append(f"| {NAMES[x]} → {NAMES[y]} | {'首次精英胜' if room=='Elite' else '12 回合内胜首领'} | "
                         f"{'难例' if part=='target' else '其余'} | {v['n']} | {fmt.pct(v['before'])} | "
                         f"{fmt.pct(v['after'])} | {fmt.delta(v)} |")
    for x,y,r in ((G,E,"Elite"),(G,B,"Boss"),(E,H,"Boss")):
        focus = result["rooms"][x+"|"+y]
        lines += ["",f"### {NAMES[x]} → {NAMES[y]}","",*fmt.diagnostics(focus),"",*fmt.opponents(focus,r=="Boss")]
    lines += ["","战后生命对未胜计零，封顶回合数对未胜计 16。"
              "首领的前四回合净削血受治疗、召唤和提前战败影响，只看两边都有公开读数的配对。","",
              f"独立开局 {q.N:,} 个，共运行 {result['games']:,} 局，{result['decisions']:,} 个受理动作。"
              f"批次计时 {result['seconds']/3600:.2f} 小时，平均 {result['sps']:.1f} 动作/秒。"
              "结论限于本次训练随机流、预算和两种取样方式，不用于回选之前的部署。"]
    return {"README.md":fmt.as_text(lines),"effects.json":fmt.data_file(result),"teams.csv":teams(groups)}


def main(stage="test",write=False):
    config = q.contract()
    docs,_ = q.trained(config)
    files = training(docs,config[1])
    if stage=="test":
        doc = load(q.OUT/"test.json")
        groups = q.validate(doc,*q.test_design(config)[:2])
        files.update(test(groups,doc,config[1]))
    if write:
        q.OUT.mkdir(parents=True,exist_ok=True)
    for k,v in files.items():
        p = q.OUT/k
        if write and not p.exists():
            p.write_bytes(v)
        require(p.read_bytes().replace(b"\r\n",b"\n")==v,"different practice results "+k)
    print("PASS checked practice data and reports",list(files))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("train","test"))
    cli.add_argument("--write",action="store_true")
    a = cli.parse_args()
    main(a.stage,a.write)
