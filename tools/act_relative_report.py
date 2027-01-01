"""Side-by-side optimization, pre-test selection, and a second independent five-arm comparison."""
import argparse
from statistics import mean
from collections import Counter

import act_relative as r
import act_relative_eval as e
import act_relative_stats as s
import act_duel as u
import act_duel_bank as d
import act_duel_report as first
import act_duel_protocol as p
from act_base import load,require

NAMES = {d.PARENT:"旧基线",r.ABS:"全原评分",r.ELITE:"精英拆分",r.BOSS:"首领拆分",r.BOTH:"全拆分"}
TAGS = {r.ABS:"原评分",r.BOTH:"拆分评分"}


def train():
    reg,_,_,_,models = r.trained()
    items = []
    lines = ["# 两种评分方式的训练记录","",
             "[同预算登记](../evidence/acts-relative-train.json) · [原训练记录](../results-acts-duel/training.md) · "
             "[新增权重](../../models/acts-v2/duel/relative/) · [两组逐次更新](updates.csv)","",
             "每个房间同一开场的抽样序号、分路和重放长度已逐项核对。初始权重、温度、PPO 步数上限和奖励不变，"
             "改变的是评分的计算方式。策略变化会使不同分支的实际动作数、对局长度及 KL 提前停止的次数不同。","",
             "| 评分 | 房间 | 完整轨迹 | 猎手甲采样 | 猎手乙采样 | 受理动作 | 计时，小时 | 动作/秒 | 最大旧分数误差 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method,path in ((r.ABS,u.model_path),(r.BOTH,r.path)):
        for room in d.ROOMS:
            doc = load(path(room))
            records = [dict(formula=method,**first.by_epoch(room,v))
                       for block in doc["blocks"] for v in block["updates"]]
            items.extend(records)
            seconds = sum(block["seconds"] for block in doc["blocks"])
            steps = sum(v["steps"] for v in records)
            lines.append(f"| {TAGS[method]} | {first.ROOM[room]} | {sum(v['teams'] for v in records):,} | "
                         f"{sum(v['sampled0'] for v in records):,} | {sum(v['sampled1'] for v in records):,} | "
                         f"{steps:,} | {seconds/3600:.2f} | {steps/seconds:.1f} | "
                         f"{max(v['max_error'] for v in records):.3g} |")
    lines += ["","## 每 64 次更新的诊断","",
              "| 房间 | 更新 | 原评分胜率 | 拆分胜率 | 原评分饱和 | 拆分排序饱和 | 原评分熵 | 拆分熵 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for room in d.ROOMS:
        for j in range(0,u.EPOCHS,64):
            arms = [[v for v in items if v["formula"]==m and v["room"]==room and j<v["update"]<=j+64]
                    for m in (r.ABS,r.BOTH)]
            line = [first.ROOM[room],f"{j+1}–{j+64}"]
            line.extend(first.pct(sum(v["won"] for v in z)/sum(v["teams"] for v in z)) for z in arms)
            line.extend(first.pct(mean(v["saturation"] for v in z)) for z in arms)
            line.extend(f"{mean(v['entropy'] for v in z):.3f}" for z in arms)
            lines.append("| "+" | ".join(line)+" |")
    lines += ["","饱和率按每次更新后修正绝对值超过本分量上限的 95% 的候选比例取平均。"
              "原评分统计完整出牌修正，拆分评分统计居中后的牌内排序分量，两者含义有别。熵按采样分布计算。"
              "降低饱和率不代表打得更好，胜率表也含重复开场和持续变化的策略。实际效果由独立测试判断。"]
    return {"training.md":first.as_text(lines),"updates.csv":first.sheet(items)}


def development():
    doc,rows,prior = e.panel("dev")
    chosen = e.selection(prior,doc)
    stats = s.results(doc,rows)
    lines = ["# 在相同开发开局上选择组合","",
             f"两种训练方法的 384 个原策略开发对局摘要全部一致。按预定选择分，"
             f"本次选定 **{NAMES[chosen['winner']]}**。选择结束后才冻结第二次验证。","",
             "| 目标 | 评分 | 第 192 次得分 | 第 384 次得分 | 方法内所选 | 采用该方法 |",
             "|---|---|---:|---:|---:|---|"]
    for room in d.ROOMS:
        for method,source in ((r.ABS,prior),(r.BOTH,doc)):
            values = [p.merit(source["groups"][p.chosen_key(room,{room:t})]["rows"],room) for t in p.CHECKS]
            use = (method==r.BOTH)==(room in r.SPLIT[chosen["winner"]])
            lines.append(f"| {first.ROOM[room]} | {TAGS[method]} | {float(values[0]):.3f} | "
                         f"{float(values[1]):.3f} | {source['selected'][room]} | {'是' if use else '否'} |")
    lines += ["","## 只启用拆分评分的新候选","",
              "下表的“原策略”为旧基线，末行合并两种房间各自选中的拆分版。最终预选组合还会比较两种公式。","",
              *first.summary_rows(stats["groups"]),"",first.performance(stats),"",
              "所有开发开局都参与选型，不计为正式测试。不同房间的选择分不直接比较。"
              "[原评分开发结果](../results-acts-duel/dev.md) · [选择规则](../ACTS-RELATIVE.md)"]
    return {"dev.md":first.as_text(lines),"dev-summary.json":first.data_file(dict(chosen=chosen,**stats))}


def test():
    doc,groups,_ = e.panel("test")
    stats = s.results(doc,groups)
    chosen = stats["winner"]
    summary = stats["groups"]
    primary = stats["primary"]
    top,method = primary[:2]
    lines = ["# 分开学习出牌意愿和牌内排序，过幕率是否提高","",
             f"在另外 {r.N:,} 个开局上，每种部署从头打到自然胜负。旧基线过幕 {first.ci(summary[d.PARENT]['entry'])}，"
             f"预选组合 **{NAMES[chosen]}** 过幕 {first.ci(summary[chosen]['entry'])}。"
             f"相对旧基线净变化 {first.delta(top)} 个百分点，{first.LABEL[top['evidence']]}。","",
             f"同样都是两项专训，原评分全部换成拆分评分，净变化 {first.delta(method)} 个百分点，"
             f"{first.LABEL[method['evidence']]}。这是对评分公式与各自训练权重的检验。"
             "两项专训相对旧基线的贡献还包含训练本身。","",
             "[补充方案](../ACTS-RELATIVE.md) · [训练记录](training.md) · [选型](dev.md) · [冻结权重](../evidence/acts-relative-test.json) · "
             "[逐局表](teams.csv) · [完整数值](effects.json) · [第一次独立测试](../results-acts-duel/)","",
             "## 五组完整对局","",
             "标准 A10，双静默猎手，游戏 0.115.0。旧基线保持训练前的策略。另四组都启用两项专训，"
             "“精英拆分”只替换精英评分公式和对应权重，“首领拆分”只替换首领。每局两席共享参数，确定性贪心，无搜索。","",
             "| 方法 | 首次精英胜 / 到场 | 首领胜 / 到场 | 12 回合内胜首领 | 进二幕 | 通过率 | 二幕首战胜 | 二幕连胜两战 | 三幕 | 通关 | 平均层 | 最远 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in summary.items():
        lines.append(f"| {NAMES[k]} | {v['first']['wins']}/{v['first']['n']} | {v['boss']['wins']}/{v['boss']['n']} | "
                     f"{v['fast']} | {v['entry']['success']} | {first.pct(v['entry']['rate'])} | "
                     f"{v['first2']} | {v['both2']} | {v['act3']} | {v['win']} | {v['mean_floor']:.2f} | {v['farthest']} |")
    lines += ["","## 五次预先指定的配对检验","",
              "| 方法 | 目标 | 配对数 | 胜场 | 新赢 | 丢掉 | 变化和 95% 区间，百分点 | 双侧 p | 校正 p | 判断 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for v in primary:
        lines.append(f"| {NAMES[v['x']]} → {NAMES[v['y']]} | {first.GOAL[v['metric']]} | {v['n']} | "
                     f"{v['left']['success']} → {v['right']['success']} | {v['plus']} | {v['minus']} | "
                     f"{first.delta(v)} | {v['p']:.4g} | {v['holm']:.4g} | {first.LABEL[v['evidence']]} |")
    rooms = stats["rooms"]
    coverage = rooms["boss"]["net4_coverage"]
    lines += ["","五项精确双侧 McNemar 检验一起做 Holm 校正。校正 p 小于 0.05 才标明方向。"
              "单组成功率区间用 Wilson 法。差异使用 5,000 次按开局配对重抽的单项 95% 区间。"
              "后续明细用于描述，比例之差均为百分点。","",
              "## 只把精英战从原评分换成拆分评分","",*first.diagnostics(rooms["first"]),"",
              *first.opponents(rooms["first"]),"",
              "## 只把首领战从原评分换成拆分评分","",*first.diagnostics(rooms["boss"]),"",
              *first.opponents(rooms["boss"],True),"",
              f"前四回合净削血可配对 {coverage.get('paired',0)}/{rooms['boss']['n']}。"
              f"起始血量缺失 {coverage.get('opening',0)}，提前战败 {coverage.get('early_death',0)}，"
              f"后续血量不可见 {coverage.get('masked',0)}。净削血会受到增援、治疗与复起的影响。"
              "战败的封顶回合数计 16。","",
              "## 精英战已改拆分，再把首领战改为拆分","",*first.diagnostics(rooms["boss_with_elite"]),"",
              f"两种精英设置下，切换首领公式的过幕收益之差是 {first.delta(stats['interaction'])} 个百分点。","",
              "## 第一幕失败位置","",
              "| 方法 | 普通战 | 精英 | 首领 | 事件等 | 甲先手过幕 | 乙先手过幕 |","|---|---:|---:|---:|---:|---:|---:|"]
    for k,g in summary.items():
        a = Counter(g["cause"]["1"])
        lines.append(f"| {NAMES[k]} | {a['normal']} | {a['elite']} | {a['boss']} | {a['event']+a['other']} | "
                     f"{first.pct(g['priority'][0]['rate'])} | {first.pct(g['priority'][1]['rate'])} |")
    lines += ["",first.performance(stats),"",
              "每个开局的最早动作分歧、允许的房间、同开场摘要、确定性轨迹和宿主计数都已核对。"
              "本批独立于第一次留出测试，两个检验家族分开报告。实验只使用离线宿主。"]
    return {"README.md":first.as_text(lines),"effects.json":first.data_file(stats),"teams.csv":first.team_table(groups)}


def main(action,write):
    files = {"train":train,"dev":development,"test":test}[action]()
    if write:
        r.OUT.mkdir(exist_ok=True,parents=True)
    for name,raw in files.items():
        path = r.OUT/name
        if write and not path.exists():
            path.write_bytes(raw)
        require(path.read_bytes().replace(b"\r\n",b"\n")==raw,"report mismatch "+name)
    print("PASS relative",action,list(files))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","dev","test"))
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    main(args.action,args.write)
