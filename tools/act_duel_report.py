"""Rebuild public tables, paired results and human-readable explanations from frozen numeric evidence."""
import argparse
import csv
from io import StringIO
from statistics import mean,median
from collections import Counter

import act_duel as u
import act_duel_bank as d
import act_duel_eval as e
import act_duel_protocol as p
import act_duel_stats as s
from act_base import load,require
from act_report import data_file
from act_robust import BOSSES

ROOM = {"Elite":"精英","Boss":"首领"}
ARMS = {p.CONTROL:"原策略","elite":"只改精英","boss":"只改首领","duo":"两项合并"}
MOBS = dict(BOSSES,BYGONE_EFFIGY="旧日雕像",BYRDONIS="多尼斯异鸟",PHANTASMAL_GARDENER="花园幽灵鳗",
            PHROG_PARASITE="异蛙寄生虫",SKULKING_COLONY="鬼祟珊瑚群",TERROR_EEL="骇鳗",
            KIN_FOLLOWER="同族信徒",KIN_PRIEST="同族神官")
GOAL = {"entry":"进入二幕","survival":"首个精英胜","fast":"12 回合内胜首领"}
LABEL = {"gain":"有提升证据","harm":"有退步证据","uncertain":"尚不确定"}


def enemy(k):
    if k in MOBS:
        return MOBS[k]
    return "、".join(MOBS.get(label,label)+(f" × {n}" if n>1 else "") for label,n in Counter(k.split("+")).items())


def title(k):
    if k in ARMS:
        return ARMS[k]
    room,t = p.ISOLATED[k]
    return f"{ROOM[room]} {t}"


def pct(x):
    return f"{100*x:.2f}%"


def ci(v):
    if not v:
        return "—"
    a,b = v["ci"]
    return f"{v['success']}/{v['n']}（{pct(v['rate'])}，{pct(a)} 至 {pct(b)}）"


def delta(v,relative=True):
    s = 100 if relative else 1
    l,r = v["ci"]
    return f"{s*v['diff']:+.2f} [{s*l:+.2f}, {s*r:+.2f}]"


def sheet(records):
    out = StringIO(newline="")
    w = csv.DictWriter(out,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return out.getvalue().encode("utf-8-sig")


def as_text(lines):
    return ("\n".join(lines).rstrip()+"\n").encode("utf-8")


def by_epoch(room,b):
    r = [dict(zip(u.FIELDS,x,strict=True)) for x in b["games"]]
    q = b["ppo"]
    return dict(room=room,update=q["epoch"],teams=len(r),won=sum(v["won"] for v in r),
                safe=sum(v["won"] and not v["down"] for v in r),
                fast=sum(v["won"] and v["turns"]<=12 for v in r),
                retained=mean(v["hp"] if v["won"] else 0 for v in r),
                cost=mean(min(16,v["turns"]) if v["won"] else 16 for v in r),
                enter=sum(v["enter"] for v in r),sampled0=sum(v["p0"] for v in r),sampled1=sum(v["p1"] for v in r),
                replayed=sum(v["prefix"] for v in r),steps=sum(v["steps"] for v in r),
                **{k:q[k] for k in ("grad","kl","entropy","clip","saturation","max_error","active","sd","quality")})


def training():
    reg,_,_,_,bank = u.study()
    entries = bank["entries"]
    lines = ["# 双猎手第一幕定向训练记录","",
             "[训练约定](../evidence/acts-duel-train.json) · [数字权重与记录](../../models/acts-v2/duel/) · "
             "[逐次更新](updates.csv) · [训练方法](../ACTS-DUEL.md)","",
             f"标准 A10，0.115.0，双静默猎手。冻结原策略后从头打了 {len(entries):,} 个训练开局，"
             f"其中 {sum(v['enter'] for v in entries)} 局进入第二幕。后续训练都取自这些开局。"
             "开发集和测试集的实际过幕率另列。","",
             "| 目标 | 开场库 | 用到的不同开场 | 采样整局 | 猎手甲参与更新的动作 | 猎手乙参与更新的动作 | 受理动作总计 | 每秒动作 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    items,info = [],{}
    for room in d.ROOMS:
        record = load(u.model_path(room))
        models = u.validate(record,reg,bank,room)
        updates = [k for block in record["blocks"] for k in block["updates"]]
        epochs = [by_epoch(room,b) for b in updates]
        items.extend(epochs)
        total = sum(v["steps"] for v in epochs)
        samples = sum(v["sampled0"]+v["sampled1"] for v in epochs)
        elapsed = sum(v["seconds"] for v in record["blocks"])
        seen = {g[0] for b in updates for g in b["games"]}
        size = sum(room in v["openings"] for v in entries)
        info[room] = dict(models={k:v["model"] for k,v in models.items()},steps=total,seconds=elapsed,
                          samples=samples,epochs=epochs,seen=len(seen),eligible=size)
        lines.append(f"| {ROOM[room]} | {size:,} | {len(seen):,} | {sum(v['teams'] for v in epochs):,} | "
                     f"{sum(v['sampled0'] for v in epochs):,} | {sum(v['sampled1'] for v in epochs):,} | "
                     f"{total:,} | {total/elapsed:.1f} |")
    seconds = sum(k["seconds"] for k in info.values())
    steps = sum(v["steps"] for v in items)
    lines += ["",f"合计 {sum(v['teams'] for v in items):,} 条自然终局的训练轨迹，"
              f"{steps:,} 次受理动作。其中 {sum(v['replayed'] for v in items):,} 次用于复现开场，"
              f"{sum(k['samples'] for k in info.values()):,} 次参与策略更新。"
              f"累计训练块计时 {seconds/3600:.2f} 小时，合计 {steps/seconds:.1f} 动作/秒。"
              "计时含重置、前缀、目标战、后续对局、更新和写入，未计入开场库采集、批间等待和独立复核。"
              "同开场三路会共享难度，且有重复开场，因此不能用这里的胜率估计部署效果。","",
              "## 采样时的表现与更新质量","",
              "| 目标 | 更新区间 | 目标战胜 | 无人倒地胜 | 12 回合内胜 | 胜后血量，未胜算零 | 胜利用时，封顶 16 | 平均 KL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for room,t in info.items():
        for j in range(0,u.EPOCHS,64):
            w = t["epochs"][j:j+64]
            n = sum(v["teams"] for v in w)
            lines.append(f"| {ROOM[room]} | {j+1}–{j+len(w)} | {pct(sum(v['won'] for v in w)/n)} | "
                         f"{pct(sum(v['safe'] for v in w)/n)} | {pct(sum(v['fast'] for v in w)/n)} | "
                         f"{mean(v['retained'] for v in w):.2f} | {mean(v['cost'] for v in w):.2f} | "
                         f"{mean(v['kl'] for v in w):.5f} |")
    lines += ["","战败或撤离在封顶回合指标里一律计 16。按受理动作更新，两个席位的贡献共享同一条团队结果。"
              f"重算旧分数的最大误差为 {max(v['max_error'] for v in items):.3g}，"
              f"每次更新的最大梯度范数中位数为 {median(v['grad'] for v in items):.4f}。"
              f"共 {sum(v['active'] for v in items):,} 条轨迹与同开场另外两路的平均收益不同。"
              "每个块已对照原生胜负与决策计数，未完成、异常和未识别项均为零。","",
              "## 部署候选的参数摘要",""]
    for room,t in info.items():
        lines.extend(f"- {ROOM[room]}，第 {j} 次更新 `{v}`" for j,v in t["models"].items())
    return {"training.md":as_text(lines),"updates.csv":sheet(items)}


def summary_rows(stats):
    table = ["| 策略 | 组内局数 | 见精英 | 首个精英胜 | 见首领 | 首领 12 回合内胜 | 进二幕 | 过幕率 | 二幕首战胜 | 二幕连胜两战 | 三幕 | 通关 | 平均层 | 最远 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in stats.items():
        table.append(f"| {title(k)} | {v['n']} | {v['first']['n']} | {v['first']['wins']} | "
                     f"{v['boss']['n']} | {v['fast']} | {v['entry']['success']} | {pct(v['entry']['rate'])} | "
                     f"{v['first2']} | {v['both2']} | {v['act3']} | {v['win']} | {v['mean_floor']:.2f} | "
                     f"{v['farthest']} |")
    return table


def performance(stat):
    n = stat["native"]
    return (f"整批 {n['teams']:,} 局，宿主受理 {n['decisions']:,} 个动作，计时 {stat['seconds']/3600:.2f} 小时，"
            f"平均每秒 {stat['steps_per_second']:.1f} 个动作。"
            f"截断 {n['caps']}，中止 {n['aborts']}，遗弃 {n['abandoned']}，错误 {n['errors']}，"
            f"顺序违规 {n['order']+n['choice_order']}，溢出 {n['overflows']}，"
            f"未映射 {n['unmapped']}，未知词表项 {n['unknown']}。")


def dev():
    doc,rows = e.panel("dev")
    stat = s.results(doc,rows)
    chosen = doc["selected"]
    lines = ["# 开发集如何确定精英战和首领战权重","",
             f"同一批 {d.SIZES['dev']} 个开发开局。前五组确定每个房间的权重，第六组使用选好的组合。"
             f"精英取第 {chosen['Elite']} 次、首领取第 {chosen['Boss']} 次更新的指数移动平均。"
             "这个分区参与了选型，单独报告，不并入正式测试。","",
             "| 候选 | 预定选择分 | 采用 |","|---|---:|---|"]
    for k,(room,t) in p.ISOLATED.items():
        lines.append(f"| {title(k)} | {float(p.merit(rows[k],room)):.3f} | {'是' if chosen[room]==t else '否'} |")
    lines += ["","不同房间的选择分不互相比较。得分公式和同分处理见[预先登记的训练方案](../evidence/acts-duel-train.json)。",
              "",*summary_rows(stat["groups"]),"",performance(stat),"",
              "[开发集逐局摘要](dev.json) · [验证方法](../ACTS-DUEL.md) · [训练记录](training.md)"]
    return {"dev.md":as_text(lines),"dev-summary.json":data_file(stat)}


def team_table(groups):
    records = []
    for key,rows in groups.items():
        for r in rows:
            team = r["team"]
            row = dict(policy=key,**team)
            row["elite_rooms_act1"] = len(r["Elite"])
            for room in d.ROOMS:
                f = r[room][0] if r[room] else {}
                for name in ("anchor","enemy","floor","turns","hp","cap","status","left","down","plays",
                             "uses","opening","after4"):
                    row[room.lower()+"_first_"+name] = f.get(name)
            records.append(row)
    return sheet(records)


def diagnostics(room):
    fmt = {"wins":("胜率",True),"safe":("无人倒地胜率",True),"down":("有人倒地比例",True),
           "down_count":("每场倒地人次",False),"hp":("战后总生命，未胜为零",False),
           "hp_double":("双方都赢时的战后总生命",False),"turns_double":("双方都赢时的回合数",False),
           "plays_double":("双方都赢时的出牌张数",False),"fast":("12 回合内胜率",True),
           "restricted":("封顶回合数，未胜为 16",False),"net4":("前四回合每回合敌方总生命净减少",False)}
    table = ["| 同开场指标 | 配对数 | 改前 | 改后 | 变化和 95% 区间 |","|---|---:|---:|---:|---:|"]
    for key,v in room["effects"].items():
        label,percent = fmt[key]
        if v is None:
            table.append(f"| {label} | 0 | — | — | — |")
            continue
        show = pct if percent else lambda x:f"{x:.2f}"
        table.append(f"| {label} | {v['n']} | {show(v['before'])} | {show(v['after'])} | {delta(v,percent)} |")
    return table


def opponents(room,boss=False):
    metric = "12 回合内胜" if boss else "无人倒地胜"
    table = [f"| 遭遇 | 次数 | 胜场 | 新赢 | 丢掉 | 胜率变化，百分点 | {metric} |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k,v in sorted(room["enemies"].items(),key=lambda item:(-item[1]["n"],item[0])):
        a,b = v["fast" if boss else "safe"]
        table.append(f"| {enemy(k)} | {v['n']} | {v['wins'][0]} → {v['wins'][1]} | {v['plus']} | {v['minus']} | "
                     f"{100*v['delta']:+.2f} | {a} → {b} |")
    return table


def test():
    doc,rows = e.panel("test")
    stats = s.results(doc,rows)
    groups = stats["groups"]
    parent,duo = groups[p.CONTROL],groups["duo"]
    primary = stats["primary"]
    total,elite,boss = primary[:3]
    chosen = doc["selected"]
    marker = "组合的过幕率低于一半，离稳定通过第一幕还有距离。" if duo["entry"]["rate"]<.5 else ""
    lines = ["# 精英战生存与首领输出能否提高第一幕通过率","",
             f"标准 A10，游戏 0.115.0，双静默猎手，两个 AI 共享参数。每组从头打完同一批 {duo['n']:,} 个新开局。"
             f"精英使用第 {chosen['Elite']} 次、首领使用第 {chosen['Boss']} 次更新的滑动平均。"
             "每一步只由当前行动席按合法候选贪心决策，不搜索、不读对方私有牌面、不回滚。","",
             f"原策略进入第二幕 {ci(parent['entry'])}。两项合并为 {ci(duo['entry'])}。"
             f"同一批开局新增 {total['plus']} 局过幕，丢掉 {total['minus']} 局，"
             f"净变化 {delta(total)} 个百分点，{LABEL[total['evidence']]}。{marker}","",
             f"只换精英模块，首次精英战胜率变化 {delta(elite)} 个百分点，{LABEL[elite['evidence']]}。"
             f"只换首领模块，12 回合内战胜首领的比例变化 {delta(boss)} 个百分点，{LABEL[boss['evidence']]}。","",
             "[训练记录](training.md) · [开发集选择](dev.md) · [逐局表](teams.csv) · [全部数值](effects.json) · "
             "[冻结记录](../evidence/acts-duel-test.json) · [复现说明](../ACTS-DUEL.md)","",
             "## 四组从第一层开始的完整对局","",*summary_rows(groups),"",
             "过幕按实际进入第二幕计。二幕连胜两战要求进入第二幕后遇到的前两场都赢。"
             "已到首领房的队伍受此前策略影响，直接比较四组的条件胜率可能混入到达队伍差异。","",
             "## 预先指定的七次配对比较","",
             "| 变化 | 目标 | 分母 | 胜场变化 | 新赢 | 丢掉 | 变化和 95% 区间，百分点 | 双侧 p | 校正 p | 证据 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for v in primary:
        lines.append(f"| {title(v['x'])} → {title(v['y'])} | {GOAL[v['metric']]} | {v['n']} | "
                     f"{v['left']['success']} → {v['right']['success']} | {v['plus']} | {v['minus']} | "
                     f"{delta(v)} | {v['p']:.4g} | {v['holm']:.4g} | {LABEL[v['evidence']]} |")
    rooms = stats["rooms"]
    vis = rooms["boss"]["net4_coverage"]
    lines += ["","七项精确 McNemar 双侧检验一起做 Holm 校正，校正后 p 小于 0.05 才标明方向。"
              "单组成功率区间用 Wilson 法。差异按队伍开局配对重抽 5,000 次，方括号为各自的 95% 区间。"
              "下列逐敌人、生命、回合、先手和交互分析用于定位问题，无单独显著性结论。表内比例之差均以百分点表示。","",
              "## 同样的精英开场，能否保住人和血量","",
              "只加精英模块，与原策略的首个精英开场逐一对齐。有队员当场倒地再复起也计倒地。"
              f"两边撤离数分别为 {parent['first']['left']} 和 {groups['elite']['first']['left']}。"
              "未胜的战后生命计零，另看两边都赢的子集。","",
              *diagnostics(rooms["first"]),"",*opponents(rooms["first"]),"",
              "## 同样的首领开场，能否更快取胜","",
              "只加首领模块，与原策略面对同样的首领和手头资源。封顶用时只对赢的局按实际回合数取至多 16，战败统一计 16。"
              "直接看双方都赢的回合数会排除翻盘与退步，不能单凭这一行判断效率。","",
              *diagnostics(rooms["boss"]),"",*opponents(rooms["boss"],True),"",
              f"前四回合净削血有 {vis.get('paired',0)}/{rooms['boss']['n']} 对可比。"
              f"开场读数不可见 {vis.get('opening',0)} 对，提前战败 {vis.get('early_death',0)} 对，"
              f"后续读数不可见 {vis.get('masked',0)} 对，按此顺序归类。"
              "该指标统计可见敌方总生命净变化，提前胜利按清零，增援、治疗和复起可能抵消伤害。","",
              "### 已换精英模块，再加首领模块","",*diagnostics(rooms["boss_with_elite"]),"",
              f"首领模块在开启和关闭精英模块时的过幕收益之差为 {delta(stats['interaction'])} 个百分点。"
              "这是从第一层起算的配对差中之差。","",
              "## 失败位置与出手顺序","",
              "| 策略 | 第一幕普通战 | 精英 | 首领 | 事件等 | 第二幕战败 | 第三幕战败 | 甲先手过幕 | 乙先手过幕 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,g in groups.items():
        v = Counter(g["cause"]["1"])
        lines.append(f"| {title(k)} | {v['normal']} | {v['elite']} | {v['boss']} | {v['event']+v['other']} | "
                     f"{sum(g['cause']['2'].values())} | {sum(g['cause']['3'].values())} | "
                     f"{pct(g['priority'][0]['rate'])} | {pct(g['priority'][1]['rate'])} |")
    lines += ["","先手指双方都可行动时的初始优先席。第一幕失败按实际最后一战或非战斗终止归类，可能包含第二个及之后的精英。","",
              "## 复核信息","",performance(stats),"",
              "| 单项开关 | 首次分歧局数 | 甲先改 | 乙先改 |","|---|---:|---:|---:|"]
    for edge,v in stats["edges"].items():
        left,right = edge.split("|")
        lines.append(f"| {title(left)} → {title(right)} | {v['teams']} | {v['seat'][0]} | {v['seat'][1]} |")
    lines += ["","只改变一个模块时，第一次动作变化必须发生在指定房间的战斗中，并包含出牌选择。"
              "相同起点的两条平行比较也核对最早的分歧。未分歧的整局摘要必须相同。"
              "结果来自离线宿主。没有进行 Steam 双客户端验证，也没有把训练或复验重复计入正式样本。"]
    return {"README.md":as_text(lines),"effects.json":data_file(stats),"teams.csv":team_table(rows)}


def main(which,write):
    outputs = {"train":training,"dev":dev,"test":test}[which]()
    if write:
        d.OUT.mkdir(exist_ok=True,parents=True)
    for name,contents in outputs.items():
        path = d.OUT/name
        if write and not path.exists():
            path.write_bytes(contents)
        require(path.read_bytes().replace(b"\r\n",b"\n")==contents,"different report "+name)
    print("PASS",which,"tables",list(outputs))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("which",choices=("train","dev","test"))
    cli.add_argument("--write",action="store_true")
    arg = cli.parse_args()
    main(arg.which,arg.write)
