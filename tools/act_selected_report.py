"""Readable joint ablation and standalone dashboard, built only from checked public summaries."""
import argparse
from collections import Counter
import json

import act_selected as m
import act_selected_stats as stats
from act_duel_stats import aligned
import act_duel_report as fmt
import act_duel_flow as flow
from act_base import TOOL,require
from act_selected import C,E,B,W,A

NAMES = {C:"原策略",E:"只开精英",B:"只开首领",W:"预选组合",A:"原评分合并"}
PANEL = {"duel":"第一批","relative":"第二批"}
ROOMS = ((C,E,"精英模块能否保住更多队伍"),(C,B,"不启用精英模块时的首领表现"),
         (E,W,"启用精英模块后，首领模块还能带来什么"),(A,W,"保持精英不变，只替换首领评分公式"))
CAUSES = dict(normal="普通战",elite="精英战",boss="首领战",event="事件",other="其他")


def switches(panels):
    records = []
    for group,g in panels.items():
        for i,v in enumerate(g[C]):
            rec = dict(panel=group,index=i,seed=v["team"]["seed"],priority=v["team"]["priority"])
            for k in m.ARMS:
                item = g[k][i]
                t = item["team"]
                rec.update({k+"_"+field:t[field] for field in ("enter","boss","boss_win","floor","outcome")})
                rec[k+"_stop"] = flow.STAGES[flow.stage(item)]
            records.append(rec)
    return fmt.sheet(records)


def supplement(data):
    groups = data["groups"]
    report = data["comparisons"]
    check = report[0]
    old,new = groups[C]["entry"],groups[W]["entry"]
    require(check["left"]==old and check["right"]==new,"different primary counts")
    table = ["# 双静默猎手标准 A10，预选组合的开关对照","",
             "[对照设计](../ACTS-SELECTED.md) · [交互图表，下载后打开](index.html) · [逐局表](teams.csv) · "
             "[分段记录](blocks.csv) · [统计明细](effects.json) · [第一批](duel.json) · [第二批](relative.json)","",
             f"原策略过幕 {fmt.ci(old)}。预选组合过幕 **{fmt.ci(new)}**。"
             f"同一开局由失败转为过幕 {check['plus']} 局，反向变化 {check['minus']} 局，"
             f"净增减 {check['plus']-check['minus']:+d} 局，差 {100*check['diff']:+.2f} 个百分点。","",
             "预选组合给第一幕精英加原评分模块，给第一幕首领加拆分评分模块。"
             "两席各自观察并共享权重，从头到尾每步取最高分。第一层起跑，以实际进入第二幕为过幕。"
             "未接入单人老师，没有搜索、读档选优或 Steam 双客户端测试。","",
             "## 两批合计","",
             "| 配置 | 过幕率与 95% 区间 | 见首领 | 赢首领 | 第二幕首战胜 | 二幕前两战连胜 | 三幕 | 通关 | 平均层 | 最远 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in groups.items():
        table.append(f"| {NAMES[k]} | {fmt.ci(v['entry'])} | {v['boss']['n']} | {v['boss']['wins']} | "
                     f"{v['first2']} | {v['both2']} | {v['act3']} | {v['win']} | {v['mean_floor']:.2f} | {v['farthest']} |")
    table += ["","## 它能否稳定过幕","",
              "| 配置 | 第一批 | 第二批 | 猎手甲优先 | 猎手乙优先 | 每 128 局最低至最高 |",
              "|---|---|---|---|---|---|"]
    def short(r):
        return f"{r['success']}/{r['n']}（{fmt.pct(r['rate'])}）"
    for k in groups:
        first,second = [short(data["panels"][k0][k]["entry"]) for k0 in PANEL]
        x,y = map(short,groups[k]["priority"])
        per = [r[k]/m.CHUNKS for r in data["blocks"]]
        table.append(f"| {NAMES[k]} | {first} | {second} | {x} | {y} | {fmt.pct(min(per))} 至 {fmt.pct(max(per))} |")
    shifts = Counter((r["gain"]>0)-(r["gain"]<0) for r in data["blocks"])
    table += ["",f"按生成顺序固定切分 {len(data['blocks'])} 段。预选组合相对原策略，"
              f"{shifts[1]} 段过幕更多，{shifts[0]} 段相同，{shifts[-1]} 段更少。"
              f"预选组合仍有 {new['n']-new['success']:,} 局止步第一幕。"
              "分段极值只描述实际波动。","",
              "## 同一开局的十项比较","",
              "| 配对 | 指标 | 样本 | 左 → 右 | 新增 | 失去 | 变化和 95% 区间，百分点 | 校正后 p |",
              "|---|---|---:|---|---:|---:|---:|---:|"]
    for v in report:
        table.append(f"| {NAMES[v['x']]} → {NAMES[v['y']]} | {fmt.GOAL[v['metric']]} | {v['n']} | "
                     f"{fmt.pct(v['before'])} → {fmt.pct(v['after'])} | {v['plus']} | {v['minus']} | "
                     f"{fmt.delta(v)} | {v['holm']:.4g} |")
    table += ["","单项比例给出 Wilson 区间。差值使用同开局配对重采样 5,000 次的逐项区间，"
              "双侧精确 McNemar 检验在本表十项内进行 Holm 校正。"
              "本表在原试验开始后登记，与两份原始报告共享样本，不算额外独立复现。","",
              "首领模块在开启与关闭精英时的过幕率增量之差为 "
              f"{fmt.delta(data['interaction'])} 个百分点。不同战前状态的两队不直接比较首领击杀速度。","",
              "## 第一幕失败地点","",
              "| 配置 | "+" | ".join(CAUSES.values())+" | 合计 |","|---|"+"---:|"*(len(CAUSES)+1)]
    for k,v in groups.items():
        failures = v["cause"]["1"]
        require(set(failures)<=set(CAUSES),"new failure class")
        table.append("| "+NAMES[k]+" | "+" | ".join(str(failures.get(c,0)) for c in CAUSES)+
                     f" | {sum(failures.values())} |")
    transitions = data["flow"]
    require(sum(r[-1] for r in transitions[:-1])==check["plus"] and sum(transitions[-1][:-1])==check["minus"]
            and transitions[-1][-1]==check["kept"],"stage changes do not match the paired estimates")
    table += ["","### 从哪一关救回了队伍，又在哪一关失去了胜局","",
              f"两种策略都过幕 {check['kept']:,} 局，都未过幕 {check['neither']:,} 局。下表只看结果改变的开局。"
              "战斗顺序和后续路线可能改变，失败地点只用于归类。","",
              "| 止步地点 | 原策略止步，预选组合过幕 | 原策略过幕，预选组合止步 |","|---|---:|---:|"]
    for i,label in enumerate(flow.STAGES[:-1]):
        table.append(f"| {label} | {transitions[i][-1]} | {transitions[-1][i]} |")
    table += ["","## 相同战前状态下的局部表现","",
              "战后生命按两席合计，未胜计零。封顶回合指标中，败局和撤离一律计 16。"
              "只看双方都赢下的回合数可能偏向容易的战斗。前四回合的公开血量变化还会受到治疗和增援影响，不能直接当成出牌伤害。"]
    for x,y,title in ROOMS:
        k = x+"|"+y
        room = data["rooms"][k]
        table += ["",f"### {title}","",NAMES[x]+" → "+NAMES[y],"",*fmt.diagnostics(room),"",
                  *fmt.opponents(room,y!=E)]
        if y!=E:
            cov = room["net4_coverage"]
            table += ["",f"首领战共 {room['n']} 个匹配开场，前四回合有 {cov.get('paired',0)} 对可计算。"
                      f"因开场不显示、过早战败或后续未显示分别排除 {cov.get('opening',0)}、"
                      f"{cov.get('early_death',0)}、{cov.get('masked',0)} 对。"]
    extra = data["added"]
    table += ["","## 证据口径","",
              f"本次只新增 {extra['games']:,} 局，受理 {extra['actions']:,} 个动作。"
              f"宿主计时合计 {extra['seconds']/3600:.2f} 小时，{extra['sps']:.1f} 动作/秒。"
              "不含等待可用内存、重读原记录和生成报告。已有的三项对照从原始运行重新核验。"
              "第一批与第二批各开局的双方动作、局部战斗开场和原生计数均已对齐，没有用其他种子替换失败或异常。"]
    return fmt.as_text(table)


def dashboard(data):
    template = (TOOL/"act_selected_view.html").read_text(encoding="utf8")
    require(template.count("@RESULTS@")==1,"viewer not found")
    info = dict(names=NAMES,panels=PANEL,groups=data["groups"],splits=data["panels"],blocks=data["blocks"],
                changes=data["comparisons"],curves=data["curves"],rooms=data["rooms"],
                stages=flow.STAGES,flow=data["flow"],causes=CAUSES)
    names = {e:fmt.enemy(e) for room in data["rooms"].values() for e in room["enemies"]}
    encoded = json.dumps(dict(info,enemies=names),ensure_ascii=False,allow_nan=False,separators=(",",":"))
    return template.replace("@RESULTS@",encoded.replace("<","\\u003c")).encode("utf8")


def prepare(panels,docs):
    combined = stats.pool(panels)
    data = stats.results(panels,docs)
    data["flow"] = flow.flow(combined[C],combined[W])
    data["curves"] = {}
    for x,y,_ in ROOMS[1:]:
        pairs = aligned(combined[x],combined[y],"Boss")
        data["curves"][x+"|"+y] = [dict(turn=t,n=n,a=a,b=b,plus=plus,minus=minus)
            for t,(n,a,b,plus,minus) in zip(flow.CUTS,flow.curve(pairs),strict=True)]
    return {"README.md":supplement(data),"effects.json":fmt.data_file(data),"blocks.csv":fmt.sheet(data["blocks"]),
            "teams.csv":switches(panels),"index.html":dashboard(data)}


def main(write=False):
    config = m.freeze()
    docs,panels = {},{}
    for k in m.REUSE:
        docs[k],panels[k] = m.verified(k,config)
    files = prepare(panels,docs)
    for filename,contents in files.items():
        path = m.OUT/filename
        if write and not path.exists():
            path.write_bytes(contents)
        require(path.read_bytes().replace(b"\r\n",b"\n")==contents,"different selected report "+filename)
    print("PASS selected policy validation and reports",list(files))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    main(cli.parse_args().write)
