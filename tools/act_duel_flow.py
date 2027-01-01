"""Secondary, descriptive diagnostics. Never choose a checkpoint or an arm with a test outcome."""
import argparse
from collections import Counter

import act_duel_bank as d
import act_duel_eval as ev
import act_duel_protocol as p
import act_duel_stats as stats
import act_relative as rel
import act_relative_eval as second
from act_base import require
from act_duel_report import as_text

STAGES = ("首次精英团灭","后续精英团灭","其他首领前失败","首领败北","胜首领未过幕","进入第二幕")
CUTS = (4,6,8,10,12,14,16,20,None)
BANDS = ("不超过 1/3","超过 1/3 至 2/3","超过 2/3")


def stage(r):
    if r["team"]["enter"]:
        return 5
    if r["Boss"]:
        return 4 if p.won(r["Boss"][0]) else 3
    for i,f in enumerate(r["Elite"]):
        if f["status"]=="loss":
            return int(i>0)
    return 2


def flow(left,right):
    cells = Counter()
    for a,b in zip(left,right,strict=True):
        require(all(a["team"][k]==b["team"][k] for k in ("seed","index")),"unpaired games")
        cells[stage(a),stage(b)]+=1
    size = len(STAGES)
    matrix = [[cells[i,j] for j in range(size)] for i in range(size)]
    require(sum(map(sum,matrix))==len(left) and
            sum(matrix[-1])==sum(x["team"]["enter"] for x in left) and
            sum(row[-1] for row in matrix)==sum(x["team"]["enter"] for x in right),"lost entry")
    return matrix


def paired(pairs,success):
    a,b = [[int(success(x[j])) for x in pairs] for j in (0,1)]
    rise = sum(not x and y for x,y in zip(a,b,strict=True))
    fall = sum(x and not y for x,y in zip(a,b,strict=True))
    require(sum(b)-sum(a)==rise-fall,"switch accounting")
    return [len(pairs),sum(a),sum(b),rise,fall]


def band(f):
    return int(3*f["hp"]>f["cap"])+int(3*f["hp"]>2*f["cap"])


def by_opening_hp(pairs,success):
    result = [paired([(a,b) for a,b in pairs if band(a)==i],success) for i in range(len(BANDS))]
    require(list(map(sum,zip(*result)))==paired(pairs,success),"incomplete HP strata")
    return result


def curve(pairs):
    rows = []
    for limit in CUTS:
        rows.append(paired(pairs,lambda f:p.won(f) and (limit is None or f["turns"]<=limit)))
    require(rows[CUTS.index(12)]==paired(pairs,p.fast) and
            all(x[i]<=y[i] for i in (1,2) for x,y in zip(rows,rows[1:])),"inconsistent kill curve")
    return rows


def carry(left,right):
    """Compare the first Elite with later outcomes without selecting survivors in either arm."""
    result = [[0]*5 for _ in range(4)]
    for a,b in zip(left,right,strict=True):
        pair = p.matched(a,b,"Elite")
        if not pair:
            continue
        x,y = pair
        row = result[2*int(p.won(x))+int(p.won(y))]
        for i,v in enumerate((1,bool(a["Boss"]),bool(b["Boss"]),a["team"]["enter"],b["team"]["enter"])):
            row[i]+=v
    require(sum(row[0] for row in result)==sum(bool(r["Elite"]) for r in left),"lost elite start")
    return result


def counts(lines,title,labels,rows):
    lines.extend(["",f"### {title}","","| 条件 | 配对数 | 左侧成功 | 右侧成功 | 新增 | 失去 | 净变化，百分点 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for label,(n,x,y,plus,minus) in zip(labels,rows,strict=True):
        effect = f"{100*(y-x)/n:+.2f}" if n else "—"
        lines.append(f"| {label} | {n} | {x} | {y} | {plus} | {minus} | {effect} |")


def render(groups,relative=False,winner=None):
    old = d.PARENT
    if relative:
        x,e,b,z = rel.ARMS[1:]
        require(winner in rel.ARMS[1:],"missing dev selection")
    else:
        x,e,b,z = d.ARMS
        winner = z
    matrix = flow(groups[old],groups[winner])
    plus,minus = sum(v[-1] for v in matrix[:-1]),sum(matrix[-1][:-1])
    lines = ["# 活过精英之后，有多少局最终过幕","",
             "[主要结果和区间](README.md) · [原始汇总](test.json) · [核验程序](../../tools/act_duel_flow.py)","",
             "以下只作描述，不增加显著性检验，不据此选择模型。每个数是一局双人游戏，两名猎手合算一局。","",
             f"## 整局去向，从 `{old}` 到 `{winner}`","",
             f"{len(groups[old])} 个相同开局中，两边均过幕 {matrix[-1][-1]} 局，新增 {plus} 局，"
             f"同时失去 {minus} 局，净变化 {plus-minus:+d} 局。","",
             "横向读一行，查看原来在某处失败的开局，改用组合后走到了哪里。撤离精英战不等于团灭。"
             "进入第二幕后即计入过幕，后续失败不改变本表。","",
             "| 原策略 ↓ ／ 组合 → | "+" | ".join(STAGES)+" | 合计 |",
             "|---|"+"---:|"*(len(STAGES)+1)]
    for name,row in zip(STAGES,matrix,strict=True):
        lines.append(f"| {name} | "+" | ".join(map(str,(*row,sum(row))))+" |")
    lines += ["| 合计 | "+" | ".join(str(sum(col)) for col in zip(*matrix))+f" | {len(groups[old])} |",
              "","## 只改变精英模块后，首场精英与后续进展","",
              f"左侧 `{x}`，右侧 `{e}`。只收录双方进入相同第一幕首次精英战的局。"
              "“未胜”包括撤离。按战果分组仅用于追踪去向，后续路线、牌组和首领开场可能已经不同。","",
              "| 首次精英结果 | 局数 | 左到首领 | 右到首领 | 左过幕 | 右过幕 |",
              "|---|---:|---:|---:|---:|---:|"]
    categories = ("两边均未胜","由未胜变为胜利","由胜利变为未胜","两边均胜")
    for label,row in zip(categories,carry(groups[x],groups[e]),strict=True):
        lines.append(f"| {label} | "+" | ".join(map(str,row))+" |")
    lines += ["","## 不同开场血量与首领击杀进度","",
              "分组只用开战时两人合计生命占合计上限的比例。每一行的分母含失败者。"
              "首领进度是截至对应回合累计获胜的局数。新增、失去表示同一场战斗的结果改变，分别为左败右胜、左胜右败。"
              "有时间限制时，超时也算该条件下未成功。"]
    for i,(a,k,room) in enumerate(((x,e,"Elite"),(x,b,"Boss"),(e,z,"Boss"))):
        pairs = stats.aligned(groups[a],groups[k],room)
        label = ("首次精英胜利" if not i else "首领 12 回合内胜利")+f"，`{a}` → `{k}`"
        counts(lines,label,BANDS,by_opening_hp(pairs,p.won if not i else p.fast))
        if i:
            counts(lines,f"累计击杀，`{a}` → `{k}`",
                   [f"第 {t} 回合内" if t else "不限回合" for t in CUTS],curve(pairs))
    lines += ["","只在战前状态相符的分支内比较首领效率。两张进度表的开场池可能不同，不能跨表相减。"
              "击杀回合不依赖敌方生命值是否可见。"]
    return as_text(lines)


def main(relative,write):
    if relative:
        doc,groups,_ = second.panel("test")
        data = render(groups,True,doc["selected"]["winner"])
        path = rel.OUT/"flow.md"
    else:
        _,groups = ev.panel("test")
        data = render(groups)
        path = d.OUT/"flow.md"
    if write and not path.exists():
        path.write_bytes(data)
    require(path.read_bytes().replace(b"\r\n",b"\n")==data,"different flow analysis")
    print("PASS paired attrition, survival and boss turns",path.name)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relative",action="store_true")
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    main(args.relative,args.write)
