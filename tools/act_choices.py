"""Aggregate the first decision where matched teams diverge, without exporting menu contents."""
from collections import Counter
from act_base import require

CHOICES = {
    "PICK_OFFER_CARD":"拿牌","TRAVEL":"移动","PROCEED":"离开","SKIP":"跳过","SELECT_CARD":"选牌目标",
    "CARD_REWARD_ALT/SKIP":"跳过","REST_OPTION/HEAL":"自疗","REST_OPTION/SMITH":"升级",
    "REST_OPTION/MEND":"帮助队友","SHOP_ENTRY/POTION":"买药","SHOP_ENTRY/RELIC":"买遗物",
    "SHOP_ENTRY/CHARACTER_CARD":"买角色牌","SHOP_ENTRY/COLORLESS_CARD":"买无色牌",
    "SHOP_ENTRY/CARD_REMOVAL":"删牌","REWARD_ITEM/Potion":"领药","REWARD_ITEM/Gold":"领金币",
    "REWARD_ITEM/Relic":"领遗物","REWARD_ITEM/Card":"看卡牌奖励"}
VERBS = {1:"结束回合",3:"出牌",4:"使用药水",5:"丢弃药水",6:"移动"}
FIELDS = ("teams","steps","seat0","seat1","boss_gain","boss_loss","enter_gain","enter_loss",
          "both2_gain","both2_loss","floor_gain","floor_loss")
TITLES = {"boss":"抵达首领","enter":"进入第二幕","both2":"第二幕连胜","floor":"走得更远"}


def action(r,i):
    move = r["moves"][i]
    if move[2] in VERBS:
        return VERBS[move[2]]
    option = next((m for m in r["menu"] if m["step"]==i),None)
    if option is None:
        return "其他战斗动作"
    v = option["move"].split("/")
    name = v[0] if v[0]!="CHOOSE_OPTION" else "/".join(v[1:3])
    return CHOICES.get(name,"其他菜单动作")


def update(group,x,y,i,seat,a,b):
    old,new = action(x,i),action(y,i)
    title = old+" → "+new if old!=new else old+"（同类不同选项）"
    g = group.setdefault(title,Counter(dict.fromkeys(FIELDS,0)))
    g["teams"] += 1
    g["steps"] += i+1
    g["seat"+str(seat)] += 1
    for k in TITLES:
        g[k+"_gain"] += int(b[k]>a[k])
        g[k+"_loss"] += int(b[k]<a[k])


def verify(group,scope,x,y):
    total = Counter()
    for name,g in group.items():
        require(set(g)==set(FIELDS) and all(type(n) is int and n>=0 for n in g.values()) and
                g["seat0"]+g["seat1"]==g["teams"]>0 and g["steps"]>=g["teams"]
                and all(g[k+"_gain"]+g[k+"_loss"]<=g["teams"] for k in TITLES),
                "invalid first action group")
        total.update(g)
    require(total["teams"]==scope.get("changed",0) and
            all(total[k]==scope.get(k,0) for k in ("seat0","seat1")),"first move counts")
    for k in TITLES:
        require(total[k+"_gain"]==sum(a[k]<b[k] for a,b in zip(x,y,strict=True)) and
                total[k+"_loss"]==sum(a[k]>b[k] for a,b in zip(x,y,strict=True)),"different paired outcomes")


def report(data,pairs,scores):
    require(set(data["choices"])==set(data["scope"])=={a+"_"+b for a,b in pairs},"comparison keys")
    lines = ["# 同一局最先改了哪种选择","",
        "一对策略对每个种子最多计一次，只看首个不同的原生操作。表中一行代表一类变化。"
        "如果两边都在出牌，可能换了牌、实例或攻击目标。后续选择也会随局面改变，不能据此把胜负全部归于第一步。","",
        "每个结果列中，左侧为采用新策略后多达成的局数，右侧为失去的局数。"
        "最高楼层一列依次为走得更远和更近的局数。步号从 1 开始。没有选择变化的开局不进表。"
        "开局在不同实验中反复使用，不能跨表累加人数。",""]
    for a,b in pairs:
        key = a+"_"+b
        group = data["choices"][key]
        verify(group,data["scope"][key],scores[a]["rows"],scores[b]["rows"])
        lines += [f"## {a} → {b}",""]
        if not group:
            lines += ["所有开局选择完全一致。",""]
            continue
        lines += ["| 首次分歧 | 局数 | 平均步号 | 抵达首领 | 第一幕通过 | 二幕连胜 | 最高楼层 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name,t in sorted(group.items(),key=lambda v:(-v[1]["teams"],v[0])):
            cells = [f"{t[k+'_gain']} / {t[k+'_loss']}" for k in TITLES]
            lines.append(f"| {name} | {t['teams']} | {t['steps']/t['teams']:.1f} | "+" | ".join(cells)+" |")
        lines.append("")
    lines += ["分组来自本机原始操作回执。公开程序重算每组汇总与逐局成绩之间的总数关系。","",
              "[动作与资源核对](README.md) · [主结果](../README.md) · [过幕稳定性](../STABILITY.md)",""]
    return "\n".join(lines).encode("utf-8")
