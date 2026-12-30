"""Verify the first changed decision using raw receipts. Share aggregate counters, not inventories."""
import argparse
import math
from pathlib import Path
from collections import Counter
from act_base import ROOT,BATCH,load,digest,require,agreement,read_rows,headroom,validate
from act_scores import score,shape,totals
from act_report import data_file,TARGET
from act_proof import KEYS
from act_plan import STREAMS
from act_dev import DEST as PILOT,FIRST,MAP
from act_path_eval import PATH_KEYS
from act_path_report import OUT as ROUTE
from act_continue_report import OUT as CONT,LONG
from act_prep_report import OUT as READY,SCOPES
from act_rescue_report import OUT as RESCUE,ARMS,TRIPLES
from act_mirror_report import OUT as MIRROR
from act_visible_report import OUT as VISIBLE
from act_focus_report import OUT as FOCUS
from act_adapt_report import OUT as ADAPT,KEYS as FITTED
import act_encounters as encounters
import act_choices as choices
from stock_scoring import verify_native

FOLDERS = (("",KEYS,TARGET),("path",PATH_KEYS,ROUTE),("continue",LONG,CONT),
           ("ready",tuple(SCOPES),READY),("rescue",ARMS,RESCUE),("mirror",("mirror-B",),MIRROR),
           ("visible",("visible-B",),VISIBLE),("focus",("focus-deck",),FOCUS),("adapt",FITTED,ADAPT))
ACTORS = {k:(folder,dest) for folder,keys,dest in FOLDERS for k in keys}
ACTORS["L-9901"] = "path",PILOT
NAMES = dict(potion="药水",offer="选牌",combat="战斗",boss="首领",early="第二幕前两战",
             route="选路",climb="首领前战斗",resources="休息处和商店",prep="选牌与整备")


def comparisons(actors):
    pairs = [("base","potion","potion"),("base","card","offer"),("potion","merged","offer"),
             ("card","merged","potion"),("merged","M","route"),
             ("E-9901","L-9901","route"),("L-9901","P-9901","route")]
    for rep in STREAMS:
        g,b,e,p = [f"{letter}-{rep}" for letter in "GBEP"]
        pairs += [("merged",g,"combat"),(g,b,"boss"),(b,e,"early"),(e,p,"route"),("M",p,"combat")]
    pairs += [("P-9901","long-G","climb"),("long-G","long-B","boss"),("long-B","long-E","early"),
              ("long-E","ready-deck","offer"),("long-E","ready-camp","resources"),
              ("long-E","ready-both","prep"),("ready-deck","ready-both","resources"),
              ("ready-camp","ready-both","offer")]
    pairs.append(("long-E","mirror-B","boss"))
    pairs.append(("long-E","visible-B","boss"))
    pairs.append(("ready-deck","focus-deck","offer"))
    pairs += [("ready-deck","deck-B","boss"),("deck-B","deck-E","early")]
    for x,y,z in TRIPLES:
        pairs += [(x,y,"boss"),(y,z,"early")]
    return {(x,y):scope for x,y,scope in pairs if {x,y}<=set(actors)}


def menu(r,i):
    return next((m for m in r["menu"] if m["step"]==i),None)


def stage(r,i):
    second = 0
    for f in r["fights"]:
        second += int(f["act"]==2)
        if f["step"]<=i<f["end"]:
            if f["act"]==1:
                return "boss" if f["room"]=="Boss" else "climb"
            if f["act"]==2 and second<=2:
                return "early"
            return "late"
    return None


def first(a,b,scope):
    require(all(a[k]==b[k] for k in ("seed","index","initial","priority","ascension","mode","characters")),
            "different reset")
    i = next((i for i,(u,v) in enumerate(zip(a["moves"],b["moves"])) if u!=v),None)
    if i is None:
        require(a["moves"]==b["moves"] and a["trace"]==b["trace"] and score(a)==score(b),
                "identical decisions but different trajectory")
        return None
    u,v = a["moves"][i],b["moves"][i]
    require(u[0]!=v[0] and u[1]==v[1] and u[3:]==v[3:] and u[-1]>=2,"different seat, priority or count")
    l,r = menu(a,i),menu(b,i)
    require((l is None)==(r is None),"different menu presence")
    if l:
        require(all(l[k]==r[k] for k in ("seat","kind","family","act","floor","n","options","hp","gold"))
                and l["selected"]!=r["selected"],"different menu state before first change")
    verbs = {u[2],v[2]}
    if scope=="potion":
        on_item = bool(verbs&{4,5}) or (l and any(
            m["move"] in ("CHOOSE_OPTION/REWARD_ITEM/Potion","CHOOSE_OPTION/SHOP_ENTRY/POTION") for m in (l,r)))
        require(on_item,"change outside potion scope")
        actual = "potion"
    elif scope=="route":
        require(l and l["act"]==1 and l["kind"]=="MAP" and verbs=={6},"change outside travel")
        actual = "route"
    elif scope in ("offer","resources","prep"):
        require(l and not verbs&{4,5},"unexpected inventory operation")
        offer = l["kind"]=="CARD_REWARD" and l["family"]==1 and 12 in verbs and verbs<={11,12}
        resource = l["kind"] in ("REST","SHOP") or (l["kind"]=="CARD_SELECT" and verbs=={7})
        actual = "offer" if offer else "resources" if resource else None
        require(actual and (scope==actual or scope=="prep"),"different menu family")
        if scope!="offer" or "ready" in a.get("_arm","") or "ready" in b.get("_arm",""):
            require(l["act"]==1 and all(i<f["step"] for f in a["fights"] if f["act"]==1 and f["room"]=="Boss"),
                    "change after first boss")
    else:
        actual = stage(a,i)
        require(actual in ("boss","early","climb") and stage(b,i)==actual and 3 in verbs
                and (scope=="combat" or scope==actual),"change outside combat phase")
    return (i,u[1],actual)


def describe(r):
    boss = next((f for f in r["fights"] if f["act"]==1 and f["room"]=="Boss"),None)
    t = Counter(teams=1,steps=r["steps"],free=r["free"],downs=sum(len(d["indices"]) for d in r["downs"]),
                acts0=sum(g[0] for g in r["actions"]),acts1=sum(g[1] for g in r["actions"]),
                uses=len(r["confirmed_use"]),boss=int(bool(boss)))
    t[f"priority{r['priority']}"] += int(r["highest_act"]>=2)
    if boss:
        t.update(boss_gold=sum(boss["gold"]),boss_hp=sum(boss["hp"]),boss_deck=sum(boss["deck"]),
                 boss_potions=sum(boss["step"]<=i<boss["end"] for i,seat in r["confirmed_use"]))
    for m in r["menu"]:
        if m["act"]!=1 or (boss and m["step"]>=boss["step"]):
            continue
        k = m["move"].split("/")[-1]
        if m["kind"]=="CARD_REWARD" and m["family"]==1 and m["n"]>1:
            t["offers"] += 1
            t["taken"] += int(m["move"].startswith("PICK_OFFER_CARD/"))
        if m["kind"]=="REST" and any(option.endswith("/SMITH") for option in m["options"]):
            t["camp"] += 1
            t["smith"] += int(k=="SMITH")
            t["heal"] += int(k=="HEAL")
            t["no_gain"] += int(k=="HEAL" and m["after_hp"]<=m["hp"])
        if m["kind"]=="SHOP":
            t["spending"] += max(0,m["gold"]-m["after_gold"])
            if "SHOP_ENTRY/" in m["move"]:
                t["purchases"] += 1
                t["buy_potion"] += int(k=="POTION")
                t["buy_relic"] += int(k=="RELIC")
    return t


def batch(out,folder,split,key,share,j):
    n = len(share["rows"])
    d = out/folder/f"{split}-{n}"/key
    m = load(d/f"done-{j:03}.json")
    require(m["offset"]==BATCH*j and m["id"]==share["id"] and m["key"]==key and m["seconds"]>0,
            "missing signed result block")
    block = agreement(d,m)
    rows = read_rows(block/"games.jsonl.gz")
    verify_native(block,rows,[share["native"][j]])
    require(len(rows)==BATCH and m["calls"]==sum(r["steps"] for r in rows),"decision count")
    for i,r in enumerate(rows,BATCH*j):
        validate(r,split,i)
        require(score(r)==share["rows"][i],"different published outcome")
        r["_arm"] = key
    return rows,m["seconds"]


def read_scores(pilot):
    split = "dev" if pilot else "test"
    keys = FIRST+MAP if pilot else tuple(k for f,keys,d in FOLDERS for k in keys)
    scores = {}
    for k in keys:
        folder = PILOT if pilot else ACTORS[k][1]
        d = load(folder/"scores"/(k+".json"))
        require(k==d["key"] and d["digest"]==digest({a:v for a,v in d.items() if a!="digest"}),
                "score digest")
        for i,r in enumerate(d["rows"]):
            shape(r,split,i)
        scores[k] = d
    n = len(scores["merged"]["rows"])
    require(n and not n%BATCH and all(len(v["rows"])==n for v in scores.values()),"different panel size")
    return scores,n,split


def pair_batches(keys,pairs):
    """Compare each pair when both policies are present, discard each after its last use."""
    position = {k:j for j,k in enumerate(keys)}
    require(len(position)==len(keys),"duplicate audit key")
    jobs = [[] for _ in keys]
    last = dict(position)
    for x,y in pairs:
        require(x!=y and x in position and y in position,"bad audit comparison")
        when = max(position[x],position[y])
        jobs[when].append((x,y))
        last[x],last[y] = max(last[x],when),max(last[y],when)
    return [(k,jobs[j],[u for u,later in last.items() if later==j]) for j,k in enumerate(keys)]


def gather(out,scores,n,split):
    pairs = comparisons(scores)
    plan = pair_batches(scores,pairs)
    groups = {k:Counter() for k in scores}
    marks = {k:Counter() for k in pairs}
    changes = {a+"_"+b:{} for a,b in pairs}
    second = {k:[] for k in scores}
    elapsed = Counter()
    hist = {k:Counter() for k in scores}
    for j in range(n//BATCH):
        headroom(out)
        blocks = {}
        for k,ready,retire in plan:
            rows,secs = batch(out,ACTORS[k][0],split,k,scores[k],j)
            blocks[k] = rows
            elapsed[k] += secs
            for r in rows:
                groups[k].update(describe(r))
                if split=="test" and any(f["act"]==2 for f in r["fights"]):
                    second[k].append(encounters.extract(r))
                hist[k].update(r["latency_us"])
            del rows
            for x,y in ready:
                for u,v in zip(blocks[x],blocks[y],strict=True):
                    act = first(u,v,pairs[x,y])
                    if act:
                        i,seat,kind = act
                        marks[x,y].update(["changed",kind,"seat"+str(seat)])
                        if split=="test":
                            a,b = (scores[p]["rows"][u["index"]] for p in (x,y))
                            choices.update(changes[x+"_"+y],u,v,i,seat,a,b)
            for name in retire:
                del blocks[name]
        require(not blocks,"unconsumed audit inputs")
        print("checked",split,(j+1)*BATCH,"/",n,"seeds,",len(pairs),"pairings",flush=True)
    for k,g in groups.items():
        h = sorted(hist[k].items())
        require(sum(v for i,v in h)==g["steps"] and h[0][0]>=0,"invalid action latency")
        g["seconds"] = elapsed[k]
        for q in (50,95,99):
            limit = math.ceil(g["steps"]*q/100)
            for i,v in h:
                limit -= v
                if limit<=0:
                    g[f"p{q}"] = i
                    break
    data = dict(split=split,n=n,sources={k:v["digest"] for k,v in scores.items()},groups=groups,
                scope={x+"_"+y:dict(marks[x,y]) for x,y in pairs})
    if split=="test":
        data["encounters"] = second
        data["choices"] = changes
    return data


def check(obj,scores,n,split):
    require(obj["split"]==split and obj["n"]==n and obj["sources"]=={k:v["digest"] for k,v in scores.items()}
            and set(obj["groups"])==set(scores),"wrong audit input")
    for k,d in scores.items():
        t = totals(d["rows"])
        g = Counter(obj["groups"][k])
        require(all(g[u]==t[u] for u in ("teams","boss","boss_hp","steps","uses")) and
                0<=g["no_gain"]<=g["heal"]<=g["camp"] and 0<=g["smith"]<=g["camp"]-g["heal"]
                and g["taken"]<=g["offers"] and g["buy_potion"]+g["buy_relic"]<=g["purchases"] and
                g["acts0"]+g["acts1"]==t["steps"]>=g["free"] and 0<g["seconds"]<1.e8 and
                0<=g["p50"]<=g["p95"]<=g["p99"] and all(g["priority"+str(i)]==
                    sum(r["enter"] for r in d["rows"] if r["priority"]==i) for i in (0,1)),"wrong action totals")
    pairs = comparisons(scores)
    require(set(obj["scope"])=={x+"_"+y for x,y in pairs},"missing pair")
    for (x,y),scope in pairs.items():
        c = Counter(obj["scope"][x+"_"+y])
        allowed = ("boss","early","climb") if scope=="combat" else ("offer","resources") if scope=="prep" else (scope,)
        count = sum(u["trace"]!=v["trace"] for u,v in zip(scores[x]["rows"],scores[y]["rows"],strict=True))
        require(count==c["changed"]==c["seat0"]+c["seat1"]==sum(c[k] for k in allowed),"different trace count")


def report(a):
    n = a["n"]
    data = {k:Counter(g) for k,g in a["groups"].items()}
    steps = sum(g["steps"] for g in data.values())
    name = "开发集" if a["split"]=="dev" else "独立留出集"
    lines = ["# 第一次做出不同选择，发生在哪一步","",
        f"{name}，标准 A10 双静默猎手。每组 {n} 局，{len(data)} 组共 {steps:,} 次受理操作。"
        "以本机完整记录的受理动作为准。开局摘要、先手席位必须相同。首个分歧处核对行动席位、可选动作数和允许改变的范围。"
        "如果是菜单，再核对两份可见选项的完整列表。没有分歧时整局轨迹摘要和成绩必须相同。","",
        "| 对照 → 处理 | 范围 | 首次改变在甲 | 首次改变在乙 | 全局相同 |",
        "|---|---|---:|---:|---:|"]
    for (x,y),scope in comparisons(data).items():
        c = Counter(a["scope"][x+"_"+y])
        lines.append(f"| {x} → {y} | {NAMES[scope]} | {c['seat0']} | {c['seat1']} | {n-c['changed']} |")
    lines += ["","两席共享一次队局结果。最先出现变化的席位可能受到提示出现顺序影响。"
        "第一次分歧之后的牌组、血量、对手和行动顺序都可能变化，不能再把同一步号当作同一状态。","",
        "## 首领之前的整备","",
        "选牌只计可比较的奖励选牌菜单。休息处只统计当时可升级的提示，空疗指选了自疗但自己的血量没有增加。"
        "购药和买遗物按受理的商店选项计。金币支出为商店动作后本席金币净减少的正值之和。","",
        "| 策略 | 拿牌 / 提示 | 升级 / 可升级 | 自疗 | 空疗 | 购药 | 买遗物 | 每局支出 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,t in data.items():
        lines.append(f"| {k} | {t['taken']} / {t['offers']} | {t['smith']} / {t['camp']} | "
                     f"{t['heal']} | {t['no_gain']} | {t['buy_potion']} | {t['buy_relic']} | {t['spending']/n:.1f} |")
    lines += ["","## 见到首领时和整局的情况","",
        "入场血量、牌数、剩余金币为到达首领的队伍两人合计均值。首领用药为每场首领战确认消耗的药水数。"
        "全局用药与倒地均按所有开局平均，倒地可能包含复起后再次倒地。两席各有一半开局优先行动，按各自优先时的过幕局数计。","",
        "| 策略 | 到首领 | 入场血量 | 牌数 | 剩余金币 | 首领用药 | 全局用药 | 倒地 | 甲 / 乙优先过幕 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,t in data.items():
        part = " | ".join(f"{t['boss_'+v]/t['boss']:.2f}" if t['boss'] else "—" for v in ("hp","deck","gold","potions"))
        lines.append(f"| {k} | {t['boss']} | {part} | {t['uses']/n:.2f} | {t['downs']/n:.2f} | "
                     f"{t['priority0']} / {t['priority1']} |")
    lines += ["","## 本机离线速度","",
         "步数按原生受理动作计。步骤延迟从读取到当前帧后开始计时，包括状态投影、本席打分和选动作，"
         "到发出下一步前为止。不同于带宿主往返、宿主启动和等待的整批吞吐。三个延迟分位数单位为毫秒。","",
         "| 策略 | 甲操作 | 乙操作 | 多选操作 | 步/秒 | P50 | P95 | P99 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,t in data.items():
        times = " | ".join(f"{t['p'+str(q)]/1000:.2f}" for q in (50,95,99))
        lines.append(f"| {k} | {t['acts0']:,} | {t['acts1']:,} | {t['free']:,} | {t['steps']/t['seconds']:.1f} | {times} |")
    lines += ["","公开复核通过逐局成绩核对各组总数、轨迹变化次数和先手分组。"
          "首个动作位置、整备和延迟汇总来自本机记录，独立复测需要原始对局。","",
          "[完整计数](counters.json) · [实验方法](../../ACTS.md)",""]
    if a["split"]=="test":
        lines += ["[第二幕两战的开场敌人、入场生命与失败分布](ENCOUNTERS.md)",""]
        lines += ["[第一步分歧与新增、失去的过幕局数](CHOICES.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(source=None,pilot=False):
    scores,n,split = read_scores(pilot)
    dest = (PILOT if pilot else TARGET)/"audit"
    obj = gather(source,scores,n,split) if source else load(dest/"counters.json")
    check(obj,scores,n,split)
    files = [("counters.json",data_file(obj)),("README.md",report(obj))]
    if not pilot:
        files.append(("ENCOUNTERS.md",encounters.panel(obj["encounters"],scores)))
        files.append(("CHOICES.md",choices.report(obj,comparisons(scores),scores)))
    for filename,raw in files:
        f = dest/filename
        if source and not f.exists():
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(raw)
        require(f.read_bytes()==raw,"different action audit")
    print("PASS",split,len(scores),"arms",len(obj["scope"]),"intervention checks per seed")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    p.add_argument("--pilot",action="store_true")
    a = p.parse_args()
    export(a.export,a.pilot)
