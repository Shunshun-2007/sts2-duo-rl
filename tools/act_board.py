"""Render a portable Chinese paired-game viewer from the verified, public score receipts."""
import argparse
import json
from pathlib import Path
from statistics import mean
from act_base import ROOT,TOOL,load,require
from act_eval import validate,lock_test,compare_prefixes
from act_proof import KEYS
from act_plan import STREAMS,training
from act_report import TARGET,per_policy,pm
from act_path_eval import PATH_KEYS,FILE,path_test
from act_path_report import OUT as PATHS
from act_continue import seal,reserve,LONG
from act_continue_report import OUT as EXT
from act_prep_spec import reserve as reserve_prep,SCOPES
from act_prep import seal as seal_prep
from act_prep_report import OUT as PREP
import act_rescue as rescue
from act_rescue_report import OUT as SIL,TRIPLES
import act_mirror as mirror
from act_mirror_report import OUT as MIRROR
import act_visible as visible
from act_visible_report import OUT as VISIBLE
import act_focus as focus
from act_focus_report import OUT as FOCUS
import act_adapt as adapt
from act_adapt_report import OUT as ADAPT
from act_scores import aligned,KINDS
from act_cases import select
from act_robust import BOSSES

PAGE = TARGET/"index.html"
TEMPLATE = TOOL/"act_board.html"
COLS = ("floor","battles","four","elite","boss","boss_win","enter","fight2","first2","both2",
        "act3","win","boss_hp","boss_turns","uses","picks")
TITLES = dict(base="原模型",potion="仅药水",card="仅选牌",merged="药水＋选牌",M="合并＋选路")
for r in STREAMS:
    for h,name in zip("GBEP",("沿途战斗","加首领专训","加第二幕专训","再加选路"),strict=True):
        TITLES[f"{h}-{r}"] = f"{name} · {r}"
TITLES.update(dict(zip(LONG,("加练沿途","加练首领","三段续训"),strict=True)))
TITLES.update(dict(zip(SCOPES,("再练选牌","再练整备","选牌与整备"),strict=True)))
TITLES.update(dict(zip(rescue.ARMS,("首领自模仿","两段自模仿","新整备与首领自模仿","新整备与两段自模仿"),strict=True)))
TITLES[mirror.KEY] = "首领成对扰动"
TITLES[visible.KEY] = "首领奖励修正"
TITLES[focus.KEY] = "单独续训选牌"
TITLES.update({"deck-B":"新牌组重练首领","deck-E":"新牌组重练两阶段"})


def encode(sets,metrics):
    order = list(sets)
    ref = next(iter(sets.values()))
    seeds = [x["seed"] for x in ref]
    n = len(seeds)
    require(len(set(seeds))==n and set(order)==set(TITLES),"expected all matched policies")
    # Compact per-seed prefix classes. A nonzero class can be compared only within that row.
    openings = [{} for _ in seeds]
    foes = [""]+sorted({r["boss_enemy"] for rows in sets.values() for r in rows if r["boss"]})
    endpoints = {"TUNNELER":"地道虫","THE_INSATIABLE":"无厌沙虫","KNOWLEDGE_DEMON":"知识恶魔"}
    terminal = ["",*endpoints]
    items = {}
    for k,rows in sets.items():
        require([x["seed"] for x in rows]==seeds,"seed drift")
        items[k] = []
        for table,r in zip(openings,rows,strict=True):
            foe = foes.index(r["boss_enemy"])
            require(bool(r["boss"])==bool(foe)==bool(r["boss_prefix"]),"boss identity")
            identity = r["boss_prefix"],foe,r["boss_hp"]
            common = table.setdefault(identity,len(table)+1) if foe else 0
            end = terminal.index(r["last_enemy"]) if r["last_enemy"] in endpoints else 0
            items[k].append([*(r[c] for c in COLS),KINDS.index(r["outcome"]),foe,common,end])
    effects = []
    for name,source,y,x in metrics:
        group = []
        for keys in (x,y):
            group.append(mean(sum(t["enter"] for t in sets[k])/n for k in keys))
        require(source["n_seeds"]==n and abs(source["base"]-group[0])<1.e-12
                and abs(source["treatment"]-group[1])<1.e-12 and
                abs(source["change"]-group[1]+group[0])<1.e-12,"changed headline")
        effects.append(dict(name=name,base=group[0],value=group[1],ci=source["ci95"],streams=max(len(y),len(x)),
                            display=pm(source["change"]),interval=[pm(q) for q in source["ci95"]]))
    return dict(labels=TITLES,order=order,seeds=seeds,cols=(*COLS,"outcome","foe","opening","last"),rows=items,
                foes=[""]+[BOSSES.get(k,k) for k in foes[1:]],terminals=["",*endpoints.values()],
                effects=effects,cases=select(sets))


def registry():
    """Load all held-out panel declarations and recompute each model binding without reading scores."""
    lock,bank = training()
    primary = lock_test(lock)
    paths = path_test(lock,load(FILE))
    reg,_ = reserve(lock,bank)
    extra = seal(lock,reg)
    prep = reserve_prep(reg)
    ready = seal_prep(lock,reg,prep)
    imitation = rescue.seal(lock,reg,prep,rescue.reserve(prep))
    paired = mirror.seal(lock,reg,mirror.reserve(reg))
    corrected = visible.seal(lock,reg,visible.reserve(reg))
    deck = focus.seal(lock,reg,prep,focus.reserve(lock,reg,prep))
    fitted = adapt.seal(lock,reg,prep,adapt.reserve(lock,reg,prep))
    return ((TARGET,primary,KEYS,"groups"),(PATHS,paths,PATH_KEYS,"arms"),
            (EXT,extra,LONG,"groups"),(PREP,ready,SCOPES,"groups"),
            (SIL,imitation,rescue.ARMS,"groups"),(MIRROR,paired,(mirror.KEY,),"groups"),
            (VISIBLE,corrected,(visible.KEY,),"groups"),(FOCUS,deck,(focus.KEY,),"groups"),
            (ADAPT,fitted,adapt.KEYS,"groups"))


def gather():
    runs = {}
    docs = []
    for folder,study,keys,group in registry():
        d = load(folder/"effects.json")
        docs.append(d)
        for k in keys:
            raw = load(folder/"scores"/(k+".json"))
            runs[k] = validate(raw,study,k)
            require(per_policy(runs[k])==d[group][k],"totals drift")
    compare_prefixes(runs)
    aligned(runs[LONG[0]],runs[LONG[1]],"boss")
    aligned(runs[LONG[1]],runs[LONG[2]],"early")
    aligned(runs[mirror.REF],runs[mirror.KEY],"boss")
    aligned(runs[visible.REF],runs[visible.KEY],"boss")
    aligned(runs[adapt.REF],runs["deck-B"],"boss")
    aligned(runs["deck-B"],runs["deck-E"],"early")
    for old,b,new in TRIPLES:
        aligned(runs[old],runs[b],"boss")
        aligned(runs[b],runs[new],"early")
    e,p = ([f"{name}-{r}" for r in STREAMS] for name in ("E","P"))
    return encode(runs,[
        ("战斗专训与合并策略",docs[0]["effects"]["E-merged"]["enter"],e,["merged"]),
        ("增加选路训练",docs[1]["changes"]["P-E"]["enter"],p,e),
        ("原模型加药水和选牌",docs[0]["effects"]["merged-base"]["enter"],["merged"],["base"]),
        ("合并后只改选路",docs[1]["changes"]["M-merged"]["enter"],["M"],["merged"]),
        ("相同选路下增加战斗训练",docs[1]["changes"]["P-M"]["enter"],p,["M"]),
        ("合并后只加通用战斗",docs[0]["effects"]["G-merged"]["enter"],[f"G-{r}" for r in STREAMS],["merged"]),
        ("在新路线上续训",docs[2]["effects"]["long-E_P-9901"]["enter"],["long-E"],["P-9901"]),
        ("只换选牌",docs[3]["effects"]["只改选牌"]["enter"],["ready-deck"],["long-E"]),
        ("只换休息处和商店",docs[3]["effects"]["只改休息处和商店"]["enter"],["ready-camp"],["long-E"]),
        ("再训练选牌和整备",docs[3]["effects"]["两项合计"]["enter"],["ready-both"],["long-E"]),
        ("继续单练选牌",docs[7]["effects"]["enter"],[focus.KEY],[focus.REF]),
        ("新牌组重练首领",docs[8]["effects"]["deck-B_ready-deck"]["enter"],["deck-B"],["ready-deck"]),
        ("续训后加首领自模仿",docs[4]["effects"]["sil-B_long-E"]["enter"],["sil-B"],["long-E"]),
        ("新整备后加首领自模仿",docs[4]["effects"]["ready-sil-B_ready-both"]["enter"],
         ["ready-sil-B"],["ready-both"]),
        ("续训后做成对扰动",docs[5]["effects"]["enter"],[mirror.KEY],[mirror.REF]),
        ("修正不可见血量奖励",docs[6]["effects"]["enter"],[visible.KEY],[visible.REF])])


def render(data):
    tpl = TEMPLATE.read_text(encoding="utf-8")
    require(tpl.count("%PAYLOAD%")==1,"dashboard placeholder")
    raw = json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    return tpl.replace("%PAYLOAD%",raw).encode("utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    doc = render(gather())
    if a.write and not PAGE.exists():
        PAGE.write_bytes(doc)
    require(doc==PAGE.read_bytes(),"changed dashboard")
    print("PASS dashboard",len(TITLES),"arms,",len(doc),"bytes")
