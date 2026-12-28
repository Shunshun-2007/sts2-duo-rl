"""Team-level scoring. A censoring cap is never a death. Standard library only."""
from boot import require
from duo_eval import wilson, paired_ci
from collections import Counter
import math
import re


def validate_row(r):
    win=r["wins"]
    require(r["result"] in ("team_death","two_wins","decision_cap") and
            (r["result"]=="two_wins")== (win==2) and win in (0,1,2),"bad outcome")
    require(0<=r["priority"]==r["index"]%2 and len(r["starts"]) in (1,2)
            and len(r["starts"])>=win and (win>0)==bool(r["first"]) and
            all(re.fullmatch("[0-9a-f]{64}",r[k]) for k in ("trace","opening")),"bad episode")
    require(len(r["counts"])==len(r["choices"])==3 and
            all(len(a)==len(b)==2 and all(0<=d<=c for c,d in zip(a,b))
                for a,b in zip(r["counts"],r["choices"])) and
            sum(map(sum,r["counts"]))==r["accepted"]>0 and
            sum(r["counts"][0])>0 and
            (win>0 or not sum(r["counts"][1]+r["counts"][2])) and
            bool(sum(r["counts"][2]))==(len(r["starts"])==2),"incoherent stages")
    require(len(r["menu"])==sum(r["counts"][1]) and len(r["end_hp"])==2
            and min(r["end_hp"])>=0,"incoherent observations")
    for j in (0,1):
        require(sum(m["seat"]==j for m in r["menu"])==r["counts"][1][j],"menu ownership")
    for m in r["menu"]:
        require(0<=m["selected"]<len(m["choices"]),"invalid decision")
    if len(r["starts"])==2:
        require(r["starts"][1]["step"]==r["prefix_actions"]+sum(map(sum,r["counts"][:2]))
                and r["starts"][1]["floor"]>=r["starts"][0]["floor"]
                and r["b2_decks"] is not None,"wrong second start")
    if r["result"]=="decision_cap":
        require(r["accepted"]+r["prefix_actions"]==2048,"censoring boundary")
    return r


def outcome(r):
    return None if r["result"]=="decision_cap" else int(r["wins"]==2)


def count(rows):
    require(rows and len({r["seed"] for r in rows})==len(rows),"empty or duplicate seed")
    for r in rows:
        validate_row(r)
    n=len(rows)
    w=sum(r["wins"]==2 for r in rows)
    first=sum(r["wins"]>=1 for r in rows)
    second=sum(len(r["starts"])==2 for r in rows)
    cap=sum(r["result"]=="decision_cap" for r in rows)
    menus=[m for r in rows for m in r["menu"]]
    choices=Counter()
    byseat=[Counter(),Counter()]
    forks=[]
    for m in menus:
        k=m["kind"]
        c=m["choices"]
        move=c[m["selected"]]
        store=byseat[m["seat"]]
        store["menu"]+=1
        store["menu_free"]+=int(len(c)>1)
        choices[k]+=1
        if k=="REWARD" and move=="CHOOSE_OPTION/REWARD_ITEM/Card":
            store["open_card"]+=1
        if k=="CARD_REWARD":
            store["offers"]+=1
            store["picks"]+=int(move.startswith("PICK_OFFER_CARD/"))
            store["skips"]+=int(move.endswith("/SKIP") or move=="SKIP")
        if k=="MAP" and move.startswith("TRAVEL/"):
            store["votes"]+=1
            if sum(a.startswith("TRAVEL/") for a in c)>=2:
                store["forks"]+=1
                forks.append(move.split("/")[1])
    title=["menu","menu_free","open_card","offers","picks","skips","votes","forks"]
    stats={k:[int(c[k]) for c in byseat] for k in title}
    return dict(teams=n,first_wins=first,started_second=second,wins=w,deaths=n-w-cap,
                first_losses=sum(r["result"]=="team_death" and r["wins"]==0 for r in rows),
                capped=cap,rate=w/n,limit_bounds=[w/n,(w+cap)/n],
                wilson95=wilson(w,n) if not cap else None,
                prefix=sum(r["prefix_actions"] for r in rows),
                accepted=sum(r["accepted"] for r in rows),
                eligible=sum(sum(map(sum,r["choices"])) for r in rows),
                events_by_stage=[[sum(r["counts"][p][j] for r in rows) for j in range(2)]
                                 for p in range(3)],
                choices_by_stage=[[sum(r["choices"][p][j] for r in rows) for j in range(2)]
                                  for p in range(3)],
                mean_hp=sum(sum(r["end_hp"]) for r in rows if outcome(r) is not None)/max(1,n-cap),
                intervening_floor=sum(len(r["starts"])==2 and
                                     r["starts"][1]["floor"]>r["starts"][0]["floor"]+1 for r in rows),
                decisions=stats,kinds=choices,fork_types=Counter(forks))


def paired(left,right,*,hybrid=False):
    require(len(left)==len(right)>0 and len({r["seed"] for r in left})==len(left),"pair shape")
    pairs=[]
    changed=0
    for x,y in zip(left,right):
        require(all(x[k]==y[k] for k in ("index","seed","method","split","priority","opening",
                                          "prefix_actions","b1_decks")) and x["starts"][0]==y["starts"][0],
                "opening mismatch")
        if hybrid:
            require(x["first"]==y["first"] and (x["first"] is not None or x["trace"]==y["trace"]),
                    "ablation changed first battle")
            changed+=int(x["menu"]!=y["menu"])
        pairs.append((outcome(x),outcome(y)))
    clean=[(a,b) for a,b in pairs if a is not None and b is not None]
    lo=sum((b or 0)-(1 if a is None else a) for a,b in pairs)/len(pairs)
    hi=sum((1 if b is None else b)-(a or 0) for a,b in pairs)/len(pairs)
    a,b=zip(*clean) if clean else ([],[])
    d=paired_ci(a,b,5000) if clean else {}
    return dict(n=len(pairs),resolved=len(clean),paired= d,unlimited_change_bounds=[lo,hi],
                capped_indices=[x["index"] for x,y in zip(left,right)
                                if None in (outcome(x),outcome(y))],
                same_first_checked=hybrid,different_menus=changed if hybrid else None)
