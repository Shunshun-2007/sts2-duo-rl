"""Rebuild descriptive and paired statistics (one independent observation per seed)."""
from common0 import require,Counter,digest,load
from analyze import check,outcome,low,early,lineup,rate,quantile
from statistics import mean,median
from collections import defaultdict
from math import ceil
import csv
import json
import random

GOLD="CHOOSE_OPTION/REWARD_ITEM/Gold"
RELIC="CHOOSE_OPTION/REWARD_ITEM/Relic"
SHOP="CHOOSE_OPTION/SHOP_ENTRY/"
REST="CHOOSE_OPTION/REST_OPTION/"
BINARY=("clear","a2","a3","boss_seen","two","four","fight4_win","any_elite","elite_seen","first_elite_win")
COMPARE=(*BINARY,"floor","wins","elite_wins","gold","relic","shop","damage_early","left_gold",
         "gold_delta","left_relic","picks","potions","paid_now","camp","heal","smith","mend","treasure_votes")


def showgame(r):
    check(r)
    require(r["mode"]=="Standard" and r["ascension"]==0 and r["characters"]==["SILENT","SILENT"]
            and r["result"] in ("win","loss") and r["prefix_actions"]==0,"invalid A0 result")
    fights,moves=r["fights"],r["menu"]
    require(all(len(m["options"])==m["n"] and m["move"]==m["options"][m["selected"]] for m in moves),
            "lost alternatives")
    c=Counter()
    for m in moves:
        k,x=m["kind"],m["move"]
        if k=="SHOP" and x.startswith(SHOP):
            c["shop"]+=1
            c["buy_"+x.split("/")[-1].lower()]+=1
            c["paid_now"]+=max(0,m["gold"]-m["after_gold"])
        if k=="REWARD":
            c["gold"]+=int(x==GOLD)
            c["left_gold"]+=int(x=="PROCEED" and GOLD in m["options"])
            c["relic"]+=int(x==RELIC)
            c["left_relic"]+=int(x=="PROCEED" and RELIC in m["options"])
            if x==GOLD:
                c["gold_delta"]+=m["after_gold"]-m["gold"]
                c["gold_positive"]+=int(m["after_gold"]>m["gold"])
            c["opened"]+=int(x=="CHOOSE_OPTION/REWARD_ITEM/Card")
            c["potions"]+=int(x=="CHOOSE_OPTION/REWARD_ITEM/Potion")
        if k=="TREASURE" and x.startswith("CHOOSE_OPTION/TREASURE_RELIC/"):
            c["treasure_votes"]+=1
        if k=="REST" and x.startswith(REST):
            c["camp"]+=1
            c[x.split("/")[-1].lower()]+=1
        if k=="CARD_REWARD":
            c["picks"]+=int(x.startswith("PICK_OFFER_CARD/"))
        c["repeats"]+=int(m["chosen_before"]>0)
    fourth=fights[3] if len(fights)>=4 else None
    elite=[b for b in fights if b["room"]=="Elite"]
    last=fights[-1] if fights and r["final_action"]["combat"] else None
    early_hp=[sum(b["hp"])-sum(b["end_hp"]) for b in fights[:3]]
    row=dict(seed=r["seed"],index=r["index"],split=r["split"],trace=r["trace"],result=r["result"],
          reason=r["reason"],cause=outcome(r),act=r["highest_act"],floor=r["highest_floor"],
          local=r["terminal"]["local"],region=r["terminal"]["region"],steps=r["steps"],
          choices=r["free"],seat0=sum(v[0] for v in r["actions"]),seat1=sum(v[1] for v in r["actions"]),
          priority=r["priority"],wins=r["fights_won"],elite_wins=r["elites_won"],boss_wins=r["bosses_won"],
          clear=int(r["result"]=="win"),a2=int(r["highest_act"]>=2),a3=int(r["highest_act"]>=3),
          boss_seen=int(any(b["room"]=="Boss" and b["act"]==1 for b in fights)),
          two=int(r["fights_won"]>=2),four=int(r["fights_won"]>=4),
          fight4_seen=int(bool(fourth)),fight4_win=int(bool(fourth and fourth["status"]=="won")),
          fight4_room=fourth["room"] if fourth else "",elite_seen=int(bool(elite)),
          first_elite_win=int(bool(elite and elite[0]["status"]=="won")),any_elite=int(r["elites_won"]>=1),
          f4_hp=sum(fourth["hp"]) if fourth else None,elite_n=len(elite),
          damage_early=sum(early_hp),first_n=len(early_hp),last_move=r["final_action"]["move"],
          last_hp=r["final_action"]["hp"],lineup=lineup(last) if last else "",
          low_last=int(low(last)) if last else None,earlier_ko=int(early(last)) if last else None,
          kills=sum(b["status"]=="won" for b in fights),fought=len(fights))
    for k in ("gold","left_gold","gold_positive","gold_delta","relic","left_relic","treasure_votes",
              "potions","opened","picks","repeats","camp","heal","smith","mend","dig","shop","buy_relic",
              "buy_potion","buy_character_card","buy_colorless_card","buy_card_removal","paid_now"):
        row[k]=c[k]
    row["other_rest"]=row["camp"]-sum(row[k] for k in ("heal","smith","mend","dig"))
    row["other_shop"]=row["shop"]-sum(row[k] for k in row if k.startswith("buy_"))
    row["played"]=sum(sum(b["cards"]) for b in fights)
    row["potions_played"]=sum(sum(b["potions"]) for b in fights)
    row["rounds"]=sum(b["rounds"] for b in fights)
    row["fourth_hp"]=sum(fourth["hp"]) if fourth else 0
    row["fourth_turns"]=fourth["rounds"] if fourth else 0
    row["fourth_net_loss"]=sum(fourth["hp"])-sum(fourth["end_hp"]) if fourth else 0
    row["fourth_lineup"]=lineup(fourth) if fourth else ""
    row["first_elite_lineup"]=lineup(elite[0]) if elite else ""
    row["first_elite_hp"]=sum(elite[0]["hp"]) if elite else 0
    row["first_elite_turns"]=elite[0]["rounds"] if elite else 0
    row["fourth_elite"]=int(bool(fourth and fourth["room"]=="Elite"))
    row["fourth_elite_won"]=row["fourth_elite"]*row["fight4_win"]
    row["died_fourth"]=int(bool(fourth and fourth["status"]=="loss"))
    row["died_before_fourth"]=int(r["result"]=="loss" and not fourth)
    row["died_after_fourth"]=int(r["result"]=="loss" and row["fight4_win"])
    row["died_outside_fourth"]=int(r["result"]=="loss")-sum(row[k] for k in (
        "died_fourth","died_before_fourth","died_after_fourth"))
    require(row["other_rest"]>=0 and row["other_shop"]>=0 and row["died_outside_fourth"]>=0,
            "negative residual event count")
    return row


def fight_rows(r):
    k=0
    for j,b in enumerate(r["fights"],1):
        event=any(m["kind"]=="EVENT" and m["act"]==b["act"] and m["floor"]==b["floor"] and
                  m["step"]<b["step"] for m in r["menu"])
        ordinary=b["act"]==1 and b["room"]=="Monster" and not event
        k+=int(ordinary)
        yield dict(index=r["index"],seed=r["seed"],ordinal=j,act=b["act"],floor=b["floor"],
              room=b["room"],hallway=k if ordinary else None,prior_event=event,lineup=lineup(b),
              hp=b["hp"],max_hp=b["max_hp"],end_hp=b["end_hp"],low=low(b),early_ko=early(b),
              hp_delta=sum(b["hp"])-sum(b["end_hp"]),rounds=b["rounds"],status=b["status"],
              combat_steps=b["end"]-b["step"],cards=b["cards"],potions=b["potions"],gold=b["gold"])


def fight_stats(seq):
    return dict(n=len(seq),wins=sum(b["status"]=="won" for b in seq),
                losses=sum(b["status"]=="loss" for b in seq),
                hp=mean(sum(x["hp"]) for x in seq) if seq else None,
                damage=mean(x["hp_delta"] for x in seq) if seq else None,
                rounds=mean(x["rounds"] for x in seq) if seq else None)


def aggregate(detail,fs):
    n=len(detail)
    total=lambda k:sum(r[k] for r in detail)
    require(n and len({r["seed"] for r in detail})==n and total("fought")==len(fs),"team denominator")
    act=[]
    for a in (1,2,3):
        enter=sum(r["act"]>=a for r in detail)
        clear=total(("a2","a3","clear")[a-1])
        bosses=len({b["index"] for b in fs if b["act"]==a and b["room"]=="Boss"})
        act.append(dict(act=a,enter=enter,passed=clear,bosses=bosses,
                       conditional=rate(clear,enter),cumulative=rate(clear,n)))
    stages={str(j):fight_stats([f for f in fs if f["ordinal"]==j]) for j in range(1,max([f["ordinal"] for f in fs]+[0])+1)}
    byroom={k:fight_stats([f for f in fs if f["room"]==k]) for k in ("Monster","Elite","Boss")}
    depths=Counter(x["floor"] for x in detail)
    far=min(detail,key=lambda r:(-r["floor"],r["index"]))
    return dict(n=n,acts=act,totals={k:total(k) for k in detail[0] if all(type(x[k]) is int for x in detail)
                and k not in ("index","region","floor","local","act","priority","f4_hp")},
                histogram={str(i):v for i,v in sorted(depths.items())},max_floor=max(depths),
                mean_floor=mean(x["floor"] for x in detail),median_floor=median(x["floor"] for x in detail),
                p90=quantile(depths,.90),mean_wins=total("wins")/n,max_wins=max(x["wins"] for x in detail),
                deepest=dict(index=far["index"],seed=far["seed"],floor=far["floor"],act=far["act"]),
                first_elite_given_entry=rate(total("first_elite_win"),total("elite_seen")),
                fourth_given_entry=rate(total("fight4_win"),total("fight4_seen")),
                ordinary4=fight_stats([b for b in fs if b["hallway"]==4]),stages=stages,by_room=byroom,
                failures=dict(Counter(x["cause"] for x in detail)),per_seed={k:total(k)/n for k in COMPARE},
                clear=rate(total("clear"),n))


def bootstrap(deltas,n_boot=5000):
    # Deltas are integer sums across matched training replicates; resample distinct game seeds.
    n=len(deltas)
    hist=Counter(deltas)
    if len(hist)==1:
        return [deltas[0]]*2
    # Inverse-CDF draws from exactly the empirical distribution. Stable per metric.
    rng=random.Random(117923)
    population=tuple(deltas)
    simulations=sorted(sum(rng.choices(population,k=n))/n for _ in range(n_boot))
    return [simulations[int(.025*n_boot)],simulations[ceil(.975*n_boot)-1]]


def paired(a,b,metrics=COMPARE):
    """b minus a. Each side is a list of replicas, retaining seeds together in every comparison."""
    require(len(a)==len(b)>0 and a[0],"replicas")
    seed_order=[(x["seed"],x["index"],x["priority"]) for x in a[0]]
    require(len(set(seed_order))==len(seed_order) and all(
        [(x["seed"],x["index"],x["priority"]) for x in side]==seed_order for side in (*a,*b)),
        "not paired by seed")
    reps=len(a)
    results={}
    for metric in metrics:
        diffs=[[t[metric]-c[metric] for c,t in zip(left,right,strict=True)] for left,right in zip(a,b,strict=True)]
        summed=[sum(x) for x in zip(*diffs,strict=True)]
        ci=bootstrap(summed)
        results[metric]=dict(n_seeds=len(seed_order),replicas=reps,
              base=mean(x[metric] for run in a for x in run),treatment=mean(x[metric] for run in b for x in run),
              change=mean(summed)/reps,ci95=[x/reps for x in ci],
              per_replica=[mean(values) for values in diffs],
              improved=sum(x>0 for v in diffs for x in v),regressed=sum(x<0 for v in diffs for x in v))
    return results


def same_encounter(base,new):
    """Descriptive only. Meeting a given enemy is itself a post-policy outcome."""
    require(len(base)==len(new) and len(base)>0,"comparison groups")
    pairs=[]
    for left,right in zip(base,new,strict=True):
        for a,b in zip(left,right,strict=True):
            require((a["seed"],a["priority"])==(b["seed"],b["priority"]),"wrong encounter match")
            pairs.append((a,b))
    seen={}
    for stem,w in (("fourth","fight4_win"),("first_elite","first_elite_win")):
        lineup=stem+"_lineup"
        key=lambda a:(a[lineup],a["fight4_room"] if stem=="fourth" else "Elite")
        both=[(a,b) for a,b in pairs if a[lineup] and b[lineup]]
        same=[(a,b) for a,b in both if key(a)==key(b)]
        stats=dict(both=len(both),same=len(same),gain=sum(b[w]>a[w] for a,b in same),
                   loss=sum(b[w]<a[w] for a,b in same))
        for idx,direction in enumerate(("base","new")):
            seq=[ab[idx] for ab in same]
            stats[direction]=dict(wins=sum(x[w] for x in seq),
                hp=mean(x[stem+"_hp"] for x in seq) if seq else None,
                rounds=mean(x[stem+"_turns"] for x in seq) if seq else None)
        seen[stem]=stats
    return seen


def csv_file(path,data):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=None
        for row in data:
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow({k:json.dumps(v,ensure_ascii=False,separators=(",",":"))
                             if type(v) in (dict,list,tuple) else v for k,v in row.items()})
