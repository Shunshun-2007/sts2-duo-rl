"""Post-hoc diagnostics only. No observations from this module enter training or policy selection."""
from boot import require
from stats_two import outcome
from collections import Counter,defaultdict
import math
import random


def move(m):
    return m["choices"][m["selected"]]


def is_fork(m):
    return m["kind"]=="MAP" and move(m).startswith("TRAVEL/") and sum(
        z.startswith("TRAVEL/") for z in m["choices"])>=2


def card_name(m):
    return move(m).split("/",1)[1] if move(m).startswith("PICK_OFFER_CARD/") else ""


def visible_choices(r):
    return [(m["seat"],m["kind"],move(m)) for m in r["menu"]]


def features(row):
    picks=[m for m in row["menu"] if card_name(m)]
    maps=[m for m in row["menu"] if m["kind"]=="MAP" and move(m).startswith("TRAVEL/")]
    votes=[m for m in maps if is_fork(m)]
    handoff=None
    if row["b2_decks"] is not None:
        gain=[Counter(a)-Counter(b) for a,b in zip(row["b2_decks"],row["b1_decks"])]
        handoff=sum(sum((g&Counter(card_name(m) for m in picks if m["seat"]==j)).values())
                    for j,g in enumerate(gain))
    grouped=defaultdict(list)
    for m in votes:
        grouped[m["floor"]].append(m)
    pairs=agree=conflicts=0
    for _,ms in grouped.items():
        if len(ms)==2 and {m["seat"] for m in ms}=={0,1}:
            pairs+=1
            if move(ms[0])==move(ms[1]):
                agree+=1
            else:
                conflicts+=1
    return dict(picks=[card_name(m) for m in picks],
                offer_count=sum(m["kind"]=="CARD_REWARD" for m in row["menu"]),
                votes=len(maps),fork_votes=[move(m).split("/")[1] for m in votes],
                fork_pairs=pairs,agreements=agree,conflicts=conflicts,handoff=handoff)


def behavior(rows):
    rows2=[r for r in rows if len(r["starts"])==2]
    z=[features(r) for r in rows]
    cards=Counter(x for f in z for x in f["picks"])
    rooms=Counter(x for f in z for x in f["fork_votes"])
    hp1=[sum(r["first_hp"]) for r in rows if r["first_hp"] is not None]
    hp2=[sum(r["starts"][1]["hp"]) for r in rows2]
    def mean(xs):
        return sum(xs)/len(xs) if xs else None
    return dict(teams=len(rows),has_offer=sum(x["offer_count"]>0 for x in z),
                took_card=sum(len(x["picks"])>0 for x in z),
                picked=sum(cards.values()),distinct_cards=len(cards),common_cards=cards.most_common(12),
                picks_with_second=sum(len(x["picks"]) for x in z if x["handoff"] is not None),
                visible_net_gain=sum(x["handoff"] or 0 for x in z),
                forks_by_type=rooms,teams_with_fork=sum(bool(f["fork_votes"]) for f in z),
                eligible_fork_pairs=sum(f["fork_pairs"] for f in z),agreements=sum(f["agreements"] for f in z),
                conflicts=sum(f["conflicts"] for f in z),first_hp=mean(hp1),second_hp=mean(hp2),
                hp_after_two=mean([sum(r["end_hp"]) for r in rows if r["wins"]==2]),
                rounds=[mean([r["rounds"][i] for r in rows if len(r["starts"])>i and outcome(r)!=None])
                        for i in (0,1)],b2_floors=Counter(r["starts"][1]["floor"] for r in rows2))


def mechanism(left,right):
    """Paired *outcome* changes for a pre-fixed intervention. HP is a diagnostic."""
    require(len(left)==len(right)>0,"pair sizes")
    deltas=[]
    same,more,less,menus=0,0,0,0
    for x,y in zip(left,right):
        require(x["seed"]==y["seed"] and x["opening"]==y["opening"],"pair identity")
        if None in (outcome(x),outcome(y)):
            continue
        menus+=int(visible_choices(x)!=visible_choices(y))
        d=sum(y["end_hp"])-sum(x["end_hp"])
        deltas.append(d)
        same+=int(d==0)
        more+=int(d>0)
        less+=int(d<0)
    return dict(n=len(deltas),hp_gain=sum(deltas)/len(deltas) if deltas else None,
                same_hp=same,more_hp=more,less_hp=less,changed_menus=menus)


def paired_replicas(groups,method,baseline,*,budgeted=False):
    # All initializations see the SAME seeds. First average deltas within a seed.
    alts=[(group[method][baseline],group[method]["final"]) for group in groups]
    identities=[[(r["index"],r["seed"],r["opening"]) for r in v] for pair in alts for v in pair]
    require(all(x==identities[0] for x in identities),"misaligned replicate seeds")
    hist=Counter()
    for i in range(len(identities[0])):
        vals=[(outcome(a[i]),outcome(b[i])) for a,b in alts]
        if budgeted:
            vals=[(int(a==1),int(b==1)) for a,b in vals]
        if all(None not in v for v in vals):
            hist[sum(y-x for x,y in vals)]+=1
    n=sum(hist.values())
    if not n:
        return dict(n=0,replicas=len(alts),hist={},mean=None,ci=None,excluded=len(identities[0]))
    rng=random.Random(12053)
    draws=sorted(sum(rng.choices(list(hist),weights=list(hist.values()),k=n))/(n*len(alts))
                 for _ in range(5000))
    return dict(n=n,replicas=len(alts),hist=dict(hist),
                mean=sum(d*f for d,f in hist.items())/(n*len(alts)),
                ci=[draws[125],draws[4874]],excluded=len(identities[0])-n)


def outline(r):
    z=features(r)
    return dict(index=r["index"],seed=r["seed"],outcome=outcome(r),first=r["wins"]>=1,
                hp=sum(r["end_hp"]),hp_pair=r["end_hp"],cards=z["picks"],fork=z["fork_votes"],
                handoff=z["handoff"],steps=r["accepted"],starts=r["starts"],first_hp=r["first_hp"],
                menu=[dict(s=m["seat"],k=m["kind"],f=m["floor"],a=move(m),n=len(m["choices"]),
                           options=m["choices"] if len(m["choices"])>1 and
                               m["kind"] in ("CARD_REWARD","MAP","REWARD") else None,
                           pick=m["selected"])
                      for m in r["menu"][:48]],remaining=max(0,len(r["menu"])-48),
                trace=r["trace"])
