"""Portable, team-level scores. No PyTorch or simulator required for the checks."""
import re
from collections import Counter
from act_base import MODE, require, digest, token
from mode_probe import ZERO
from metrics0 import paired

BITS = ("four","elite","boss","boss_win","boss_read","enter","fight2","first2","both2","one2","two2","act3","win")
INTS = (*BITS,"battles","floor","steps","boss_hp","boss_turns","boss_left","uses","picks","index","priority")
TEXT = ("seed","trace","boss_prefix","boss_enemy","a2_prefix","a2_enemy","outcome","last_enemy")
RAMPS = ("enter","boss","four","elite","fight2","first2","both2","one2","two2","act3","win","floor","battles")
KINDS = ("victory","event","normal","elite","boss","other")


def score(r):
    frames = r["fights"]
    boss = [(i,f) for i,f in enumerate(frames) if f["act"]==1 and f["room"]=="Boss"]
    early = [(i,f) for i,f in enumerate(frames) if f["act"]==2]
    def anchor(group):
        if not group:
            return "",""
        i,f = group[0]
        return digest(r["starts"][i]),"+".join(f["enemies"]) or "UNKNOWN"
    bp,be = anchor(boss)
    ap,ae = anchor(early)
    final = r["final_action"]
    if r["result"]=="win":
        kind = "victory"
    elif not final["combat"]:
        kind = "event"
    else:
        kind = {"Monster":"normal","Elite":"elite","Boss":"boss"}.get(frames[-1]["room"],"other")
    last = "+".join(frames[-1]["enemies"]) if final["combat"] else ""
    wins = sum(f["status"]=="won" for _,f in early)
    opening = [f["status"]=="won" for _,f in early[:2]]
    cleared = any(f["status"]=="won" for _,f in boss)
    last_boss = bool(boss and boss[0][1]["end"]==r["steps"] and final["combat"] and
                     boss[0][1]["status"]=="loss" and all(x["hp"]>=0 for x in final["enemies"] if x["alive"]))
    left = sum(x["hp"] for x in final["enemies"] if x["alive"]) if last_boss else 0
    ans = {k:r[k] for k in ("index","seed","trace","priority","steps")}
    ans.update(four=int(r["fights_won"]>=4),elite=int(r["elites_won"]>0),
               boss=int(bool(boss)),boss_win=int(cleared),boss_read=int(cleared or last_boss),boss_left=left,
               boss_prefix=bp,boss_enemy=be,boss_hp=sum(boss[0][1]["hp"]) if boss else 0,
               boss_turns=boss[0][1]["rounds"] if boss else 0,enter=int(r["highest_act"]>=2),
               fight2=int(bool(early)),a2_prefix=ap,a2_enemy=ae,one2=int(wins>=1),two2=int(wins>=2),
               first2=int(bool(opening) and opening[0]),both2=int(len(opening)==2 and all(opening)),
               act3=int(r["highest_act"]>=3),win=int(r["result"]=="win"),battles=r["fights_won"],
               floor=r["highest_floor"],uses=len(r["confirmed_use"]),picks=sum(
                   m["kind"]=="CARD_REWARD" and m["move"].startswith("PICK_OFFER_CARD/") for m in r["menu"]),
               outcome=kind,last_enemy=last)
    return ans


def shape(x,split,i):
    require(split in ("dev","test","qa","train") and set(x)==set((*INTS,*TEXT))
            and all(type(x[k]) is int and x[k]>=0 for k in INTS)
            and all(type(x[k]) is str for k in TEXT) and all(x[k] in (0,1) for k in BITS)
            and x["seed"]==token(split,i) and (x["index"],x["priority"])==(i,i%2)
            and x["steps"]>=x["floor"]>=1 and x["battles"]<=x["steps"]
            and x["four"]==int(x["battles"]>=4) and x["uses"]+x["picks"]<=x["steps"]
            and x["outcome"] in KINDS and x["win"]==int(x["outcome"]=="victory")
            and x["win"]<=x["act3"]<=x["enter"]<=x["boss_win"]<=x["boss"]
            and x["boss_win"]<=x["boss_read"]<=x["boss"]
            and (not x["boss_left"] or (x["boss_read"] and not x["boss_win"]))
            and x["both2"]<=x["first2"]<=x["one2"] and x["both2"]<=x["two2"]
            and x["two2"]<=x["one2"]<=x["fight2"]<=x["enter"]
            and re.fullmatch("[a-f0-9]{64}",x["trace"]),"invalid episode score or seed order")
    for phase,prefix,key in (("boss","boss_prefix","boss_enemy"),("fight2","a2_prefix","a2_enemy")):
        require(bool(x[phase])==bool(x[prefix])==bool(x[key]) and
                (not x[phase] or re.fullmatch("[a-f0-9]{64}",x[prefix])),"bad phase anchor")
    require((x["boss"] or x["boss_hp"]==x["boss_turns"]==0)
            and all(re.fullmatch("[A-Z0-9_+]*",x[k]) for k in ("boss_enemy","a2_enemy","last_enemy")),
            "unexpected encounter or HP")


def clean(rows):
    win = sum(x["win"] for x in rows)
    return dict(mode=MODE,teams=len(rows),wins=win,deaths=len(rows)-win,decisions=sum(x["steps"] for x in rows),
                **dict.fromkeys(ZERO,0))


def aligned(left,right,phase):
    """When a component is changed, all states before its first opportunity must be identical."""
    require(phase in ("boss","early"),"comparison phase")
    keys = ("boss","boss_prefix","boss_hp","boss_enemy")
    if phase=="early":
        keys += ("enter","boss_win","boss_turns","fight2","a2_prefix","a2_enemy")
    for a,b in zip(left,right,strict=True):
        require(all(a[k]==b[k] for k in ("seed","index","priority",*keys)),"prefix mismatch before "+phase)
        if not a["boss" if phase=="boss" else "fight2"]:
            require(a==b,"off-scope trajectory difference")


def totals(rows):
    return dict(teams=len(rows),best=max(x["floor"] for x in rows),
                **{k:sum(x[k] for x in rows) for k in INTS if k not in ("index","priority")},
                outcomes=dict(Counter(x["outcome"] for x in rows)))


def contrast(left,right,metrics=RAMPS):
    return paired(left,right,metrics)


def conditioned(left,right,phase):
    """Denominator is the same set of exposures on each side, never post-treatment successes."""
    aligned(left,right,phase)
    subset = "boss" if phase=="boss" else "fight2"
    a,b = ([x for x in seq if x[subset]] for seq in (left,right))
    metrics = ("enter","boss_turns") if phase=="boss" else ("first2","both2","one2","two2","floor")
    effects = contrast([a],[b],metrics) if a else {}
    if phase=="boss":
        valid = [(x,y) for x,y in zip(a,b,strict=True) if x["boss_read"] and y["boss_read"]]
        if valid:
            left,right = zip(*valid,strict=True)
            effects.update(contrast([list(left)],[list(right)],("boss_left",)))
    return dict(n=len(a),effects=effects)
