"""Pre-specified paired comparisons plus descriptive diagnostics for survival and tempo. Pure Python."""
from collections import Counter
from math import sqrt
from statistics import mean

from act_base import require
from act_duel_protocol import PRIMARY,CONTROL,won,fast,budget,matched
from act_robust import holm
from act_stability import exact
from metrics0 import bootstrap


def rate(w,n):
    if not n:
        return None
    require(0<=w<=n,"out of range count")
    p,z = w/n,1.959963984540054
    a = z*z/n
    m = (p+a/2)/(1+a)
    h = z*sqrt(p*(1-p)/n+a/(4*n))/(1+a)
    return dict(success=w,n=n,rate=p,ci=[max(0.,m-h),min(1.,m+h)])


def effect(a,b):
    if not a and not b:
        return None
    delta = [y-x for x,y in zip(a,b,strict=True)]
    return dict(n=len(delta),before=mean(a),after=mean(b),diff=mean(delta),ci=bootstrap(delta))


def binary(a,b):
    require(a and set((*a,*b))<={0,1},"bad paired indicator")
    cells = Counter(zip(a,b,strict=True))
    add,drop = cells[0,1],cells[1,0]
    result = effect(a,b)
    result.update(plus=add,minus=drop,neither=cells[0,0],kept=cells[1,1],p=exact(add,drop),
                  left=rate(sum(a),len(a)),right=rate(sum(b),len(b)))
    return result


def aligned(left,right,room):
    pairs = [matched(x,y,room) for x,y in zip(left,right,strict=True)]
    return [p for p in pairs if p is not None]


def compare(groups):
    report = []
    for x,y,k in PRIMARY:
        left,right = groups[x],groups[y]
        require([(v["team"]["index"],v["team"]["seed"]) for v in left]==
                [(v["team"]["index"],v["team"]["seed"]) for v in right],"unpaired full-game test")
        if k=="entry":
            a,b = [[v["team"]["enter"] for v in source] for source in (left,right)]
        else:
            room,goal = ("Elite",won) if k=="survival" else ("Boss",fast)
            pairs = aligned(left,right,room)
            a,b = [[int(goal(p[j])) for p in pairs] for j in (0,1)]
        report.append(dict(x=x,y=y,metric=k,**binary(a,b)))
    for r,adj in zip(report,holm([x["p"] for x in report]),strict=True):
        r.update(holm=adj,evidence="uncertain" if adj>=.05 else ("gain" if r["diff"]>0 else "harm"))
    return report


def retained(f):
    return f["left"] if won(f) else 0


def depletion(f):
    return None if f["opening"] is None or f["after4"] is None else (f["opening"]-f["after4"])/4


def local(left,right,room):
    pairs = aligned(left,right,room)
    require(pairs,"no paired encounter starts")
    def paired(metric,keep=lambda a,b:True):
        active = [p for p in pairs if keep(*p)]
        return effect(*[[metric(p[j]) for p in active] for j in (0,1)])
    def victory(a,b):
        return won(a) and won(b)
    def readable(a,b):
        return depletion(a) is not None and depletion(b) is not None
    effects = dict(wins=paired(lambda f:int(won(f))),down=paired(lambda f:int(f["down"]>0)),
                   down_count=paired(lambda f:f["down"]),hp=paired(retained),
                   safe=paired(lambda f:int(won(f) and not f["down"])),
                   hp_double=paired(retained,victory),turns_double=paired(lambda f:f["turns"],victory),
                   plays_double=paired(lambda f:f["plays"],victory))
    if room=="Boss":
        effects.update(fast=paired(lambda f:int(fast(f))),restricted=paired(budget),net4=paired(depletion,readable))
    enemies = {}
    for name in sorted({a["enemy"] for a,b in pairs}):
        group = [(a,b) for a,b in pairs if a["enemy"]==name]
        sides = [[a[j] for a in group] for j in (0,1)]
        wins = [sum(map(won,g)) for g in sides]
        enemies[name] = dict(n=len(group),wins=wins,delta=(wins[1]-wins[0])/len(group),
            plus=sum(not won(a) and won(b) for a,b in group),
            minus=sum(won(a) and not won(b) for a,b in group),
            safe=[sum(won(f) and not f["down"] for f in g) for g in sides],
            hp=[mean(map(retained,g)) for g in sides],
            fast=[sum(map(fast,g)) for g in sides],
            turns=[mean(map(budget,g)) for g in sides])
    missing = Counter()
    for a,b in pairs:
        if readable(a,b):
            missing["paired"] += 1
        elif a["opening"] is None or b["opening"] is None:
            missing["opening"] += 1
        elif any(not won(x) and x["turns"]<=4 for x in (a,b)):
            missing["early_death"] += 1
        else:
            missing["masked"] += 1
    require(sum(missing.values())==len(pairs),"missing visibility accounting")
    return dict(n=len(pairs),effects=effects,enemies=enemies,net4_coverage=dict(missing))


def group(rows):
    n = len(rows)
    s = [r["team"] for r in rows]
    bosses = [f for r in rows for f in r["Boss"]]
    elites = [r["Elite"][0] for r in rows if r["Elite"]]
    all_elites = [f for r in rows for f in r["Elite"]]
    def count(k):
        return sum(v[k] for v in s)
    def desc(fs):
        w = sum(map(won,fs))
        return dict(n=len(fs),wins=w,rate=rate(w,len(fs)),deaths=sum(f["status"]=="loss" for f in fs),
                    left=sum(f["status"]=="departed" for f in fs),down=sum(f["down"]>0 for f in fs),
                    safe=sum(won(f) and not f["down"] for f in fs),
                    mean_hp=mean(map(retained,fs)) if fs else None)
    def failures(act):
        return dict(Counter(v["outcome"] for v in s if not v["win"] and
                            (1+v["act3"]+v["enter"])==act))
    causes = {str(i):failures(i) for i in (1,2,3)}
    require(sum(sum(x.values()) for x in causes.values())+count("win")==n and
            sum(causes["1"].values())+count("enter")==n,"bad loss accounting")
    return dict(n=n,entry=rate(count("enter"),n),first=desc(elites),all=desc(all_elites),
                boss=desc(bosses),fast=sum(map(fast,bosses)),first2=count("first2"),both2=count("both2"),
                act3=count("act3"),win=count("win"),mean_floor=mean(v["floor"] for v in s),
                farthest=max(v["floor"] for v in s),cause=causes,uses=count("uses"),picks=count("picks"),
                priority=[rate(sum(v["enter"] for v in s if v["priority"]==i),
                               sum(v["priority"]==i for v in s)) for i in (0,1)],
                losses=dict(Counter(v["last_enemy"] or v["outcome"] for v in s if not v["enter"])))


def overview(doc,groups):
    stats = {k:group(rows) for k,rows in groups.items()}
    totals = [(v,s) for arm in doc["groups"].values() for v,s in arm["batches"]]
    seconds = sum(s for v,s in totals)
    native = {k:sum(v[k] for v,s in totals) for k in totals[0][0] if k!="mode"}
    changed = {k:dict(teams=sum(bool(v) for v in vv),seat=[sum(bool(v) and v[1]==j for v in vv)
                  for j in (0,1)]) for k,vv in doc["edges"].items()}
    return dict(source=doc["digest"],groups=stats,native=native,seconds=seconds,
                steps_per_second=native["decisions"]/seconds,edges=changed)


def results(doc,groups):
    out = overview(doc,groups)
    if doc["split"]=="test":
        pairs = compare(groups)
        edges = {"first":(CONTROL,"elite","Elite"),"boss":(CONTROL,"boss","Boss"),
                 "boss_with_elite":("elite","duo","Boss")}
        rooms = {k:local(groups[x],groups[y],r) for k,(x,y,r) in edges.items()}
        da,db = [[v["team"]["enter"]-u["team"]["enter"] for u,v in zip(groups[x],groups[y],strict=True)]
                 for x,y in ((CONTROL,"boss"),("elite","duo"))]
        out.update(primary=pairs,rooms=rooms,interaction=effect(da,db))
    return out
