"""Estimates for the prospective equal-update comparison of two practice distributions."""
import act_duel_protocol as p
import act_duel_stats as s
from act_robust import holm
import act_practice as m
from act_base import require


def cohort(groups,x,y,metric,plan,*,target=True):
    a,b = groups[x],groups[y]
    require(len(a)==len(b)>0 and all((u["team"]["index"],u["team"]["seed"])==
            (v["team"]["index"],v["team"]["seed"]) for u,v in zip(a,b,strict=True)),"unpaired practice teams")
    if metric=="entry":
        return [[row["team"]["enter"] for row in g] for g in (a,b)]
    require(metric in ("survival","fast"),"bad practice metric")
    room,hit = ("Elite",p.won) if metric=="survival" else ("Boss",p.fast)
    focus = plan["selection"][room]["targets"]
    pairs = [(u,v) for u,v in s.aligned(a,b,room)
             if (m.enemy(u["enemy"].split("+")) in focus)==target]
    return [[int(hit(item[j])) for item in pairs] for j in range(2)]


def compare(groups,plan):
    tests = []
    for x,y,k in m.TRIALS:
        left,right = cohort(groups,x,y,k,plan)
        require(left and right,"no targeted start")
        tests.append(dict(x=x,y=y,metric=k,**s.binary(left,right)))
    for test,q in zip(tests,holm([v["p"] for v in tests]),strict=True):
        test["holm"] = q
    return tests


def results(groups,plan,doc):
    other,local = {},{}
    for x,y,r in m.SQUARE:
        key = x+"|"+y
        local[key] = s.local(groups[x],groups[y],r)
        metric = "survival" if r=="Elite" else "fast"
        part = {}
        for k in (True,False):
            left,right = cohort(groups,x,y,metric,plan,target=k)
            part["target" if k else "other"] = s.effect(left,right)
        require(sum(v["n"] for v in part.values())==local[key]["n"],"incomplete opponent split")
        other[key] = part
    proofs = [v for arm in doc["groups"].values() for v in arm["batches"]]
    actions = sum(pr["decisions"] for pr,t in proofs)
    elapsed = sum(t for pr,t in proofs)
    return dict(groups={k:s.group(groups[k]) for k in m.ARMS},tests=compare(groups,plan),
                source=doc["digest"],rooms=local,strata=other,games=m.N*len(m.ARMS),
                decisions=actions,seconds=elapsed,sps=actions/elapsed)
