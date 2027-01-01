"""Second family of paired estimates, computed only on the new validation of the scoring change."""
import act_relative as rel
import act_duel_stats as s
import act_duel_protocol as p

from act_base import require
from act_robust import holm


def compare(groups,winner):
    tests = []
    for x,y,k in rel.primary(winner):
        left,right = groups[x],groups[y]
        require([(v["team"]["index"],v["team"]["seed"]) for v in left]==
                [(v["team"]["index"],v["team"]["seed"]) for v in right],"unpaired test")
        if k=="entry":
            a,b = [[v["team"]["enter"] for v in g] for g in (left,right)]
        else:
            room,goal = ("Elite",p.won) if k=="survival" else ("Boss",p.fast)
            pairs = s.aligned(left,right,room)
            a,b = [[int(goal(pair[j])) for pair in pairs] for j in (0,1)]
        tests.append(dict(x=x,y=y,metric=k,**s.binary(a,b)))
    for item,adjusted in zip(tests,holm([t["p"] for t in tests]),strict=True):
        item.update(holm=adjusted,evidence="uncertain" if adjusted>=.05 else ("gain" if item["diff"]>0 else "harm"))
    return tests


def results(doc,groups):
    # Reuse group totals and native diagnostics only. The contrasts and family are specific to this panel.
    summary = s.overview(doc,groups)
    if doc["split"]=="test":
        winner = doc["selected"]["winner"]
        edges = {"first":(rel.ABS,rel.ELITE,"Elite"),"boss":(rel.ABS,rel.BOSS,"Boss"),
                 "boss_with_elite":(rel.ELITE,rel.BOTH,"Boss")}
        rooms = {k:s.local(groups[x],groups[y],r) for k,(x,y,r) in edges.items()}
        da,db = [[v["team"]["enter"]-u["team"]["enter"] for u,v in zip(groups[x],groups[y],strict=True)]
                 for x,y in ((rel.ABS,rel.BOSS),(rel.ELITE,rel.BOTH))]
        summary.update(primary=compare(groups,winner),winner=winner,rooms=rooms,interaction=s.effect(da,db))
    return summary
