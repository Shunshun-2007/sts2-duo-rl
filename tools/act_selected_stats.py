"""One descriptive family for the selected combination. All seeds count once in the pooled estimates."""
from act_base import require
import act_selected as m
import act_duel_protocol as p
import act_duel_stats as s
from act_robust import holm


def pool(panels):
    require(set(panels)==set(m.REUSE),"missing holdout")
    seen = set()
    all_rows = {k:[] for k in m.ARMS}
    for panel in m.REUSE:
        seeds = m.tokens(panel)
        require(not seen.intersection(seeds) and len(set(seeds))==len(seeds),"overlapping or repeated seeds")
        seen.update(seeds)
        for k in m.ARMS:
            group = panels[panel][k]
            require([(v["team"]["index"],v["team"]["seed"]) for v in group]==list(enumerate(seeds)),
                    "mismatched teams")
            all_rows[k].extend(group)
    return all_rows


def compare(groups):
    results = []
    for x,y,key in m.CONTRASTS:
        a,b = groups[x],groups[y]
        if key=="entry":
            sides = [[r["team"]["enter"] for r in g] for g in (a,b)]
        else:
            room,goal = ("Elite",p.won) if key=="survival" else ("Boss",p.fast)
            pairs = s.aligned(a,b,room)
            sides = [[int(goal(pair[i])) for pair in pairs] for i in range(2)]
        results.append(dict(x=x,y=y,metric=key,**s.binary(*sides)))
    for item,q in zip(results,holm([t["p"] for t in results]),strict=True):
        item["holm"] = q
    return results


def blocks(panels):
    values = []
    for panel in m.REUSE:
        groups = panels[panel]
        n = len(groups[m.C])
        require(n%m.CHUNKS==0,"short stability block")
        for i in range(0,n,m.CHUNKS):
            items = {k:sum(row["team"]["enter"] for row in groups[k][i:i+m.CHUNKS]) for k in m.ARMS}
            values.append(dict(panel=panel,start=i,end=i+m.CHUNKS-1,**items,
                               gain=items[m.W]-items[m.C]))
    return values


def results(panels,docs):
    all_rows = pool(panels)
    groups = {k:s.group(all_rows[k]) for k in m.ARMS}
    by_panel = {name:{k:s.group(g[k]) for k in m.ARMS} for name,g in panels.items()}
    rooms = {x+"|"+y:s.local(all_rows[x],all_rows[y],room)
             for x,y,room in ((m.C,m.E,"Elite"),(m.C,m.B,"Boss"),(m.E,m.W,"Boss"),(m.A,m.W,"Boss"))}
    runs = [v for doc in docs.values() for g in doc["groups"].values() for v in g["batches"]]
    actions = sum(proof["decisions"] for proof,t in runs)
    seconds = sum(t for proof,t in runs)
    chunks = blocks(panels)
    require(len(chunks)*m.CHUNKS==len(all_rows[m.C]) and
            all(sum(x[k] for x in chunks)==groups[k]["entry"]["success"] for k in m.ARMS),
            "block coverage mismatch")
    shifts = [[v["team"]["enter"]-u["team"]["enter"] for u,v in zip(all_rows[x],all_rows[y],strict=True)]
              for x,y in ((m.C,m.B),(m.E,m.W))]
    contrast = s.effect(*shifts)
    overall = compare(all_rows)
    require(sum(x["gain"] for x in chunks)==overall[0]["plus"]-overall[0]["minus"],"lost block gains")
    return dict(groups=groups,panels=by_panel,comparisons=overall,rooms=rooms,blocks=chunks,interaction=contrast,
                added=dict(games=len(runs)*m.BATCH,actions=actions,seconds=seconds,sps=actions/seconds),
                source={k:v["digest"] for k,v in docs.items()})
