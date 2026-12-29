"""Auxiliary pre-boss study. Learn the value of a room from observed training visits.

Only the menu projection (HP, displayed floor, node types and two visible neighborhoods)
is needed to rank actions. No simulator or catalogue access here.
"""
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from act_base import require, load, digest, normalized, BATCH, token, agreement, read_rows
from act_plan import BANK
from act_proof import RELEASE, check_bank

KINDS = ("Unassigned","Unknown","Shop","Treasure","RestSite","Monster","Elite","Boss","Ancient")
ROOMS = KINDS[1:7]
DEPTH = (1.,.85,.72)
PENALTY = 12.
FOLDS = 4
P = 6
FILE = RELEASE/"path.json"


def examples(r):
    """One example per actual team transition. Never give credit to a losing vote."""
    require(r["split"]=="train" and 0<=r["index"]<BANK and r["seed"]==token("train",r["index"]) and
            r["mode"]=="Standard" and r["ascension"]==10 and r["method"]=="greedy" and
            r["steps"]==r["accepted"] and r["result"] in ("win","loss"),"training bank only")
    floors = [f for f in r["floors"] if f["act"]==1]
    votes = defaultdict(list)
    for m in r["menu"]:
        if m["kind"]=="MAP" and m["act"]==1 and m["move"].startswith("TRAVEL/"):
            votes[m["floor"]].append(m)
    require([f["floor"] for f in floors]==list(range(1,len(floors)+1)) and
            sorted(votes)==list(range(1,len(floors))) and
            all(len(v)==2 and {a["seat"] for a in v}=={0,1} for v in votes.values()),
            "missing or ambiguous team travel")
    seen = any(f["room"]=="Boss" for f in floors)
    entered = r["highest_act"]>=2
    require(not entered or seen,"unobserved boss")
    hp = {j:sum(m["hp"] for m in v) for j,v in votes.items()}
    for j,f in enumerate(floors[1:],1):
        pos = ",".join(map(str,f["coord"]))
        chosen = {m["move"].split("/")[1] for m in votes[j] if m["move"].split("/")[-1]==pos}
        require(len(chosen)==1,"cannot identify the executed vote")
        room = chosen.pop()
        if room=="Boss":
            require(j==len(floors)-1 and seen,"early boss entry")
            continue
        require(room in ROOMS,"unexpected displayed node type")
        alive = j+1 in votes
        delta = hp.get(j+1,0)-hp[j]
        # The environment's resolved event/monster never substitutes for a question mark.
        y = int(alive)+delta/140.+int(seen)+2*int(entered)
        yield room,j+1,hp[j],y,dict(n=1,survived=int(alive),delta=delta,seen=int(seen),entered=int(entered))


def basis(floor,hp):
    t,h = (floor-8)/8.,(hp-75)/75.
    return (1.,t,h,t*t,t*h,h*h)


def empty():
    return [[0.]*(P+1) for _ in range(P+1)]


def add(mat,row):
    for i,a in enumerate(row):
        for j,b in enumerate(row):
            mat[i][j] += a*b


def combine(seq):
    total = empty()
    for m in seq:
        for i,r in enumerate(m):
            for j,v in enumerate(r):
                total[i][j] += v
    return total


def ridge(mat,prior):
    """Small regularized linear system, with shrinkage toward a shared blind fit."""
    a = [list(r) for r in mat[:P]]
    for i in range(P):
        a[i][i] += PENALTY
        a[i][P] += PENALTY*prior[i]
    for i in range(P):
        u = a[i][i]
        require(u>1.e-8,"singular path statistics")
        a[i] = [v/u for v in a[i]]
        for j in range(P):
            if i!=j:
                w = a[j][i]
                a[j] = [x-w*y for x,y in zip(a[j],a[i],strict=True)]
    return [a[i][-1] for i in range(P)]


def fit(stats,omit=None):
    groups = {k:combine(s[k] for j,s in enumerate(stats) if j!=omit) for k in ROOMS}
    blind = ridge(combine(groups.values()),[0.]*P)
    return blind,{k:ridge(groups[k],blind) for k in ROOMS}


def squared(mat,w):
    v = [*w,-1.]
    return sum(x*y*mat[i][j] for i,x in enumerate(v) for j,y in enumerate(v))


def derive(stats):
    require(len(stats)==FOLDS and all(set(s)==set(ROOMS) for s in stats),"fold layout")
    mse = Counter()
    for j,part in enumerate(stats):
        blind,heads = fit(stats,j)
        for k,mat in part.items():
            require(len(mat)==P+1 and all(len(x)==P+1 for x in mat) and mat[0][0]>0 and
                    all(isfinite(z) and abs(z)<1.e7 and z==mat[t][i]
                        for i,row in enumerate(mat) for t,z in enumerate(row)),"path moments")
            mse["blind"] += squared(mat,blind)
            mse["with_type"] += squared(mat,heads[k])
            mse["n"] += int(mat[0][0])
    blind,heads = fit(stats)
    return dict(shared=blind,heads=heads),dict(n=mse["n"],**{k:mse[k]/mse["n"] for k in ("blind","with_type")})


def design():
    return dict(schema="acts-travel/1",code=normalized(Path(__file__)),penalty=PENALTY,
                labels="alive to next vote + change in team HP/140 + reached boss + 2*entered Act 2",
                depth=list(DEPTH),folds=FOLDS,teams=BANK)


def train(out,bank):
    summary = load(out/"bank/summary.json")
    check_bank(summary,bank)
    stats = [{k:empty() for k in ROOMS} for _ in range(FOLDS)]
    counters = {k:Counter() for k in ROOMS}
    batches = []
    for j in range(BANK//BATCH):
        folder = out/"bank"
        mark = load(folder/f"done-{j:03}.json")
        require(mark["identity"]==bank["identity"] and mark["arm"]=="merged","wrong training policy")
        rows = read_rows(agreement(folder,mark)/"games.jsonl.gz")
        trace = digest([r["trace"] for r in rows])
        require(trace==summary["batches"][j][0],"bank traces changed")
        batches.append(trace)
        for i,r in zip(range(j*BATCH,(j+1)*BATCH),rows,strict=True):
            require(i==r["index"],"missing training seed")
            for room,f,hp,y,meta in examples(r):
                add(stats[(i//2)%FOLDS][room],(*basis(f,hp),y))
                counters[room].update(meta)
    weights,cv = derive(stats)
    result = dict(study=design(),bank=bank["identity"],batches=batches,weights=weights,
                  aggregate={k:dict(v) for k,v in counters.items()},stats=stats,cv=cv)
    return dict(**result,identity=digest(result))


def verify(d,bank,summary):
    check_bank(summary,bank)
    require(d["identity"]==digest({k:v for k,v in d.items() if k!="identity"}) and d["study"]==design()
            and d["bank"]==bank["identity"] and d["batches"]==[x[0] for x in summary["batches"]],
            "path source changed")
    weights,cv = derive(d["stats"])
    require(d["weights"]==weights and d["cv"]==cv and set(d["aggregate"])==set(ROOMS),"path fit mismatch")
    for k,s in d["aggregate"].items():
        m = combine(v[k] for v in d["stats"])
        require(m[0][0]==s["n"] and 0<=s["entered"]<=s["seen"]<=s["survived"]<=s["n"] and
                abs(m[0][P]-(s["survived"]+s["delta"]/140.+s["seen"]+2*s["entered"]))<1.e-6,
                "wrong aggregate credit")
    return weights


def values(w,floor,hp):
    x = basis(floor,hp)
    return [sum(a*(b-c) for a,b,c in zip(x,w["heads"].get(k,w["shared"]),w["shared"],strict=True))
            for k in KINDS]


def rank(z,indices,rows,floor,hp,weights,depth):
    """Rerank travel only. The top travel logit and all non-travel scores remain exact."""
    require(depth in (1,3) and len(indices)==len(rows),"map arm")
    if len(indices)<2:
        return z
    rating = [0.]*len(indices)
    for k in range(depth):
        vals = values(weights,floor+1+k,hp)
        for j,r in enumerate(rows):
            raw = r[5+9*k:14+9*k]
            total = float(sum(raw))
            require(len(raw)==9 and min(raw)>=0. and (k!=0 or total==1.),"unexpected view of map")
            if total:
                rating[j] += DEPTH[k]*sum(float(x)*v for x,v in zip(raw,vals,strict=True))/total
    if max(rating)==min(rating):
        return z
    chosen = max(range(len(indices)),key=lambda j:(rating[j],float(z[indices[j]])))
    # Keep non-travel tie resolution and the original boundary between travel and item use.
    high = max(float(z[i]) for i in indices)
    if any(float(x)==high for j,x in enumerate(z) if j not in indices):
        return z
    top = max(rating)
    new = z.copy()
    for j,i in enumerate(indices):
        new[i] = high if j==chosen else high-max(1.e-4,top-rating[j])
    require(all(isfinite(float(x)) for x in new) and max(new)==max(z),"out of travel scope")
    return new


def rerank(q,z,weights,depth):
    from menu import MAP_TYPES,Kind,Verb
    if not q.stage or q.kind!=Kind.MAP:
        return z
    require(MAP_TYPES[2:]==KINDS,"map projection changed")
    v = q.view
    indices = [j for j,t in enumerate(v.cats[-v.n:,1]) if t==Verb.TRAVEL]
    if len(indices)<2:
        return z
    hp = round(float(v.public[1]+v.public[8])*75)
    floor = round(float(v.public[15])*10)
    rows = [v.nums[-v.n+j] for j in indices]
    return rank(z,indices,rows,floor,hp,weights,depth)
