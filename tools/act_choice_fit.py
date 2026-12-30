"""Shared first-act menu improvements from paired, single-intervention team outcomes.
The deployed functions only take one projected menu and the frozen actor's scores.
"""
from math import isfinite
from act_base import require,digest

SCOPES = ("route","rest")
WIDTH = {"route":50,"rest":11}
SHRINK = {"route":18.,"rest":9.}
SALT = 346757
CONTROL = "joined"
TRAIN = (CONTROL,"probe-route","probe-rest")
ARMS = {"deck-E":(),CONTROL:(),"new-route":("route",),"new-rest":("rest",),"joint":SCOPES}
PAIRS = (("deck-E",CONTROL,"resources"),(CONTROL,"new-route","route"),
         (CONTROL,"new-rest","rest"),(CONTROL,"joint","either"))
EXTRA = (("new-rest","joint","route"),("new-route","joint","rest"))


def context(public):
    # HP/max HP and the public floor live at the same offsets for both seats.
    h,m,a,b = [round(float(public[i])*75.) for i in (1,2,8,9)]
    j = round(float(public[15])*10.)
    require(0<=h<=m and 0<=a<=b and min(m,b)>0 and 0<j<=32,"unexpected public state")
    return h,m,a,b,j


def branch(row):
    result,width = [],[]
    for d in range(3):
        r = [float(x) for x in row[5+d*9:14+d*9]]
        n = sum(r)
        require(len(r)==9 and min(r)>=0 and (d or n==1.),"invalid projected neighborhood")
        result += [x/n if n else 0. for x in r]
        if d:
            width.append(n)
    return result,width


def travel(c,left,right):
    h,m,a,b,j = c
    t,p = (j-8)/8.,h/m+a/b-1.
    x,w = left
    y,z = right
    delta = [v-u for u,v in zip(x,y,strict=True)]
    spread = [v-u for u,v in zip(w,z,strict=True)]
    if not any(delta+spread):
        return None
    summary = [(delta[i]+delta[9+i]+delta[18+i])/3. for i in range(9)]
    return [1.,p,t,*delta,*spread,*[p*u for u in summary],*[t*u for u in summary]]


def rest(c,deck):
    h,m,a,b,j = c
    p,q,t = 2.*h/m-1.,2.*a/b-1.,(j-8)/8.
    return [1.,p,q,t,p*p,p*q,p*t,float(h==m),float(a==b),m/75.-1.,float(deck)-1.]


def project(q,z,place):
    """Return changes against the currently winning legal action. No team context object."""
    from visible import ACTIONS,Verb
    n,top = q.view.n,int(z.argmax())
    if place is None or n<2:
        return []
    v = q.view
    c = context(v.public)
    if place=="route":
        tags = v.cats[-n:,1]
        if tags[top]!=Verb.TRAVEL:
            return []
        old = branch(v.nums[-n+top])
        out = []
        for i,u in enumerate(tags):
            if u==Verb.TRAVEL and i!=top:
                x = travel(c,old,branch(v.nums[-n+i]))
                if x is not None:
                    out.append((i,x))
        return out
    require(place=="rest","invalid menu")
    pairs = [[i for i,t in enumerate(q.extra[:,ACTIONS.index(k)]) if t>0] for k in ("HEAL","SMITH")]
    if [len(p) for p in pairs]!=[1,1]:
        return []
    heal,smith = pairs[0][0],pairs[1][0]
    if top not in (heal,smith) or heal==smith:
        return []
    x = rest(c,v.nums[0,16])
    return [(smith,x)] if top==heal else [(heal,[-v for v in x])]


def dot(x,w):
    return sum(u*v for u,v in zip(x,w,strict=True))


def pick(old,candidates,w):
    # The original legal action has estimated change zero. Keep it on a tie.
    best,chosen = 0.,old
    for j,x in candidates:
        y = dot(x,w)
        require(isfinite(y),"invalid fitted change")
        if y>best:
            best,chosen = y,j
    return chosen


def value(row):
    return row["enter"]+.16*row["boss"]+.08*min(row["floor"],16)/16.+.1*row["both2"]


def fit(examples,scope):
    """Ridge on within-seed differences. No targets from the dev or evaluation panels."""
    n = WIDTH[scope]
    a = [[0.]*(n+1) for _ in range(n)]
    require(examples,"no valid interventions")
    for x,y in examples:
        require(len(x)==n and abs(x[0])==1. and
                all(type(v) in (int,float) and isfinite(v) and abs(v)<32 for v in [*x,y]),
                "bad training data")
        row = [*x,y]
        for i,u in enumerate(x):
            if u:
                for j,v in enumerate(row):
                    a[i][j] += u*v
    for i in range(n):
        a[i][i] += SHRINK[scope] if i else 1.
    for i in range(n):
        p = a[i][i]
        require(p>0,"singular ridge system")
        a[i] = [v/p for v in a[i]]
        for j in range(n):
            if j!=i:
                u = a[j][i]
                if u:
                    a[j] = [b-u*v for b,v in zip(a[j],a[i],strict=True)]
    return [r[-1] for r in a]


def select(index,scope,choices):
    """Choose a training intervention independently of all results and terminal rewards.
    Group map votes. An alternate destination has to be legal and distinct on both seats.
    """
    groups = {}
    for e in choices:
        if e["scope"]!=scope:
            continue
        bucket = (e["floor"],e["step"] if scope=="rest" else -1)
        groups.setdefault(bucket,[]).append(e)
    eligible = []
    for group in groups.values():
        if scope=="route":
            if len(group)!=2 or {e["seat"] for e in group}!={0,1} or group[0]["old"]!=group[1]["old"]:
                continue
        else:
            require(len(group)==1,"duplicate rest step")
        maps = [{p["label"]:p for p in e["options"]} for e in group]
        same = sorted(set.intersection(*(set(m) for m in maps)))
        keys = [k for k in same if all(m[k]["x"]==maps[0][k]["x"] for m in maps)]
        if keys:
            eligible.append((group,maps,keys))
    if not eligible:
        return []
    def draw(s,n):
        return int(digest([SALT,scope,index,s])[:16],16)%n
    group,maps,keys = eligible[draw(0,len(eligible))]
    key = keys[draw(1,len(keys))]
    return [dict(scope=scope,step=e["step"],floor=e["floor"],seat=e["seat"],old=e["old"],**m[key])
            for e,m in zip(group,maps,strict=True)]
