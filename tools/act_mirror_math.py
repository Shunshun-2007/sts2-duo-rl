"""Paired finite differences for the greedy first-boss head. No simulator dependencies."""
from copy import deepcopy
import hashlib
import math
import struct
from act_base import require,digest
from act_proof import verify_delta,valid_hash,native_check

WIDTH = 102
SEEDS = 16
EPOCHS = 96
RNG = 8915759
REP = 9941
RANGE = (6144,7680)


def shuffled(ids):
    require(len(ids)==len(set(ids))>=SEEDS and all(RANGE[0]<=i<RANGE[1] for i in ids),"bad source list")
    return sorted(ids,key=lambda i:digest([RNG,"opening",i]))


def group(ids,t):
    require(0<=t<EPOCHS and len(ids)>=SEEDS,"bad mirrored batch")
    return [ids[(t*SEEDS+j)%len(ids)] for j in range(SEEDS)]


def direction(t,i):
    # A Rademacher vector per matched pair. The policy itself receives only the numeric weights.
    bits = int(digest([RNG,"sign",t,i]),16)
    return [(1 if (bits>>k)&1 else -1) for k in range(WIDTH)]


def cast(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def pack(initial,delta):
    require(len(delta)==WIDTH,"bad feature count")
    w = [cast(v+d) for v,d in zip(initial["weights"],delta,strict=True)]
    h = hashlib.sha256()
    for name,a in (("card",initial["card"]),("weights",w)):
        h.update(name.encode())
        h.update(struct.pack(f"<{len(a)}f",*a))
    data = dict(card=initial["card"],weights=w,model=h.hexdigest())
    verify_delta(data)
    return data


def initial_state():
    return dict(t=0,**{k:[0.]*WIDTH for k in ("delta","m","v","ema")})


def perturbed(initial,state,i,lane):
    t = state["t"]
    require(0<=t<EPOCHS and lane in (0,1),"wrong parameter sample")
    sigma = (.16-.06*t/(EPOCHS-1))*(1-2*lane)
    return pack(initial,[d+sigma*u for d,u in zip(state["delta"],direction(t,i),strict=True)])


def objective(s):
    """One measured outcome. The last visible enemy HP precedes the fatal operation."""
    won,left,hp,hmax = s["won"],s["left"],s["hp"],s["hmax"]
    require(all(type(x) is int and 0<=x<100000 for x in (won,hp,hmax)) and
            all(type(x) is int and -1<=x<100000 for x in (left,s["open"])) and
            won in (0,1) and 0<=hp<=hmax and hmax>0 and s["open"]!=0 and
            (not won or left==0) and (won or hp==0),"invalid boss result")
    if s["open"]<0 or left<0:
        return 2.*won
    return (2.+.20*hp/hmax) if won else max(0.,1.-left/s["open"])


def binary(a,b):
    return min(a["open"],b["open"],a["left"],b["left"])<0


def difference(a,b):
    x,y = objective(a),objective(b)
    return 2.*(a["won"]-b["won"]) if binary(a,b) else x-y


def advance(state,pairs):
    # Adam ascent on the mean of signed differences with the same two deployments per opening.
    t = state["t"]
    require(0<=t<EPOCHS and pairs and len({p[0] for p in pairs})==len(pairs),"empty or repeated batch")
    grad = [0.]*WIDTH
    for i,a,b in pairs:
        require(a["open"]==b["open"] and a["hmax"]==b["hmax"],"different openings")
        diff = difference(a,b)
        for k,u in enumerate(direction(t,i)):
            grad[k] += diff*u
    target = deepcopy(state)
    rate = .046-.024*t/(EPOCHS-1)
    target["t"] = step = t+1
    for k,x in enumerate(grad):
        x /= 2*len(pairs)*(.16-.06*t/(EPOCHS-1))
        m = target["m"][k] = .9*state["m"][k]+.1*x
        v = target["v"][k] = .999*state["v"][k]+.001*x*x
        dx = rate*(m/(1-.9**step))/(math.sqrt(v/(1-.999**step))+1.e-6)
        new = target["delta"][k] = cast(max(-.95,min(.95,.997*state["delta"][k]+dx)))
        target["ema"][k] = cast(.88*state["ema"][k]+.12*new)
    return target


def summary(pairs):
    result = [s for _,a,b in pairs for s in (a,b)]
    for x in result:
        objective(x)
        require(set(x)=={"won","open","left","hp","hmax","prefix","steps","seats","trace","head","start"}
              and all(valid_hash(x[k]) for k in ("trace","head","start")) and
              0<x["prefix"]<x["steps"] and len(x["seats"])==2 and
              all(type(v) is int and v>=0 for v in x["seats"]) and
              sum(x["seats"])<=x["steps"]-x["prefix"],"bad mirrored rollout totals")
    require(all(a["start"]==b["start"] and a["prefix"]==b["prefix"] and a["head"]!=b["head"] and
          (a["trace"]!=b["trace"] or dict(a,head=b["head"])==b) for i,a,b in pairs),"not matched")
    return dict(teams=len(result),steps=sum(x["steps"] for x in result),prefix=sum(x["prefix"] for x in result),
          wins=sum(x["won"] for x in result),both=sum(a["won"]*b["won"] for _,a,b in pairs),
          discordant=sum(a["won"]!=b["won"] for _,a,b in pairs),
          changed=sum(a["trace"]!=b["trace"] for _,a,b in pairs),
          unequal=sum(difference(a,b)!=0 for _,a,b in pairs),
          binary=sum(binary(a,b) for _,a,b in pairs),
          seat0=sum(x["seats"][0] for x in result),seat1=sum(x["seats"][1] for x in result))


def verify(d,reg,w):
    from collections import Counter
    from act_proof import signature
    initial = w["heads"]["boss"]
    ids = d["ids"]
    require(d["study"]==reg["identity"] and d["reference"]==signature(w) and ids==shuffled(ids)
            and valid_hash(d["pool"]) and len(d["curve"])==EPOCHS and d["seconds"]>0,"wrong mirrored design")
    state = initial_state()
    count = Counter()
    sources = {}
    active = 0
    for t,(line,proof) in enumerate(zip(d["curve"],d["proof"],strict=True)):
        pairs = line["pairs"]
        require([i for i,a,b in pairs]==group(ids,t) and line["before"]==digest(state),"opening schedule")
        for i,a,b in pairs:
            require(sources.setdefault(i,a["start"])==a["start"] and all(
                    x["head"]==perturbed(initial,state,i,j)["model"] for j,x in enumerate((a,b))),
                    "wrong opening or sign")
        totals = summary(pairs)
        state = advance(state,pairs)
        require(proof==[digest([x["trace"] for _,a,b in pairs for x in (a,b)]),proof[1],digest(state)]
                and proof[1]["decisions"]==totals["steps"] and proof[1]["teams"]==SEEDS*2,
                "mirrored proof mismatch")
        active += int(totals["unequal"]>0)
        count.update(totals)
    native_check(d["proof"],count["teams"],count["steps"],EPOCHS)
    require(set(sources)==set(ids) and count==d["totals"] and active==d["active"] and
            d["actor"]==pack(initial,state["ema"]),"cannot reproduce EMA")
    return d["actor"]
