"""Secondary training-only history calibration. A single signed scalar, shared by
both seats. Never changes a first visit, a battle, the legal set or the team reward."""
from base import (HOME,OUT,REPS,PLAN,S,E,ARMS,HERE,Path,digest,sha,require,dump,load,
                  make_panel,panel,prior_panel,OLD,validated,QA,label)
from datetime import datetime,timezone
from collections import Counter,defaultdict
from statistics import mean
import math

ARM_NAMES = ("paired_h","mc_h")
CFG = dict(schema="credit-repeated-pick/1",namespace="sts2-115-duo-a10-repeated-pick-01",
           arms=list(ARM_NAMES),replicas=REPS,mode="greedy",sampler=88234,
           train_n=64,dev_n=128,reserved=1,l2=.01,scope="pick only, same exact local menu",
           trigger="Third monitoring replica reopens card offers many times before resolving.",
           method="One delta per shared actor. Add delta * accepted action count only to card-offer scores.",
           fit="Last accepted choice on each repeated identical local picker screen in a successful fresh training team. Include skips. Equal weight per eligible team, then per screen.",
           fallback="No repeated successful training screen gives zero optimum under the quadratic penalty.",
           freeze="All original weights, previous revisit scalar, other menus, card acquisition gate, map and combat.",
           evaluation="Fresh development seeds. Single paired greedy rollout each. Report repeated offers, card picks, two-win outcome and caps jointly. No selection or retuning.")


def new_panel():
    return make_panel(CFG["namespace"],CFG["train_n"]*len(REPS),CFG["dev_n"],CFG["reserved"])


def disjoint():
    p = new_panel()
    seeds = {s for part in p["partitions"].values() for s in part}
    prev = load(OLD/"revisit/registration.json")["plan"]
    history = [panel(),prior_panel(),make_panel(prev["fresh"],1,prev["fresh_n"],1)]
    history.extend(load(HERE/f"runs/pilot-{x}/panel.json") for x in range(1701,1704))
    for obj in history:
        require(seeds.isdisjoint(s for sect in obj["partitions"].values() for s in sect),
                "secondary panel collision")
    require(seeds.isdisjoint(label(t) for t in QA) and "9CRED1T28A10" not in seeds,
            "diagnostic overlap")
    return p


def spec(out):
    return dict(panel=disjoint()["sha256"],source=sha(__file__),driver=sha(HOME/"exit_study.py"),
                parent=load(out/"registration.json")["interface"],config=CFG)


def register(out):
    validated(out,live=False)
    s = spec(out)
    require(not list((out/"eval").glob("*/*/done.json")),"register before primary evaluations")
    (out/"exit").mkdir(parents=True,exist_ok=False)
    dump(out/"exit/registration.json",dict(plan=s,utc=datetime.now(timezone.utc).isoformat(),
                                           interface=digest(s)))
    print("Registered pick calibration",digest(s),s["panel"])


def validate(out):
    d = load(out/"exit/registration.json")
    require(d["plan"]==spec(out) and d["interface"]==digest(d["plan"]),"calibration registry drift")
    return d["interface"]


def examples(rows,obs):
    """Every observation is matched to an accepted local choice. No manual
    preference for a particular card, for taking a card, or for skipping."""
    teams = []
    require(len(rows)==len(obs)==CFG["train_n"],"calibration attempts")
    for r,steps in zip(rows,obs):
        require(r["split"]=="train" and r["method"]=="greedy" and
                r["result"] in ("two_wins","team_death"),"calibration label")
        require([t[0] for t in r["targets"] if t[1]==1]==[s["i"] for s in steps],"missing picker")
        seen,last = {},{}
        for s in steps:
            m = r["menu"][s["i"]]
            key = m["seat"],s["key"]
            chosen = m["selected"]
            c,z = s["counts"],s["z"]
            require(len(c)==len(z)==len(m["choices"]) and all(math.isfinite(v) for v in z)
                    and max(range(len(z)),key=z.__getitem__)==chosen,"invalid greedy training record")
            prior = seen.setdefault(key,[0]*len(c))
            require(prior==c,"same-seat accepted counts")
            if sum(c)>0:
                last[key]=(z,c,chosen)
            prior[chosen]+=1
        if last and r["wins"]==2:
            teams.append(list(last.values()))
    return teams


def loss_grad(teams,w):
    loss = CFG["l2"]*w*w/2
    grad = CFG["l2"]*w
    for group in teams:
        scale = 1/(len(teams)*len(group))
        for z,c,j in group:
            logits = [v+w*n for v,n in zip(z,c,strict=True)]
            pivot = max(logits)
            mass = [math.exp(v-pivot) for v in logits]
            norm = sum(mass)
            loss+=scale*(math.log(norm)+pivot-logits[j])
            grad+=scale*(sum(v*n for v,n in zip(mass,c))/norm-c[j])
    return loss,grad


def calibrate(rows,obs):
    teams = examples(rows,obs)
    lo,hi = -1.,1.
    while loss_grad(teams,lo)[1]>0:
        lo*=2
    while loss_grad(teams,hi)[1]<0:
        hi*=2
    for _ in range(80):
        mid = (lo+hi)*.5
        if loss_grad(teams,mid)[1]<0:
            lo=mid
        else:
            hi=mid
    w = (lo+hi)*.5 if teams else 0.
    if abs(w)<1.e-12:
        w=0.
    old = loss_grad(teams,0.)[0]
    new,g = loss_grad(teams,w)
    require(math.isfinite(w) and abs(g)<1.e-8 and new<=old+1.e-10,"convex fit failed")
    return dict(eligible=len(teams),screens=sum(map(len,teams)),objective_before=old,
                objective_after=new,gradient=g,delta=w,all_train=len(rows))


class Extra:
    """One additional linear term, never a rule or a second actor call."""
    def __init__(self,pi,w):
        self.pi,self.w = pi,w

    @property
    def calls(self):
        return self.pi.calls

    def __call__(self,qs):
        import numpy as np
        z = self.pi(qs)
        for j,q in enumerate(qs):
            if q.family==1:
                z[j] = z[j]+np.float32(self.w)*q.hist[:,0]
        return z
