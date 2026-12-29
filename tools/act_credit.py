"""Team targets computed only after natural termination. No policy object imported."""
from collections import defaultdict
from itertools import groupby
import numpy as np

from act_base import require
from act_roll import battles

# Public state, intercept, six symmetric combinations and four remaining-resource interactions.
PUBLIC = 35
OUTPUTS = 3


def state(p):
    hp = float(p[1]+p[8])
    block = float(p[3]+p[10])
    energy = float(p[4]+p[11])
    cards = float(p[5]+p[12])
    foe = min(3.,float(p[17]))
    ready = float(p[6]+p[13])
    return np.clip(np.array([*p,1.,hp,block,energy,cards,foe,ready,energy*cards,energy*foe,
                             block*p[23],hp*foe],np.float64),-5.,5.)


def material(event):
    p = event.public
    return float(p[1]+p[8])*75.,max(0.,float(p[17])*120.)


def team_gain(start,end):
    # One telescoping material change per round. Count each health bar once.
    hp,enemy = start
    after,left = end
    return (np.clip(enemy-left,-60.,75.)+2.6*np.clip(after-hp,-65.,35.))/30.


def episode_value(row):
    n2 = sum(f["act"]==2 and f["status"]=="won" for f in row["fights"])
    return (row["fights_won"]/6.+.35*row["elites_won"]+2.*(row["highest_act"]>=2)
            +.5*min(2,n2)+1.*(row["highest_act"]>=3)+2.*(row["result"]=="win"))


def target_rows(game):
    """A short credit window, the whole encounter and actual onward progress.

    The public event at the next turn includes the enemy response. On a defeat only the
    last displayed enemy total is available. There is no reward for unobserved damage.
    """
    r = game.row
    result = []
    qualities = []
    for slot,f in battles(r):
        if slot!=r["target"]:
            continue
        seq = [game.events[j] for j in range(f["step"],f["end"])]
        won = int(f["status"]=="won")
        final = sum(max(0,x) for x in f["end_hp"]),0. if won else material(seq[-1])[1]
        start = material(seq[0])
        normal = max(50.,start[1])
        cap = max(1.,sum(f["max_hp"]))
        progress = np.clip((start[1]-final[1])/normal,-1.,1.)
        quality = 2.*won+progress+final[0]/cap
        qualities.append(float(quality))
        rounds = [list(chunk) for _,chunk in groupby(seq,lambda v:v.turn)]
        tail = 0.
        for i in reversed(range(len(rounds))):
            last = i+1==len(rounds)
            end = final if last else material(rounds[i+1][0])
            boundary = (1.25*won-.65*(f["status"]=="loss")) if last else 0.
            for e in rounds[i]:
                if e.action is None:
                    continue
                now = material(e)
                short = team_gain(now,end)+.43*tail+boundary
                full = 2.*won+np.clip((now[1]-final[1])/normal,-1.,1.)+(final[0]-now[0])/cap
                result.append((e.action,state(e.public),[short,full,episode_value(r)]))
            tail = team_gain(material(rounds[i][0]),end)+.43*tail+boundary
    require(len(result)==len(r["randomized"]),"missing learning labels")
    quality = sum(qualities)+.18*episode_value(r)
    return result,quality


def center(values):
    std = values.std()
    return np.clip((values-values.mean())/max(.05,std),-3.,3.)


def other_lanes(quality,groups):
    """Each sample is compared to the other lanes of its own verified combat prefix."""
    out = np.zeros(len(quality),np.float64)
    for group in groups.values():
        n = len(group)
        require(n>=2,"need multiple lanes")
        total = sum(quality[i] for i in group)
        for i in group:
            out[i] = quality[i]-(total-quality[i])/(n-1)
    return out


class Baseline:
    """Separate public ridge critics. Predict from preceding batches, then update statistics."""
    def __init__(self):
        self.xx = np.zeros((PUBLIC,PUBLIC),np.float64)
        self.xy = np.zeros((PUBLIC,OUTPUTS),np.float64)

    def pack(self):
        return dict(xx=self.xx.tolist(),xy=self.xy.tolist())

    def restore(self,d):
        for key,value in (("xx",self.xx),("xy",self.xy)):
            y = np.asarray(d[key],np.float64)
            require(y.shape==value.shape and np.isfinite(y).all(),"invalid public baseline")
            value[:] = y

    def advantages(self,games):
        require(len({g.row["target"] for g in games})==1,"mixed target batch")
        groups = defaultdict(list)
        quality,actions,x,y,owner = [],[],[],[],[]
        for i,g in enumerate(games):
            samples,q = target_rows(g)
            quality.append(q)
            groups[g.row["index"]].append(i)
            for a,u,t in samples:
                actions.append(a)
                x.append(u)
                y.append(t)
                owner.append(i)
        require(actions,"no sampled action")
        x = np.stack(x)
        y = np.asarray(y,np.float64)
        require(x.shape==(len(actions),PUBLIC) and y.shape==(len(actions),OUTPUTS),"bad regression")
        value = x@np.linalg.solve(self.xx+8.*np.eye(PUBLIC),self.xy)
        residual = y-value
        self.xx = .94*self.xx+x.T@x
        self.xy = .94*self.xy+x.T@y
        local,fight,total = (center(v) for v in residual.T)
        matched = games[0].row["target"]!="climb"
        if matched:
            contrast = other_lanes(quality,groups)
            adv = .55*local+.20*fight+.25*center(contrast[owner])
        else:
            contrast = np.zeros(len(games))
            adv = .64*local+.28*fight+.08*total
        require(np.isfinite(adv).all(),"invalid advantage")
        info = dict(quality=float(np.mean(quality)),contrast_sd=float(np.std(contrast)),
                    active_lanes=int(np.count_nonzero(contrast)),
                    mean_target=y.mean(0).tolist(),rmse=np.sqrt((residual**2).mean(0)).tolist())
        return actions,center(adv).astype(np.float32),info
