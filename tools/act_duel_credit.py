"""Team-only labels for the sampled fight, evaluated after a real terminal receipt."""
from collections import defaultdict
from itertools import groupby
import numpy as np

from act_base import require
from act_credit import Baseline,PUBLIC,state,center,other_lanes
from act_duel import CREDIT,LANES,GROUP
from act_duel_model import visible_hp


def health(p):
    return round(75*float(p[1]+p[8])),visible_hp(p)


def difference(a,b):
    # Credit only net visible movement. A hidden total is never zero or a kill.
    return 0. if a is None or b is None else a-b


def quality(room,won,lost,rounds,retained,down,progress,early,enter):
    if room=="Elite":
        return 2.6*won-.45*lost+1.65*won*retained-.40*down+.40*progress+.25*enter
    require(room=="Boss","unknown encounter")
    speed = (16-min(16,rounds))/8 if won else 0.
    return 2.8*won-.45*lost+.80*speed+.65*progress+.38*early+.12*won*retained


def labels(game):
    r = game.row
    room = r["target"]
    elite = room=="Elite"
    f = next(x for x in r["fights"] if x["step"]==r["prefix_actions"])
    require(f["act"]==1 and f["room"]==room,"misassigned returns")
    seq = [game.events[i] for i in range(f["step"],f["end"])]
    rounds = [list(chunk) for _,chunk in groupby(seq,lambda e:e.turn)]
    first = health(seq[0].public)
    won,lost = int(f["status"]=="won"),int(f["status"]=="loss")
    final = (sum(max(0,v) for v in f["end_hp"]),0 if won else visible_hp(seq[-1].public))
    cap = max(1,sum(f["max_hp"]))
    normal = max(50,first[1] or 0)
    left = next((health(events[0].public)[1] for events in rounds if events[0].turn>=5),
                0 if won and f["rounds"]<=4 else None)
    early = np.clip(difference(first[1],left)/normal,-1.,1.)
    progress = np.clip(difference(first[1],final[1])/normal,-1.,1.)
    enter = int(r["highest_act"]>=2)
    down = int(f["first_down"] is not None)
    q = quality(room,won,lost,f["rounds"],min(1.,final[0]/cap),down,progress,early,enter)
    onward = enter+.25*(sum(f["act"]==2 and f["status"]=="won" for f in r["fights"])>=2)
    tail = 0.
    result = []
    for j in reversed(range(len(rounds))):
        last = j==len(rounds)-1
        end = final if last else health(rounds[j+1][0].public)
        boundary = (1.5*won-.9*lost) if last else 0.
        def short(now):
            enemy = min(75.,max(-60.,difference(now[1],end[1])))
            hp = min(30.,max(-65.,end[0]-now[0]))
            return (enemy+(3.25 if elite else 1.75)*hp)/30. + (.48 if elite else .56)*tail+boundary
        for event in rounds[j]:
            if event.action is None:
                continue
            now = health(event.public)
            remain = difference(now[1],final[1])/normal
            fight = q+.30*np.clip(remain,-1.,1.)+(.7 if elite else .2)*(final[0]-now[0])/cap
            result.append((event.action,state(event.public),[short(now),fight,onward]))
        tail = short(health(rounds[j][0].public))
    require(len(result)==len(r["randomized"]),"lost training decision")
    return result,float(q)


class Critic(Baseline):
    """Use the previous batch's public ridge fit and independent same-opening contrasts."""
    def advantages(self,games):
        room = games[0].row["target"]
        groups = defaultdict(list)
        quality,actions,x,y,owner = [],[],[],[],[]
        for i,g in enumerate(games):
            require(g.row["target"]==room,"mixed rooms")
            parts,value = labels(g)
            quality.append(value)
            groups[g.row["index"]].append(i)
            for a,public,targets in parts:
                actions.append(a)
                owner.append(i)
                x.append(public)
                y.append(targets)
        require(len(groups)==GROUP and all(len(v)==LANES for v in groups.values()) and actions,
                "missing paired outcomes")
        x,y = np.stack(x),np.asarray(y,np.float64)
        residual = y-x@np.linalg.solve(self.xx+8.*np.eye(PUBLIC),self.xy)
        self.xx = .94*self.xx+x.T@x
        self.xy = .94*self.xy+x.T@y
        paired = other_lanes(quality,groups)
        terms = [center(v) for v in residual.T]+[center(paired[owner])]
        adv = sum(w*v for w,v in zip(CREDIT[room],terms,strict=True))
        require(np.isfinite(adv).all(),"nonfinite advantages")
        return actions,center(adv).astype(np.float32),dict(quality=float(np.mean(quality)),
            sd=float(paired.std()),active=int(np.count_nonzero(np.abs(paired)>1.e-8)))
