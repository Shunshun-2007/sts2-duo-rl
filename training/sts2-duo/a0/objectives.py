"""Targets built AFTER native receipts, kept entirely outside actor inputs."""
from common0 import require,Counter
from visible import T,E,S,R,I,G,W,Kind,CreatureKind,ItemZone,Verb,A
import numpy as np

def foe_hp(f):
    return sum(max(0,int(x[E.HP])) for x in f.table(T.CREATURES)
               if x[E.KIND]==CreatureKind.ENEMY and x[E.ALIVE])

def incoming(f,i):
    return sum(max(0,int(x[I.HITS]))*max(0,int(x[I.DMG_SEAT0+i])) for x in f.table(T.INTENTS))

def relics(f,i):
    return sum(1 for x in f.table(T.RELICS) if x[R.SEAT]==i and x[R.ZONE]==ItemZone.OWNED)


class Receipts:
    """Only realized changes. No querying alternate actions or scoring hypothetical states."""
    def __init__(self):
        self.effects={}

    def __call__(self,t,f,g,q,bind,j,z,choices,history,voc):
        i=q.seat
        a,b=f.table(T.SEATS),g.table(T.SEATS)
        dh=int(b[i,S.HP])-int(a[i,S.HP])
        dg=dr=hit=guard=lost=rescued=0
        # When a turn boundary is crossed effects cannot be ascribed to one play.
        if q.stage==0 and q.view.n>1:
            won=int(g.gvals[G.COMBATS_WON])>int(f.gvals[G.COMBATS_WON])
            same=not g.is_terminal and g.gvals[G.IN_COMBAT] and g.gvals[G.COMBAT_ROUND]==f.gvals[G.COMBAT_ROUND]
            act=Verb(int(f.actions[bind[j]][A.VERB]))
            if act!=Verb.END_TURN and (same or won):
                # HP only, capped; never infer RNG, unrevealed stats or a killing blow.
                hit=min(30,max(0,foe_hp(f)-(0 if won else foe_hp(g))))
                if same and not won:
                    before=max(0,incoming(f,i)-int(a[i,S.BLOCK]))
                    after=max(0,incoming(g,i)-int(b[i,S.BLOCK]))
                    guard=min(20,max(0,before-after))
            if act!=Verb.END_TURN and (same or won or g.is_terminal):
                lost=min(20,max(0,-dh))
                if a[i,S.ALIVE] and not b[i,S.ALIVE]:
                    lost+=8
        elif q.stage==1 and not g.is_terminal:
            if f.kind==Kind.REWARD:
                dg=max(0,int(b[i,S.GOLD])-int(a[i,S.GOLD]))
                dr=max(0,relics(g,i)-relics(f,i))
            if f.kind==Kind.REST:
                rescued=max(0,int(b[:,S.HP].sum()-a[:,S.HP].sum()))
        out=self.effects.setdefault((t.index,t.lane),[])
        require(len(out)==f.step_id,"duplicate/missing training receipt")
        out.append([hit,guard,lost,dg,dr,rescued])

    def attach(self,trials):
        require(len(trials)==len(self.effects),"missing receipt groups")
        for game in trials:
            r=game.row
            seq=self.effects.pop((r["index"],r["lane"]))
            require(len(seq)==len(game.steps)==r["steps"],"receipt sequence")
            r["effects"]=seq


def targets(trials):
    """MC team outcomes. One reward at the native terminal; gamma=lambda=1.
    Dense feedback is a separate curriculum objective, never part of a win.
    """
    events=[]; labels=[]; counts=Counter()
    for trial in trials:
        r=trial.row
        require(r["reason"] in ("WIN","DEATH") and r["result"] in ("win","loss")
                and len(trial.steps)==r["accepted"]==len(r["effects"]),"incomplete team")
        y=float(r["result"]=="win")
        require(y==float(r["reason"]=="WIN"),"mixed terminal")
        prog=min(1.,(r["fights_won"]+r["elites_won"]+2*r["bosses_won"]+2*(r["highest_act"]-1))/24.)
        for idx,(step,change) in enumerate(zip(trial.steps,r["effects"],strict=True)):
            q=step.local
            combat=q.stage==0
            fight=step.fight if combat else step.fight+1
            on_four=elite=False
            z=0.
            if fight<=len(r["fights"]):
                b=r["fights"][fight-1]
                hp=sum(b["end_hp"])/max(1,sum(b["max_hp"]))
                z=.60*float(b["status"]=="won")+.40*min(1.,hp)
                if combat:
                    require(b["step"]<=idx<b["end"],"different battle")
                    on_four=fight==4
                    elite=b["room"]=="Elite"
            elif combat:
                raise RuntimeError("combat without receipt")
            hit,guard,lost,gold,relic,heal=change
            short=(hit+1.6*guard-1.8*lost)/10 if combat else (
                min(1.,gold/15)+min(1.,relic)+.25*min(1.,heal/21))
            events.append(step)
            labels.append([y,prog,z,short,int(on_four),int(elite),int(combat),q.group,step.ready])
            if step.ready:
                counts[f"seat{q.seat}"]+=1
                if combat:
                    counts["combat"]+=1
                    counts["four"]+=int(on_four)
                    counts["elite"]+=int(elite)
                    counts["both"]+=int(eligible_both(on_four,elite))
                if q.group>=0:
                    counts[f"menu{q.group}"]+=1
    return events,np.asarray(labels,np.float32),dict(counts)


def eligible_both(a,b):
    return a and b


def advantage(labels,v,cfg,scale):
    """Critic reads pre-decision public inputs only. Auxiliary terms have fixed units.
    Zero terminal variance stays zero. Priority only multiplies selected combat losses.
    """
    y,prog,battle,local,four,elite,isfight,group,free=labels.T
    require(v.shape==(len(labels),3),"value predictions")
    raw=(y-v[:,0])*4.
    result=np.zeros_like(y)
    weight=np.ones_like(y)
    ranges=[]
    for k in (-1,0,1,2,3):
        battle_k=k<0
        ix=(free==1) & ((isfight==1) if battle_k else (group==k))
        if not np.any(ix):
            continue
        m=raw[ix].copy()
        if cfg["aux"]:
            # The short horizon term is deliberately local. No rewards for a particular card ID.
            x=(prog[ix]-v[ix,1])*1.4+(battle[ix]-v[ix,2])*(.50 if battle_k else .75)
            x+=local[ix]*(.90 if battle_k else 1.3)
            m+=scale*x
        # The per-group mean baseline removes uninformative offsets. Avoid amplifying tiny noise.
        if len(m)>1:
            m-=m.mean()
        m=np.clip(m,-3.,3.)
        result[ix]=m
        if battle_k and cfg["focus"]:
            priority=1.+1.*four[ix]+1.5*elite[ix]
            weight[ix]=priority/priority.mean()
        ranges.append(dict(group=k,n=len(m),std=float(m.std()),abs=float(np.mean(abs(m))),
                           weight=float(weight[ix].mean())))
    return result,weight,ranges
