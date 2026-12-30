"""Portable checks of the single-decision study. No torch, simulator or completed scores needed."""
import math
from copy import deepcopy
from types import SimpleNamespace as Obj
from unittest.mock import patch
import sys
import act_choice as run
from act_scores import INTS,TEXT,clean

from act_base import require,digest
from act_choice_fit import (ARMS,CONTROL,SCOPES,TRAIN,WIDTH,branch,context,fit,pick,project,rest,select,travel,value)
from act_choice_world import HEAL,SMITH,join,vote
from act_choice import compare_fork,partitions,SIZES


def reject(fn):
    try:
        fn()
    except (RuntimeError,ValueError):
        return
    raise RuntimeError("accepted an invalid paired example")


def feature():
    left = [0.]*32
    left[0],left[1],left[10],left[18],left[20],left[28] = 2/16,1/7,1.,.25,.25,.25
    right = left.copy()
    right[1],right[10],right[9] = 4/7,0.,1.
    hp = [0.,.8,1.,0.,0.,0.,0.,0.,.6,.8,0.,0.,0.,0.,0.,.1]
    c = context(hp)
    other = context(hp[7:14]+hp[:7]+hp[14:])
    x = travel(c,branch(left),branch(right))
    require(len(x)==WIDTH["route"] and len(rest(c,1))==WIDTH["rest"],"dimension")
    require(x==travel(other,branch(left),branch(right)) and rest(c,1)!=rest(other,1),"seat swap")
    require(travel(c,branch(left),branch(left)) is None,"changed indistinguishable route")
    reject(lambda:branch([0.]*32))
    return left,right,hp,x


class Grid:
    def __init__(self,rows):
        self.rows = rows

    def __getitem__(self,ij):
        if not isinstance(ij,tuple):
            return self.rows[ij]
        i,j = ij
        return [r[j] for r in self.rows[i]] if isinstance(i,slice) else self.rows[i][j]


def visibility():
    from act_choice_world import Choice
    left,right,hp,x = feature()
    view = Obj(n=3,public=hp,nums=Grid([[0.]*32,left,right,left]),cats=Grid([[0,6],[0,6],[0,4]]))
    q = Obj(view=view,extra=Grid([[0,0],[1,0],[0,1]]))
    visible = Obj(ACTIONS=("HEAL","SMITH"),Verb=Obj(TRAVEL=6))
    with patch.dict(sys.modules,visible=visible):
        score = lambda i:Obj(argmax=lambda:i)
        require(project(q,score(0),"route")==[(1,x)] and not project(q,score(2),"route"),"map or potion")
        require(vote(q,dict(label="TRAVEL/RestSite/2,4"))==1,"destination")
        reject(lambda:vote(q,dict(label="TRAVEL/Elite/2,5")))
        a,b = [project(q,score(i),"rest")[0] for i in (1,2)]
        require((a[0],b[0])==(2,1) and a[1]==[-v for v in b[1]] and
                not project(q,score(0),"rest"),"orientation or non-heal action")
        q.extra = Grid([[0,0],[1,0],[0,0]])
        require(not project(q,score(1),"rest"),"unavailable smith")
        class Frozen:
            def __call__(self,qs):
                return [result]
        result = score(0)
        q.view.n = 1
        pi = Choice(Frozen(),weights={k:[0.]*n for k,n in WIDTH.items()})
        pi.events.append([])
        with patch.dict(sys.modules,act_roll=Obj(only=None)):
            for k in SCOPES:
                pi.stage = k
                require(pi([q])==[result] and not pi.events[0],"logged an ineligible proceed prompt")


def intervention():
    from act_story import confirmed_upgrades
    def decision(t,seat,option,kind="CARD_SELECT",floor=7):
        return dict(step=t,seat=seat,move=option,kind=kind,act=1,floor=floor)
    sequence = [decision(1,0,SMITH,"REST"),decision(2,1,HEAL,"REST"),decision(3,0,"SELECT_CARD/CARD_A+0")]
    require(not confirmed_upgrades(dict(menu=sequence)),"unconfirmed upgrade")
    for seat,option,place in [(0,"CANCEL_SELECTION",7),(1,"CONFIRM_SELECTION",7),(0,"CONFIRM_SELECTION",11)]:
        require(not confirmed_upgrades(dict(menu=sequence+[decision(4,seat,option,floor=place)])),"wrong confirmation")
    require(confirmed_upgrades(dict(menu=sequence+[decision(4,0,"CONFIRM_SELECTION")]))=={1:"CARD_A"},
            "missing confirmed upgrade")
    x = feature()[-1]
    def menu(step,seat):
        return dict(step=step,seat=seat,act=1,floor=1,kind="MAP",n=2,selected=0,
                    options=["TRAVEL/Monster/2,1","TRAVEL/RestSite/2,4"],move="TRAVEL/Monster/2,1")
    events = [dict(step=i,seat=i-1,scope="route",old=0,chosen=0,options=[dict(index=1,x=x)])
              for i in (1,2)]
    r = dict(menu=[menu(1,0),menu(2,1)])
    possible = join(r,events)
    require(not select(7,"route",possible[:1]),"unpaired vote")
    target = select(7,"route",possible)
    require(len(target)==2 and target[0]["label"]==target[1]["label"] and
            select(7,"route",deepcopy(possible))==target,"nondeterministic intervention")
    other = deepcopy(possible)
    other[1]["old"] = "TRAVEL/Other/2,2"
    require(not select(7,"route",other),"disagreed votes")
    bad = deepcopy(events)
    bad[0]["chosen"] = 1
    reject(lambda:join(r,bad))
    rest_event = dict(seat=0,scope="rest",step=17,floor=3,old=HEAL,
                      options=[dict(index=2,label=SMITH,x=[1.]*11)])
    require(len(select(3,"rest",[rest_event]))==1,"single rest")
    a,b = dict(trace="001",steps=24),dict(trace="002",steps=53)
    compare_fork([3,1,"rest"],a,b,"rest")
    reject(lambda:compare_fork([3,1,"shop"],a,b,"either"))
    reject(lambda:compare_fork(None,a,b,"route"))
    reject(lambda:compare_fork([5,0,"route"],a,a,"route"))


def regression():
    for k,n in WIDTH.items():
        x = [1.]+[0.]*(n-1)
        require(pick(4,[(5,x)],[0.]*n)==4,"identity")
        w = fit([(x,1.),(x,1.),(x,-1.)],k)
        require(math.isclose(w[0],.25) and not any(w[1:]) and
                pick(4,[(5,x)],w)==5 and pick(4,[(5,x)],[-u for u in w])==4,"change sign")
        reject(lambda:fit([],k))
        reject(lambda:fit([(x,float("nan"))],k))
    require(math.isclose(value(dict(enter=1,boss=1,both2=1,floor=24)),1.34),"wrong return")
    require(len(ARMS)==5 and len(TRAIN)==3 and all(k in SCOPES for k in ARMS["joint"]) and
            CONTROL in TRAIN,"comparison arms")


def fixture(split):
    train = split=="train"
    arms = TRAIN if train else tuple(ARMS)
    d = run.empty("unit",split,arms,train)
    for k in arms:
        for i in range(run.BATCH):
            r = dict.fromkeys(INTS,0)
            r.update(dict.fromkeys(TEXT,""))
            r.update(index=i,seed=str(i),priority=i%2,steps=8,floor=2,outcome="normal",
                     trace=digest([i,k if train else "same"]))
            d["groups"][k]["rows"].append(r)
            d["exposure"][k].append([1,0,0])
        d["groups"][k]["native"] = [clean(d["groups"][k]["rows"])]
        d["groups"][k]["seconds"] = [1.5]
    for k in d["events"]:
        d["events"][k] = [dict(step=1,floor=1,seat=i%2,x=[1.]+[0.]*(WIDTH[k]-1))
                          if train else None for i in range(run.BATCH)]
    d["digest"] = digest(d)
    return d


def seat_receipts():
    import act_choice_twin as t
    rows = fixture("test")["groups"]["joint"]["rows"]
    tag = dict(model="joint",live=False)
    proof = dict(binding=dict(tag,indices=list(range(run.BATCH))),
                 clients=[dict(calls=4*run.BATCH,seat=i,projection_bytes=200,latency_ms_p50_p95_p99=[1,2,3])
                          for i in (0,1)],native=[clean(rows)],
                 games=[dict(index=x["index"],trace=x["trace"],seats=[4,4]) for x in rows])
    doc = dict(schema="choices-seats/1",panels=[proof])
    with patch.object(t,"N",run.BATCH):
        require(t.verify(doc,tag,rows)==[4*run.BATCH]*2,"missing joint decisions")
        reject(lambda:t.verify(doc,dict(tag,model="new-rest"),rows))
        proof["clients"][0]["extra_field"] = 0
        reject(lambda:t.verify(doc,tag,rows))


def receipts():
    sizes = {k:run.BATCH for k in SIZES}
    panel = {k:list(map(str,range(n))) for k,n in sizes.items()}
    def corrupt(d):
        d.pop("digest")
        d["digest"] = digest(d)
        reject(lambda:run.validate(d,"unit",d["split"]))
    with patch.object(run,"partitions",return_value=panel),patch.object(run,"SIZES",sizes):
        train = fixture("train")
        w = run.learn(train,"unit")
        require(w["n"]==dict.fromkeys(SCOPES,run.BATCH) and not any(w["weights"]["route"]),"fit identity")
        import act_choice_report as rep
        with patch.object(rep,"load",return_value=w):
            summary = rep.analyze({k:fixture(k) for k in sizes})
            page = rep.report(summary).decode("utf8")
            require(page.count("差异尚不确定")==4 and len(summary["pairs"])==6,"false positive report")
        for split in ("dev","test"):
            d = fixture(split)
            run.validate(d,"unit",split)
            d["groups"]["joint"]["rows"][1]["seed"] = "0"
            corrupt(d)
        bad = deepcopy(train)
        bad["events"]["rest"][0]["x"][1] = 100.
        corrupt(bad)
        bad = deepcopy(train)
        bad["events"]["route"][2] = None
        corrupt(bad)
        bad = deepcopy(train)
        bad["groups"][CONTROL]["native"][0]["errors"] = 1
        corrupt(bad)
        bad = deepcopy(train)
        bad["groups"][CONTROL]["rows"][0]["unwanted"] = "raw"
        corrupt(bad)


if __name__=="__main__":
    visibility()
    intervention()
    regression()
    receipts()
    seat_receipts()
    groups = partitions()
    require(len({s for g in groups.values() for s in g})==sum(SIZES.values()),"overlap")
    print("PASS paired interventions, dimensions, legality, zero control, vote matching, receipts and panels",digest(groups))
