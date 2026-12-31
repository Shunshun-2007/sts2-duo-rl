"""Portable tests for fresh two-by-two removals on the mature deployment."""
from copy import deepcopy
from unittest.mock import patch

import act_factor as f
from act_base import BATCH,digest,require
from act_scores import clean
from test_act_choice import fixture,reject


def flags():
    move = [1,1,4,2]
    a = dict(index=4,initial="start",mode="standard",ascension=10,characters=["S","S"],
             priority=0,seed="qa",trace="original",steps=2,moves=[[1,0,11,1],move])
    b = dict(a,trace="second",moves=[a["moves"][0],[2,1,3,2]])
    log = [[1,"potion"]]
    proof = dict(index=4,trace=a["trace"],entries=log)
    f.check_events(4,[a],[proof])
    require(f.fork(a,b,log,log,"potion")==[1,1,"potion"],"eligible item scoring change")
    for entries in (log+log,[[2,"potion"]],[[1,"rest"]],[[0,"offer"]],[[True,"potion"]]):
        reject(lambda:f.check_events(4,[a],[dict(proof,entries=entries)]))
    reject(lambda:f.check_events(4,[a],[]))
    reject(lambda:f.check_events(4,[a],[dict(proof,trace=b["trace"])]))
    reject(lambda:f.fork(a,b,log,log,"offer"))
    reject(lambda:f.fork(a,b,[],log,"potion"))
    reject(lambda:f.fork(a,b,log,[],"potion"))
    reject(lambda:f.fork(a,dict(b,priority=1),log,log,"potion"))
    for field in (1,3):
        bad = deepcopy(b)
        bad["moves"][1][field] += 1
        reject(lambda:f.fork(a,bad,log,log,"potion"))


def check():
    base = fixture("test")["groups"]["joint"]["rows"]
    unit = dict(rows=base,native=[clean(base)],seconds=[1.])
    groups = {k:deepcopy(unit) for k in f.ARMS}
    edges = {a+"_"+b:[None]*BATCH for a,b,_ in f.EDGES}
    doc = dict(id="unit",groups=groups,edges=edges)
    def validate(d):
        return f.validate(dict(d,digest=digest(d)),"unit")
    with patch.object(f,"N",BATCH),patch.object(f,"fresh",return_value=[r["seed"] for r in base]):
        rows = validate(doc)
        require(len(rows)==6 and len(f.EDGES)==5 and len(f.PRIMARY)==5 and
                len({r["seed"] for g in rows.values() for r in g})==BATCH,"wrong unit of replication")
        for field,value in (("seed","other"),("trace",digest("bad")),("hidden",1),("priority",1)):
            bad = deepcopy(doc)
            bad["groups"]["no-extra"]["rows"][0][field] = value
            reject(lambda:validate(bad))
        bad = deepcopy(doc)
        bad["groups"]["rest-combat"]["native"][0]["errors"] = 1
        reject(lambda:validate(bad))
        bad = deepcopy(doc)
        bad["groups"]["joint"] = unit
        reject(lambda:validate(bad))
        bad = deepcopy(doc)
        bad["groups"]["rest-combat"]["rows"][0]["trace"] = digest("changed")
        bad["groups"]["potions-only"]["rows"][0]["trace"] = digest("changed")
        for key in ("no-extra_potions-only","offers-only_rest-combat"):
            bad["edges"][key][0] = [3,1,"potion"]
        bad["edges"]["rest-combat_vs-early"][0] = [5,0,"route"]
        validate(bad)
        for tag in ([0,1,"potion"],[8,1,"potion"],[3,0,"potion"],[2,1,"potion"],
                    [3,2,"potion"],[3,1,"offer"],None):
            bad["edges"]["offers-only_rest-combat"][0] = tag
            reject(lambda:validate(bad))
    return rows,dict(doc,digest=digest(doc))


def repeatability():
    from act_consistency import attrition,switches,report,COHORT,KEYS
    from act_robust import movement
    def case(i,outcome):
        # Synthetic records for arithmetic tests. Real records are validated before this stage.
        return dict(index=i,seed=str(i),priority=i%2,boss=int(outcome=="boss" or outcome=="win"),
                    boss_enemy="VANTOM",boss_win=int(outcome=="win"),outcome=outcome,last_enemy="",
                    enter=int(outcome=="win"),fight2=0,first2=0,both2=0,act3=0,win=0,
                    floor=7,steps=20,uses=1,picks=0)
    left = [case(i,("normal","elite","boss","win")[i%4]) for i in range(128)]
    right = [case(i,"boss" if i%4==3 else "win") for i in range(128)]
    g = attrition(left)
    require(g["spread"]==[32] and g["priority"]==[0,32] and g["seen"]==64,"subgroup arithmetic")
    reject(lambda:attrition(left[1:]))
    d = movement(left,right,"enter")
    t = dict(p=d["p"],effect=dict(change=.5,ci95=[.4,.6],improved=96,regressed=32,n_seeds=128),
             positive=True,adjusted=.001)
    v = switches(left,right,t)
    require(v["gained"]==[32,32,0,32] and v["dropped"]==[0,0,0,32],"unmatched failures")
    reject(lambda:switches(left,right,dict(t,p=1.)))
    stub = dict(groups={k:g for k in KEYS},pairs=[v,v])
    require("128" in report({k:stub for k in COHORT}).decode(),"missing denominator")


if __name__=="__main__":
    from act_factor_report import analyze,report
    from act_followup_book import cases,first_change
    from act_followup import render,block,FACTOR
    flags()
    repeatability()
    require(len(set(f.fresh()))==f.N==2048,"seed overlap")
    require(set(f.MODES.values())=={("base","ready-camp"),("potion","ready-camp"),
            ("card","ready-both"),("merged","ready-both")},"partial factorial")
    rows,doc = check()
    summary = analyze(doc,rows)
    require(len(summary["pairs"])==5 and all(r["adjusted"]==1. and not r["positive"]
            for r in summary["pairs"].values()) and "差异尚不确定" in report(summary).decode() and
            summary["interaction"]["ci95"]==[0.,0.],"false positive on identical trajectories")
    require(summary["cost"]["teams"]==6*BATCH and summary["cost"]["blocks"]==6,"incomplete workload")
    tests = [summary["pairs"][k] for _,_,k in f.PRIMARY]
    board = block("independent","",rows,FACTOR,0,tests)
    prior = deepcopy(board)
    prior["pairs"][0].update(nine=1.,family=5)
    require("九项一起校正" in render([prior,board]).decode(),"cross caption lost")
    rows["potions-only"][7]["floor"] = 9
    require(next(iter(cases(rows,"factor")))==(7,"potions-only","rest-combat"),"wrong replay")
    m = dict(step=0,act=1,seat=1,move="PICK_OFFER_CARD/TEST+1",floor=4,hp=22)
    r = dict(menu=[m],moves=[[0,1,12,0,3]])
    s = dict(menu=[dict(m,move="CHOOSE_OPTION/CARD_REWARD_ALT/SKIP")],moves=[[1,1,11,0,3]])
    line = first_change("factor","potions-only","rest-combat",r,s,lambda k,v:v)
    require("拿到TEST+" in line and "跳过" in line and "第 4 层" in line,"unclear card description")
    print("PASS independent starts, four removal cells, two references and intervention checks")
