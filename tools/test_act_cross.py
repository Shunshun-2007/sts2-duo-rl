"""Portable tests for anti-duplication, change scopes and comparisons on the same 1,536 starts."""
from copy import deepcopy
from unittest.mock import patch

import act_cross as x
from act_base import BATCH,digest,require
from act_scores import clean
from test_act_choice import fixture,reject


def check():
    base = fixture("test")["groups"]["joint"]["rows"]
    unit = dict(rows=base,native=[clean(base)],seconds=[1.])
    prev = {k:base for k in ("deck-E","joint","vs-early")}
    groups = {k:deepcopy(unit) for k in x.ARMS}
    edges = {a+"_"+b:[None for _ in range(BATCH)] for a,b,_ in x.EDGES}
    doc = dict(id="unit",groups=groups,edges=edges)
    def validate(d):
        return x.validate(dict(d,digest=digest(d)),"unit",prev)
    with patch.object(x,"N",BATCH),patch.object(x.e,"fresh",return_value=[r["seed"] for r in base]):
        rows = validate(doc)
        require(len(rows)==7 and len(x.EDGES)==7 and len(x.PRIMARY)==5 and
                len(set(s["seed"] for g in rows.values() for s in g))==BATCH,"inflated denominator")
        for field,value in (("seed","other"),("trace",digest("changed")),("private",1)):
            bad = deepcopy(doc)
            bad["groups"]["joined"]["rows"][0][field] = value
            reject(lambda:validate(bad))
        bad = deepcopy(doc)
        bad["groups"]["rest-combat"]["native"][0]["errors"] = 1
        reject(lambda:validate(bad))
        bad = deepcopy(doc)
        bad["groups"]["joint"] = unit
        reject(lambda:validate(bad))
        bad = deepcopy(doc)
        bad["groups"]["rest-combat"]["rows"][0]["trace"] = digest("used")
        for name,scope in (("joined-combat_rest-combat","rest"),("new-rest_rest-combat","PHROG_PARASITE"),
                           ("rest-combat_vs-early","route")):
            bad["edges"][name][0] = [3,1,scope]
        validate(bad)
        bad["edges"]["rest-combat_vs-early"][0][-1] = "rest"
        reject(lambda:validate(bad))
        bad["edges"]["rest-combat_vs-early"][0][-1] = "route"
        bad["edges"]["new-rest_rest-combat"][0][-1] = "TUNNELER"
        reject(lambda:validate(bad))
    return rows,dict(doc,digest=digest(doc))


if __name__=="__main__":
    from act_cross_twin import coefficients
    from act_choice_fit import WIDTH,pick
    from act_cross_report import analyze,report,interaction
    from act_encounter_twin import verify
    from act_cross_twin import SCHEMA,MODEL
    rows,doc = check()
    from act_followup_book import cases
    from act_followup import render,CROSS,block
    rows["joint"] = deepcopy(rows["joint"])
    rows["joint"][3] = dict(rows["joint"][3],floor=3)
    require(next(iter(cases(rows,"cross")))==(3,"new-rest","joint"),"lost shared-arm review")
    rows["joint"][3] = dict(rows["joint"][3],floor=2)
    prev = {k:rows["deck-E"] for k in x.e.TIERS}
    summary = analyze(doc,rows,prev)
    board = block("supplement","",rows,CROSS,0,list(summary["pairs"].values()))
    board["pairs"][0].update(nine=1.,family=5)
    require("九项一起校正" in render([board]).decode(),"missing combined caption")
    require(len(summary["pairs"])==5 and all(r["adjusted"]==r["nine"]==1.
            for r in summary["pairs"].values()) and "差异尚不确定" in report(summary).decode(),"false uplift")
    for v in rows["rest-combat"]:
        v["enter"] = 1
    q = interaction(rows,x.GRID[0],x.GRID[1])
    require(q["change"]==1 and q["ci95"]==[1.,1.],"pairwise interaction sign")
    rows["rest-combat"][0]["priority"] = 1
    reject(lambda:interaction(rows,x.GRID[0],x.GRID[1]))
    weights = coefficients(dict(route=[1.]*WIDTH["route"],rest=[2.]*WIDTH["rest"]))
    require(pick(2,[(0,[8.]*WIDTH["route"]),(1,[-3.]*WIDTH["route"])],weights["route"])==2 and
            weights["rest"]==[2.]*WIDTH["rest"],"route override in isolated worker")
    reject(lambda:verify(dict(schema=SCHEMA,panels=[]),dict(model=MODEL,live=False),[],SCHEMA,MODEL))
    print("PASS four added deployments, shared denominator and seven isolated changes")
