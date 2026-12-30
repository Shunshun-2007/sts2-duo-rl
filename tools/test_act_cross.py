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
    return rows,doc


if __name__=="__main__":
    check()
    print("PASS four added deployments, shared denominator and seven isolated changes")
