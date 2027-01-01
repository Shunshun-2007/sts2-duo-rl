"""Register the validation and test separately. Test deployment is entirely determined by dev."""
import json
from pathlib import Path

import act_duel_bank as d
import act_duel as u
import act_duel_protocol as p
from act_base import TOOL,ROOT,require,now,digest,normalized,atomic,load

DEV = ROOT/"docs/evidence/acts-duel-dev.json"
TEST = ROOT/"docs/evidence/acts-duel-test.json"


def compact(path,obj):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".writing")
        tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n",
                       encoding="utf-8")
        tmp.replace(path)
    require(load(path)==obj,"changed panel file")


def content(doc):
    # A collaborator can verify an independent replay without matching the first machine's clock.
    return digest(dict(id=doc["id"],split=doc["split"],edges=doc["edges"],selected=doc["selected"],
                       groups={k:dict(rows=v["rows"],native=[n for n,t in v["batches"]])
                               for k,v in doc["groups"].items()}))


def register(path,plan,write):
    document = dict(design=plan,id=digest(plan))
    if write and not path.exists():
        atomic(path,dict(**document,utc=now()))
    saved = load(path)
    require(all(saved[k]==v for k,v in document.items()),"evaluation changed since freeze")
    return document["id"]


def design(split,write=False):
    require(split in ("dev","test"),"unknown evaluation panel")
    reg,assets,menu,nets,pair = u.trained()
    files = [Path(__file__),TOOL/"act_duel_protocol.py",TOOL/"act_duel_run.py",
             TOOL/"act_duel_stats.py",TOOL/"act_robust.py",TOOL/"act_stability.py",TOOL/"act_scores.py",
             d.ROUTE.parent/"a0/metrics0.py"]
    plan = dict(schema="duo-a10-duel-eval/1",study=reg["identity"],panel=d.seeds()["sha256"],
        dev=list(p.DEV),test=list(d.ARMS),openings=d.SIZES,
        models={k:{t:w["model"] for t,w in v.items()} for k,v in pair.items()},
        primary=[list(x) for x in p.PRIMARY],edges=[list(x) for x in p.SQUARE],
        files={path.name:normalized(path) for path in files},
        sampling="Greedy, one natural game per seed and deployment. Standard A10 SILENT+SILENT. "
                 "Check both pairs of parallel edges and the first different legal action in each game.",
        decision="Use the predeclared development rank in the training plan. Test once after numerical freeze, "
                 "even for a weak candidate. Primary outcome actual Act 2 entry among all starts. "
                 "One family of seven two-sided exact McNemar tests, Holm < .05 plus a positive delta for "
                 "a gain. Also show Wilson rates and marginal paired 95% intervals (5000 bootstrap draws, "
                 "seed 117923). Survival denotes first elite WON, retreat reported separately. Fast denotes "
                 "boss WON by round 12. Only isolated changes with exactly paired combat starts enter the "
                 "two conditional tests. No thresholds based on test outcomes.",
        diagnostic="Describe HP retained with zero for failed fights, players down, victories before turn 13, "
                   "restricted turns where losses cost 16, turns among double wins, and net public enemy HP "
                   "depletion through four rounds. Require both totals known for both sides. A win before "
                   "round 5 ends at zero. Omit early deaths from this net-HP comparison with explicit counts. "
                   "Additional enemy, seat-order and interaction analyses are descriptive.")
    identity = register(DEV,plan,write and split=="dev")
    selected = None
    if split=="test":
        doc = load(d.OUT/"dev.json")
        p.validate(doc,identity,"dev")
        selected = doc["selected"]
        freeze = dict(plan=identity,dev=content(doc),selected=selected,
                      models={k:pair[k][t]["model"] for k,t in selected.items()},
                      test_seeds=digest(d.tokens("test")),arms=list(d.ARMS),
                      reset_count=d.SIZES["test"],teams=len(d.ARMS)*d.SIZES["test"])
        identity = register(TEST,freeze,write)
    return identity,assets,menu,nets,pair,selected


def heads(key,models,selected):
    if key==p.CONTROL:
        return {}
    if key in p.ISOLATED:
        room,t = p.ISOLATED[key]
        return {room:models[room][t]}
    require(key in d.ARMS and selected,"invalid deployment")
    return {room:models[room][selected[room]] for room in d.ROOMS if key in ("duo",room.lower())}


def panel(split):
    identity,_,_,_,_,selected = design(split)
    doc = load(d.OUT/(split+".json"))
    return doc,p.validate(doc,identity,split,selected)


if __name__=="__main__":
    cli = d.parser(__doc__)
    cli.add_argument("action",choices=("qa","dev","test","register-dev","register-test","verify-dev","verify-test"))
    arg = cli.parse_args()
    if "-" in arg.action:
        operation,split = arg.action.split("-")
        if operation=="register":
            identity,_,_,_,_,selected = design(split,True)
            print("Frozen",split,identity,selected)
        else:
            doc,rows = panel(split)
            print("PASS",split,len(rows),"groups",d.SIZES[split],"seeds",doc["selected"],doc["digest"])
    else:
        from act_duel_run import evaluate
        evaluate(arg)
