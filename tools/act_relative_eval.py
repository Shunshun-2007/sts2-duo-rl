"""Freeze the matched two-formula experiment before viewing the new holdout. Standard-library verifier."""
from math import isfinite
import act_relative as rel
import act_duel as u
import act_duel_bank as d
import act_duel_eval as e
import act_duel_protocol as p
from act_base import ROOT,TOOL,BATCH,require,digest,load,normalized

DEV = ROOT/"docs/evidence/acts-relative-dev.json"
TEST = ROOT/"docs/evidence/acts-relative-test.json"
EXTRA = tuple((d.PARENT,k,None) for k in rel.ARMS[1:])+((rel.ABS,rel.BOTH,None),)
EDGES = (*rel.EDGES,*EXTRA)


def choose(old,new,arm):
    room_scores = {}
    for doc,key in ((old,rel.ABS),(new,rel.BOTH)):
        version = p.chosen_key(arm,doc["selected"])
        room_scores[key] = p.merit(doc["groups"][version]["rows"],arm)
    return rel.BOTH if room_scores[rel.BOTH]>room_scores[rel.ABS] else rel.ABS


def selection(old,new):
    require(old["groups"][d.PARENT]["rows"]==new["groups"][d.PARENT]["rows"],"different dev baseline")
    relative = tuple(room for room in d.ROOMS if choose(old,new,room)==rel.BOTH)
    winner = next(k for k in rel.ARMS[1:] if rel.SPLIT[k]==relative)
    return {rel.ABS:old["selected"],rel.BOTH:new["selected"],"winner":winner}


def policy(arm,models,chosen):
    require(arm in rel.ARMS,"unknown test policy")
    if arm==d.PARENT:
        return {},()
    modes = rel.SPLIT[arm]
    result = {}
    for room in d.ROOMS:
        method = rel.BOTH if room in modes else rel.ABS
        stamp = chosen[method][room]
        result[room] = models[method][room][stamp]
    return result,modes


def design(split,write=False):
    require(split in ("dev","test"),"unknown evaluation")
    reg,assets,menu,nets,models = rel.trained()
    old,_ = e.panel("dev")
    sources = ("act_relative_eval","act_relative_run","act_duel_eval","act_duel_run","act_duel_protocol",
               "act_duel_stats","act_relative_stats","act_robust","act_stability")
    plan = dict(schema="relative-evaluation/1",registration=reg["identity"],original_dev=e.content(old),
                models={k:{room:{t:x["model"] for t,x in choices.items()} for room,choices in rooms.items()}
                        for k,rooms in models.items()},
                code={k:normalized(TOOL/(k+".py")) for k in sources},paired=digest(d.tokens("dev")),
                test=digest(rel.panel()),arms=list(rel.ARMS),contrasts=[list(t) for t in EDGES])
    identity = e.register(DEV,plan,write and split=="dev")
    chosen = None
    if split=="test":
        current = load(rel.OUT/"dev.json")
        p.validate(current,identity,"dev")
        chosen = selection(old,current)
        details = dict(parent=identity,dev=e.content(current),selected=chosen,test_count=rel.N,
                       deployments={k:{room:v["model"] for room,v in policy(k,models,chosen)[0].items()}
                                    for k in rel.ARMS},
                       comparisons=[list(v) for v in rel.primary(chosen["winner"])])
        identity = e.register(TEST,details,write)
    return identity,assets,menu,nets,models,chosen,old


def joint_fork(a,b,log1,log2,room):
    if room is None:
        # For the extra comparison with two active switches, locate the public room from the logs.
        j = next((i for i,(u,v) in enumerate(zip(a["moves"],b["moves"])) if u!=v),None)
        room = "Elite" if j is None else next((r[1] for r in log1 if r[0]==j),None)
        require(room in d.ROOMS,"off-scope joint change")
    return p.fork(a,b,log1,log2,room)


def check_difference(a,b,delta,room):
    if room is not None or delta is not None:
        key = room or delta[2]
        require(key in d.ROOMS,"unknown change")
        p.check_difference(a,b,delta,key)
    else:
        require(a==b,"changed outcomes without change in behavior")


def validate(doc,identity,chosen):
    require(set(doc)=={"id","split","selected","groups","edges","digest"} and
            doc["id"]==identity and doc["selected"]==chosen and doc["split"]=="test" and
            set(doc["groups"])==set(rel.ARMS) and set(doc["edges"])=={x+"|"+y for x,y,r in EDGES}
            and doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}),"unregistered comparison")
    groups = {}
    for k in rel.ARMS:
        v = doc["groups"][k]
        require(set(v)=={"rows","batches"} and len(v["rows"])==rel.N==len(v["batches"])*BATCH,"bad panel")
        groups[k] = v["rows"]
        for i,(r,seed) in enumerate(zip(v["rows"],rel.panel(),strict=True)):
            p.shape(r,i,seed)
        for j,(proof,t) in enumerate(v["batches"]):
            require(proof==d.c.clean([r["team"] for r in v["rows"][j*BATCH:(j+1)*BATCH]]) and
                    type(t) in (int,float) and isfinite(t) and t>0,"native totals or time mismatch")
    for x,y,room in EDGES:
        for a,b,delta in zip(groups[x],groups[y],doc["edges"][x+"|"+y],strict=True):
            check_difference(a,b,delta,room)
    p.check_square([doc["edges"][x+"|"+y] for x,y,_ in rel.EDGES])
    return groups


def panel(split):
    identity,_,_,_,_,chosen,old = design(split)
    doc = load(rel.OUT/(split+".json"))
    if split=="test":
        groups = validate(doc,identity,chosen)
    else:
        groups = p.validate(doc,identity,split)
        selection(old,doc)
    return doc,groups,old


if __name__=="__main__":
    cli = d.parser(__doc__)
    cli.add_argument("action",choices=("dev","test","register-dev","register-test","verify-dev","verify-test"))
    a = cli.parse_args()
    if a.action.startswith("register-"):
        key = a.action.split("-")[1]
        identity,_,_,_,_,chosen,_ = design(key,True)
        print("Frozen",key,identity,chosen)
    elif a.action.startswith("verify-"):
        doc,groups,_ = panel(a.action.split("-")[1])
        print("PASS",doc["split"],len(groups),"groups",doc["selected"],doc["digest"])
    else:
        from act_relative_run import evaluate
        evaluate(a)
