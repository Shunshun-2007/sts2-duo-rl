"""Two matched combat ablations on the frozen ready-deck reward policy."""
from pathlib import Path
import argparse
import math
from act_base import ROOT,TOOL,BATCH,load,now,require,atomic,normalized,digest,token,headroom,bind
from act_plan import training,STREAMS,SCOUT,scout_ids,GROUPS,LANES
from act_proof import RELEASE,valid_hash,native_check,check_curve
from act_continue import reserve as continued,ROUNDS,REP,RANDOM
from act_prep import weights,publish as menu,model as preparation,seal as menu_test
from act_prep_spec import reserve as prep,schedule_check
from act_focus import fresh
from act_eval import controller,result,design
from act_path_eval import PathAgent
from act_scores import aligned
from act_exposure import collect,analyze

KEYS = ("deck-B","deck-E")
REF = "ready-deck"
GOALS = ("boss","early")
FIRST,COUNT = 4224,768
TRAIN = ROOT/"docs/evidence/acts-adapt.json"
TEST = ROOT/"docs/evidence/acts-adapt-test.json"
PUBLIC = RELEASE/"adapt"


def allocation(lock):
    scout = load(RELEASE/str(STREAMS[1])/"scout/summary.json")
    require(scout["study"]==lock["identity"] and scout["rep"]==STREAMS[1] and scout["games"]["teams"]==SCOUT,
            "second stream has already used these seeds")
    native_check(scout["proof"],SCOUT,scout["games"]["steps"],SCOUT//BATCH)
    require(COUNT%BATCH==0 and FIRST==scout_ids(STREAMS[1],SCOUT//BATCH)[0] and
            FIRST+COUNT<=scout_ids(STREAMS[2],0)[0] and FIRST>fresh(lock)["last"] and
            set(range(FIRST,FIRST+COUNT)).isdisjoint(schedule_check()),"overlapping pool")
    return dict(offset=FIRST,count=COUNT,scout=digest(scout),
                seeds=digest([token("train",i) for i in range(FIRST,FIRST+COUNT)]))


def reserve(lock,reg,ready,write=False):
    x = menu(lock,reg,ready)
    w = weights(lock,reg)
    names = ("adapt","adapt_train","continue","continue_train","train","roll","model","path_eval",
             "visible_train","ppo","credit","prep_model","prep","eval","proof","host","exposure","scores",
             "base","focus","prep_spec","path","controller","merged")
    cfg = dict(schema="acts-adapt/1",parent=ready["identity"],reference=preparation(w,x,REF),arms=list(KEYS),
        source=allocation(lock),rounds={k:ROUNDS[k] for k in GOALS},replica=REP,rng=RANDOM,
        rationale="The development deck swap improved Act 2 entry. Do combat specialists trained on "
                  "actual openings produced by that fixed reward policy improve it further?",
        bank="Use only the 768 new training seeds. First run ready-deck greedily from RESET. Use all "
             "natural first boss openings, wins and defeats, one per seed. Train the boss head starting "
             "from long-E's boss EMA. Replay the same full training seeds with only the new boss head. "
             "Verify exact prefixes, including the boss opening, and equality outside exposure. Use only "
             "the resulting first Act 2 openings to retrain the first two battles from the old early EMA.",
        update="No changes to the potion, route or card weights. Use the existing continuation sampler, "
               "same PPO, random stream, CRN groups and final EMA. Four seeds x three lanes for 128 "
               "boss updates, three seeds x four lanes for 64 early updates. Repair missing HP in "
               "first-boss credit as in visible-B. No intervention on early credit. All prefixes "
               "are replayed from RESET. No seed replacements or selection of best checkpoints.",
        comparison="One extra training stream, not a replica. Compare deck-B vs ready-deck on Act 2 "
                   "entry and deck-E vs deck-B on winning both early fights. Same full holdout panel.",
        sources={k:normalized(TOOL/("act_"+k+".py")) for k in names})
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(design=cfg,identity=digest(cfg),utc=now()))
    obj = load(TRAIN)
    require(obj["design"]==cfg and obj["identity"]==digest(cfg),"changed deck adaptation protocol")
    return obj


def variant(w,nets,key):
    require(key in KEYS,"unknown adapted arm")
    heads = dict(w["heads"],boss=nets["boss"])
    if key==KEYS[1]:
        heads["early"] = nets["early"]
    return dict(w,heads=heads)


def anchor(r,goal):
    require(goal in GOALS,"unknown target")
    for j,f in enumerate(r["fights"]):
        if ((goal=="boss" and f["act"]==1 and f["room"]=="Boss")
                or (goal=="early" and f["act"]==2)):
            return [r["starts"][j]["prefix"],f["step"],digest(r["starts"][j])]
    return []


def summarize(r):
    return [r["index"],r["trace"],r["steps"],anchor(r,"boss"),anchor(r,"early"),
            int(r["highest_act"]>=2),int(r["highest_act"]>=3),int(r["result"]=="win")]


def matched(rows,old):
    require(len(rows)==len(old),"sample denominator")
    for a,b in zip(rows,old,strict=True):
        require(a[0]==b[0] and a[3]==b[3] and (a[3] or a==b),"changed before the boss")


def check_bank(data,study,w,actor,goal,previous=None):
    rows = data["rows"]
    require(set(data)=={"study","goal","controller","rows","seconds","proof"} and
            data["study"]==study["identity"] and data["goal"]==goal and goal in GOALS and
            data["controller"]==preparation(w,actor,REF) and len(rows)==COUNT and
            len(data["seconds"])==COUNT//BATCH and all(math.isfinite(t) and t>0 for t in data["seconds"]),
            "bank or actor mismatch")
    for j,(i,trace,steps,b,e,passed,third,won) in enumerate(rows,FIRST):
        require(type(i) is int and i==j and valid_hash(trace) and type(steps) is int and steps>0 and
                all(type(v) is int and v in (0,1) for v in (passed,third,won)) and
                won<=third<=passed<=int(bool(b)) and bool(e)<=passed,"bank identity or progression")
        for s in (b,e):
            require(s==[] or (isinstance(s,list) and len(s)==3 and valid_hash(s[0]) and valid_hash(s[2])
                    and type(s[1]) is int and 0<s[1]<steps),"opening evidence")
        require(not e or e[1]>b[1],"second act before boss")
    native_check(data["proof"],COUNT,sum(x[2] for x in rows),COUNT//BATCH)
    for j,(stamp,counters) in enumerate(data["proof"]):
        block = rows[j*BATCH:(j+1)*BATCH]
        require(stamp==digest(block) and counters["decisions"]==sum(r[2] for r in block) and
                counters["teams"]==BATCH and counters["wins"]==sum(r[-1] for r in block),"native counts")
    if goal=="early":
        require(previous is not None,"no first bank")
        matched(rows,previous["rows"])
    col = 3+GOALS.index(goal)
    return {x[0]:(x[col][0],x[1],x[col][1]) for x in rows if x[col]}


def verify(study,w,x,nets,goal,d,data,groups,prior):
    parent = w if goal=="boss" else variant(w,nets,KEYS[0])
    pool = check_bank(data,study,parent,x,goal,prior)
    require(len(pool)==d["starts"]==d["size"]>=GROUPS[goal] and
            digest([[i,[list(t)]] for i,t in sorted(pool.items())])==d["pool"],"training opening set")
    initial = w["heads"][goal]["model"]
    actor = check_curve(d,goal,REP,study,initial,rounds=ROUNDS[goal])
    stats = analyze(groups,d)
    require(all(i in pool and prefix==pool[i][0] for i,prefix,_,_ in groups["groups"]),
            "learner used a different opening")
    if goal=="boss":
        count = 0
        for t,line in enumerate(d["curve"]):
            ids = {v[0] for v in groups["groups"][t*GROUPS[goal]:(t+1)*GROUPS[goal]]}
            fixes = line["ppo"]["unreadable"]
            require(len({(i,k) for i,k,n,c in fixes})==len(fixes) and
                    all(i in ids and k in range(LANES[goal]) and n>0 and c in (0,1) for i,k,n,c in fixes)
                    and sum(v[2] for v in fixes)<=line["games"]["target_steps"],"credit correction")
            count += sum(v[2] for v in fixes)
        stats["unreadable"] = count
    return actor,stats


def publish(study,w,x,out=None):
    nets,prior = {},None
    for goal in GOALS:
        src = out/"adapt"/"learn" if out else PUBLIC
        bank = load(src/("bank-"+goal+".json"))
        d = load(src/goal/"final.json")
        groups = collect(src/goal,d) if out else load(src/goal/"exposure.json")
        actor,stats = verify(study,w,x,nets,goal,d,bank,groups,prior)
        nets[goal] = actor
        prior = bank
        for name,a in (("bank-"+goal,bank),(goal+"/final",d),(goal+"/exposure",groups),(goal+"/summary",stats)):
            path = PUBLIC/(name+".json")
            if out and not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                atomic(path,a)
            require(load(path)==a,"different adaptation evidence")
    return nets


def spec(lock,study,w,x,nets,split,n,previous=None):
    arms = {k:preparation(variant(w,nets,k),x,REF) for k in KEYS}
    d = design(lock,split,n,arms)
    d.update(schema="acts-adapt-eval/1",training=study["identity"],main=previous,
        primary="Exploratory paired change in Act 2 entry from ready-deck to deck-B, and winning both "
                "early battles from deck-B to deck-E. No checkpoint selection.",
        controls="Hold deck, route, general combat, potions, shop and rest fixed. Verify equal target "
                 "prefixes and identical trajectories if unexposed. No search.",
        analysis="Full common panel of distinct team seeds. Also report matched conditional comparisons. "
                 "Wilson intervals and 5000 seed bootstrap replicates. No multiple-test correction.")
    return d


def seal(lock,reg,ready,study,write=False):
    parent = menu_test(lock,reg,ready)
    w,x = weights(lock,reg),menu(lock,reg,ready)
    d = spec(lock,study,w,x,publish(study,w,x),"test",parent["design"]["teams"],parent["identity"])
    require(d["seeds"]==parent["design"]["seeds"] and
            preparation(w,x,REF)==parent["design"]["models"][REF],"reference changed")
    if write and not TEST.exists():
        atomic(TEST,dict(design=d,identity=digest(d),utc=now()))
    obj = load(TEST)
    require(obj["design"]==d and obj["identity"]==digest(d),"adaptation test drift")
    return obj


def run(a):
    lock,bank = training()
    reg,route = continued(lock,bank)
    ready = prep(reg)
    study = reserve(lock,reg,ready,a.phase=="reserve")
    if a.phase=="reserve":
        print("RESERVED",study["identity"])
        return
    w,x = weights(lock,reg),menu(lock,reg,ready)
    if a.phase in ("export","verify"):
        nets = publish(study,w,x,a.out if a.phase=="export" else None)
        print("VERIFIED",{k:d["model"] for k,d in nets.items()})
        return
    if a.phase=="seal":
        print("LOCKED",seal(lock,reg,ready,study,True)["identity"])
        return
    bind(a.out,bank)
    headroom(a.out)
    from checks import checksum
    from act_merged import Fused
    from act_prep_model import Prepared
    base = None if a.audit else Fused(a.parent,bank)
    def deploy(v):
        return Prepared(PathAgent(controller(base,v),route,3),x,REF,a.out) if base else None
    with checksum(a.native):
        if a.phase=="train":
            from act_adapt_train import train
            train(a.out,study,w,x,base,route,deploy,a.until)
            return
        nets = publish(study,w,x)
        if a.phase=="test":
            registered = seal(lock,reg,ready,study)
        else:
            d = spec(lock,study,w,x,nets,"dev",128)
            registered = dict(identity=digest(d),design=d)
        require(not a.size or registered["design"]["teams"]==a.size,"panel size")
        runs = [result(a.out/"adapt",registered,k,deploy(variant(w,nets,k))) for k in KEYS]
        aligned(*runs,"early")
    if base:
        base.fixed()
    print("PASS paired",a.phase,KEYS)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("reserve","train","verify","export","dev","seal","test"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--size",type=int,default=0)
    p.add_argument("--audit",action="store_true")
    run(p.parse_args())
