"""Targeted self-imitation on verified fatal encounters, followed by a paired evaluation."""
import argparse
import math
from pathlib import Path
from act_base import ROOT,TOOL,MODE,load,atomic,digest,normalized,require,now,bind,headroom
from act_plan import training
from act_proof import RELEASE,signature,verify_delta,valid_hash,native_check
from act_eval import design as evaluation,controller,result
from act_path_eval import PathAgent
from act_continue import reserve as continued
from act_prep_spec import reserve as prep_study,DEST as PREP,check as check_prep,parent_id
from act_prep import weights,seal as earlier_test
from act_scores import aligned

GOALS = ("boss","early")
LIMIT = dict(boss=448,early=64)
TEMPS = (.55,.80,1.,1.20,1.35,1.60,2.,2.60)
KEEP,WIDTH = 2,4
REP,ROOT_RNG = 9931,4713987
EPOCHS,KL,CAP,REGULARIZE = 12,.06,2.,.20
ARMS = ("sil-B","sil-E","ready-sil-B","ready-sil-E")
DEST = RELEASE/"rescue"
TRAIN = ROOT/"docs/evidence/acts-rescue-v2.json"
TEST = ROOT/"docs/evidence/acts-rescue-test.json"


def reserve(ready,write=False):
    spec = dict(schema="acts-rescue/1",parent=ready["identity"],replica=REP,rng=ROOT_RNG,limits=LIMIT,
       temperatures=list(TEMPS),keep=KEEP,source_batch=WIDTH,epochs=EPOCHS,kl=KL,cap=CAP,regularizer=REGULARIZE,
       purpose="Supplement only. The pilot reached the boss but often died there. Try self-imitation "
               "from genuine failed training encounters. Never select a seed or checkpoint on the test panel.",
       sources="Choose only first-act boss deaths or deaths in Act 2 encounters one or two. Boss deaths "
               "come from the preparation training runs. Early deaths also include continuation and original "
               "early-specialist training. One eligible failure per phase and train seed by deterministic "
               "hash. Prioritize the closest half of first-boss attempts by last visible HP, then fill "
               "remaining slots uniformly by hash. Do not manufacture encounters or alter HP, cards or RNG.",
       collection="Eight independent seat-local Gumbel lanes per selected opening, in the order of the "
               "listed temperatures. Use frozen long-E. Force the exact accepted prefix from RESET. "
               "Require the full observation and action digest through the fatal opening, including all "
               "prior encounters. Sample only at eligible card decisions within that single fight. Finish "
               "the team game normally. Record every attempt. Only verified wins of the target may teach.",
       method="For each recovered seed, keep up to two wins chosen by hash of phase, index and lane. "
               "Share mass equally by seed, then winning episode, then decision. Use capped supervised "
               "negative log likelihood and a KL penalty to the original head at scale 1.35. Train once "
               "offline, no PPO ratios. Stop on the fixed KL limit, deploy the final EMA. If no successful "
               "examples exist the corresponding head remains unchanged. Never reuse a test trajectory.",
       comparisons="Swap only the boss head and then only the early head on each of long-E and ready-both. "
               "All four extra arms use the original paired test panel. No changes to any earlier arm.",
       files={p.name:normalized(p) for p in (Path(__file__),TOOL/"act_rescue_train.py",
              TOOL/"act_rescue_fit.py",TOOL/"act_roll.py",TOOL/"act_ppo.py",TOOL/"act_prep_model.py",
              TOOL/"act_controller.py",TOOL/"act_eval.py",TOOL/"act_prep.py")})
    from act_batch import revision
    revision("rescue",spec)
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(design=spec,identity=digest(spec),utc=now()))
    r = load(TRAIN)
    require(r["identity"]==digest(spec) and r["design"]==spec,"rescue design drift")
    return r


def verify(data,reg,w,goal):
    initial = verify_delta(w["heads"][goal])
    require(data["study"]==reg["identity"] and data["parent"]==parent_id(w) and data["goal"]==goal
            and data["initial"]==initial and valid_hash(data["pool"]) and 0<=data["sources"]<=LIMIT[goal]
            and data["available"]>=data["sources"]==min(data["available"],LIMIT[goal]),"rescue evidence")
    n = data["sources"]
    blocks = (n+WIDTH-1)//WIDTH
    t = data["totals"]
    native_check(data["proof"],n*len(TEMPS),t["steps"],blocks)
    require(t["teams"]==n*len(TEMPS) and all(type(x) is int and x>=0 for x in t.values())
            and t["prefix"]+t["eligible"]<=t["steps"] and t["eligible"]>=t["taught"]==t["seat0"]+t["seat1"]
            and t["wins"]<=t["teams"] and t["recovered"]<=n and t["recovered"]<=t["wins"]
            and t["groups"]<=t["recovered"] and t["groups"]<=t["kept"]<=min(t["groups"]*KEEP,t["wins"])
            and t["kept"]<=t["taught"] and data["seconds"]>=0 and data["fit_seconds"]>=0
            and math.isfinite(data["seconds"]) and math.isfinite(data["fit_seconds"])
            and bool(data["seconds"])==bool(n) and all(valid_hash(p[2]) for p in data["proof"]),
            "rescue coverage")
    for j,p in enumerate(data["proof"]):
        require(p[1]["teams"]==min(n-j*WIDTH,WIDTH)*len(TEMPS),"rescue group missing lanes")
    final = verify_delta(data["actor"])
    curve = data["curve"]
    require(len(curve)<=EPOCHS and bool(curve)==bool(t["taught"])==(final!=initial),"bad imitation update")
    last = initial
    for i,p in enumerate(curve):
        require(p["epoch"]==i and p["before"]==last and 0<p["grad"]<1.e6 and 0<=p["nll"]<1.e5 and
                -.00001<=p["kl"]<=KL and valid_hash(p["after"]) and valid_hash(p["ema"])
                and p["after"]!=last,"invalid imitation curve")
        last = p["after"]
    if curve:
        require(final==curve[-1]["ema"],"changed rescue EMA")
    return data["actor"]


def publish(reg,w,out=None):
    models = {}
    for goal in GOALS:
        dest = DEST/(goal+".json")
        if out:
            data = load(out/"rescue/learn"/goal/"final.json")
            verify(data,reg,w,goal)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():
                atomic(dest,data)
            require(data==load(dest),"rescue export mismatch")
        models[goal] = verify(load(dest),reg,w,goal)
    return models


def variant(w,models,key):
    require(key in ARMS,"unknown rescue arm")
    heads = dict(w["heads"],boss=models["boss"])
    if key.endswith("-E"):
        heads["early"] = models["early"]
    return dict(w,heads=heads)


def model(w,prep,models,key):
    return dict(parent=parent_id(w),heads=signature(variant(w,models,key)),
                menus=prep["model"] if key.startswith("ready-") else None)


def design(lock,reg,split,n,arms,parent=None):
    d = evaluation(lock,split,n,arms)
    d.update(schema="acts-rescue-eval/1",training=reg["identity"],main=parent,
        primary="Exploratory. New boss head vs long-E on Act 2 entry and vs ready-both with preparation. "
                "New early head vs the corresponding boss-only arm on both first two Act 2 victories.",
        controls="Check exact prefixes before the boss and Act 2 respectively. Require unchanged trajectories "
                 "when no target is encountered. Never pool the two backgrounds or count a duplicate seed.",
        analysis="Report all games, matched exposure denominators, paired changes and 5000 seed bootstrap "
                 "intervals. One training stream, no correction for secondary endpoints or model variance.")
    return d


def seal(lock,prior,ready,reg,write=False):
    parent = earlier_test(lock,prior,ready)
    w = weights(lock,prior)
    prep = check_prep(load(PREP),ready,w)
    models = publish(reg,w)
    values = {k:model(w,prep,models,k) for k in ARMS}
    d = design(lock,reg,"test",parent["design"]["teams"],values,parent["identity"])
    require(d["seeds"]==parent["design"]["seeds"],"different test seeds")
    if write and not TEST.exists():
        atomic(TEST,dict(design=d,identity=digest(d),utc=now()))
    study = load(TEST)
    require(study["design"]==d and study["identity"]==digest(d),"changed rescue test")
    return study


def run(a):
    lock,bank = training()
    prior,route = continued(lock,bank)
    ready = prep_study(prior)
    reg = reserve(ready,a.phase=="reserve")
    if a.phase=="reserve":
        print("RESERVED",reg["identity"])
        return
    w = weights(lock,prior)
    prep = check_prep(load(PREP),ready,w)
    if a.phase in ("verify","export"):
        nets = publish(reg,w,a.out if a.phase=="export" else None)
        print("RESCUE",{k:v["model"] for k,v in nets.items()})
        return
    if a.phase=="seal":
        print("LOCKED",seal(lock,prior,ready,reg,True)["identity"])
        return
    bind(a.out,bank)
    headroom(a.out)
    from act_merged import Fused
    from checks import checksum
    base = None if a.audit else Fused(a.parent,bank)
    with checksum(a.native):
        if a.phase=="train":
            from act_rescue_train import train
            train(a.out,reg,w,base,a.until)
            return
        from act_prep_model import Prepared
        test = seal(lock,prior,ready,reg) if a.phase=="test" else None
        n = test["design"]["teams"] if test else a.size or 128
        require(not a.size or a.size==n,"different test sizes")
        models = publish(reg,w)
        keys = a.keys or ARMS
        require(len(keys)==len(set(keys))>0 and set(keys)<=set(ARMS),"bad rescue keys")
        class Policy(PathAgent):
            def perceive(self,f,*args):
                if not f.step_id:
                    headroom(a.out)
                return super().perceive(f,*args)
        rows = {}
        for k in keys:
            candidate = model(w,prep,models,k)
            if test:
                require(test["design"]["models"][k]==candidate,"changed rescue policy")
                study = test
            else:
                d = design(lock,reg,"dev",n,{k:candidate})
                study = dict(design=d,identity=digest(d))
            pi = Policy(controller(base,variant(w,models,k)),route,3) if base else None
            if pi and k.startswith("ready-"):
                pi = Prepared(pi,prep,"ready-both",a.out)
            headroom(a.out)
            rows[k] = result(a.out/"rescue",study,k,pi)
        for b,e in (ARMS[:2],ARMS[2:]):
            if b in rows and e in rows:
                aligned(rows[b],rows[e],"early")
    print("PASS",a.phase,keys)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("reserve","train","verify","export","dev","seal","test"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--keys",nargs="+",choices=ARMS)
    p.add_argument("--size",type=int)
    run(p.parse_args())
