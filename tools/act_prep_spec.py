"""Public protocol of a separate pre-boss menu ablation. Pure standard library."""
from pathlib import Path
from collections import Counter
import math
import struct
from act_base import ROOT,TOOL,ROUTE,require,digest,normalized,atomic,load,now,token
from act_plan import STREAMS,MAX_SCOUT,BANK,EPOCHS,GROUPS
from act_proof import RELEASE,native_check,valid_hash,signature
from act_path import FILE
from act_continue import START,ROUNDS

WIDTH,ITEMS,BUCKETS = 39,5120,13
CAP,TEMP = 6.,1.18
REP,ROOT_RNG = 9921,2234819
N,PER,LANES = 96,8,4
SCOPES = {"ready-deck":("offer",),"ready-camp":("resources",),"ready-both":("offer","resources")}
DEST = RELEASE/"ready.json"
TRAIN = ROOT/"docs/evidence/acts-ready.json"
TEST = ROOT/"docs/evidence/acts-ready-test.json"


def indices(t):
    require(0<=t<N,"preparation schedule range")
    return [2752+i if i<256 else 7680+i-256 for i in range(t*PER,(t+1)*PER)]


def schedule_check():
    selected = [i for t in range(N) for i in indices(t)]
    used = (set(range(BANK+len(STREAMS)*EPOCHS["climb"]*GROUPS["climb"])) |
            set(range(3072,3072+MAX_SCOUT*len(STREAMS))) |
            set(range(START,START+ROUNDS["climb"]*GROUPS["climb"])))
    require(len(selected)==len(set(selected))==768 and set(selected).isdisjoint(used)
            and min(selected)>=0 and max(selected)<8192,"overlap with earlier training")
    return selected


def reserve(study,write=False):
    ids = schedule_check()
    cfg = dict(schema="acts-ready/1",parent=study["identity"],rep=REP,updates=N,sets=PER,lanes=LANES,
       start=ROOT_RNG,scopes={k:list(v) for k,v in SCOPES.items()},seeds=digest([token("train",i) for i in ids]),
       ranges=[[2752,3007],[7680,8191]],temperature=TEMP,cap=CAP,width=WIDTH,items=ITEMS,buckets=BUCKETS,
       purpose="After a pilot showed no first-act clears and no upgrades in the E-9901 arm, "
               "explore late preparation on a separate set of training seeds. No development labels in PPO.",
       method="Freeze long-E, including the shared combat, potion, reward and route policies. "
              "A zero-initialized extra scorer reranks Act 1 offer choices, camp and store options, "
              "and legal card choices at camp or store. Only rank inside the corresponding action family "
              "when selected by the parent. No change to other prompts, potion actions, or enemy turns. "
              "Each seed: one frozen reference and three sampled rollouts from RESET. "
              "Credit compares one sampled team's return against the mean of the other three. "
              "Clip-Higher PPO on all accepted sampled choices. Keep the last EMA only.",
       outcome="Half of fractional progress to floor 16, one point at the first boss, 0.8 times the observed "
               "fraction of enemy HP removed (one for wins, otherwise last complete visible pre-action "
               "reading), 2.5 for entry to Act 2, 0.25 each for up to two Act 2 wins, one for Act 3 and two "
               "for a full win. A missing pair of HP readings gets no partial credit. No seed is dropped.",
       controls="On the same locked panel use long-E alone, change offers only, change camp/store only, "
                "or apply both. Exploratory. Do not pool these results with the original study.",
       sources={p.name:normalized(p) for p in (Path(__file__),TOOL/"act_prep_model.py",TOOL/"act_prep_train.py",
                   TOOL/"act_prep.py",TOOL/"act_ppo.py",TOOL/"act_eval.py",TOOL/"act_continue.py",
                   TOOL/"act_path_eval.py",ROUTE/"pick_model.py",ROUTE.parent/"a0/visible.py")})
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(design=cfg,identity=digest(cfg),utc=now()))
    obj = load(TRAIN)
    require(obj["identity"]==digest(cfg) and obj["design"]==cfg,"changed preparation study")
    return obj


def initial():
    return digest(dict(card=[0.]*ITEMS,weights=[[0.]*WIDTH for _ in range(BUCKETS)]))


def validate_weights(d):
    p = d["params"]
    require(set(d)=={"model","params"} and set(p)=={"card","weights"} and len(p["card"])==ITEMS and
            p["card"][0]==0 and len(p["weights"])==BUCKETS and all(len(a)==WIDTH for a in p["weights"])
            and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<100
                    for a in [p["card"],*p["weights"]] for x in a) and d["model"]==digest(p),
            "bad preparation model")
    for v in (p["card"],*p["weights"]):
        fmt = f"<{len(v)}f"
        require(list(struct.unpack(fmt,struct.pack(fmt,*v)))==v,"lossy preparation weights")
    return d["model"]


def parent_id(w):
    return digest(dict(frozen=signature(w),map=load(FILE)["identity"]))


def check(data,reg,w):
    require(set(data)=={"study","parent","actor","curve","proof","totals","seconds"} and
            data["study"]==reg["identity"] and data["parent"]==parent_id(w) and len(data["curve"])==N
            and len(data["proof"])==N and math.isfinite(data["seconds"]) and data["seconds"]>0,"preparation evidence")
    current,totals = initial(),Counter()
    for t,(p,line) in enumerate(zip(data["proof"],data["curve"],strict=True)):
        g,ppo = line["games"],line["ppo"]
        require(line["epoch"]==t and g["teams"]==PER*LANES and g["control"]==PER and
                g["sample"]==PER*(LANES-1) and g["steps"]==p[1]["decisions"] and
                p[1]["teams"]==g["teams"] and len(p)==3 and valid_hash(p[2]) and
                g["offer"]+g["resources"]==g["seat0"]+g["seat1"]==ppo["actions"]>0 and
                ppo["before"]==current and valid_hash(ppo["after"]) and valid_hash(ppo["ema"]) and
                1<=ppo["passes"]<=5 and 0<=ppo["error"]<5.e-5 and ppo["grad"]>0 and
                all(math.isfinite(ppo[k]) for k in ("grad","kl","sd")) and ppo["after"]!=current
                and all(type(x)==int and x>=0 for x in g.values())
                and 0<=g["mixed"]<=PER and 0<=g["control_enter"]<=g["control_boss"]<=g["control"]
                and 0<=g["sample_enter"]<=g["sample_boss"]<=g["sample"],"preparation epoch")
        current = ppo["after"]
        totals.update(g)
    require(dict(totals)==data["totals"] and validate_weights(data["actor"])==ppo["ema"]!=initial()
            and all(totals[k]>0 for k in ("seat0","seat1","offer","resources")),"preparation coverage")
    native_check(data["proof"],PER*LANES*N,totals["steps"],N)
    return data["actor"]
