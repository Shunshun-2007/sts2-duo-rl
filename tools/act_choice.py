"""One frozen deck and combat configuration, and paired route/rest improvement on new seeds."""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import uuid

import act_base as b
import act_confirm as c
from act_base import ROOT,TOOL,ROUTE,BATCH,atomic,load,digest,require,normalized,now
from act_choice_fit import (SALT,SCOPES,WIDTH,SHRINK,CONTROL,TRAIN,ARMS,PAIRS,EXTRA,value,fit)
from act_choice_world import agent,trial,schedule,observe_pair,exposure,check_fork

NAME = "a10-silent-paired-choices-20261230-v1"
SIZES = dict(train=1536,dev=32,test=1024)
LOCK = ROOT/"docs/evidence/acts-choice-plan.json"
SEEDS = ROOT/"docs/evidence/acts-choice-seeds.json"
SEAL = ROOT/"docs/evidence/acts-choice-deployment.json"
ARTIFACTS = ROOT/"models/acts-v2/choices"
TARGET = ROOT/"docs/results-acts-choices"
LOCAL = "choices-v1"
FIT = ARTIFACTS/"final.json"


@lru_cache(None)
def partitions():
    panel = b.verify_panel(b.make_panel(NAME,**SIZES))
    parts = panel["partitions"]
    union = {s for v in parts.values() for s in v}
    require({k:len(v) for k,v in parts.items()}==SIZES and len(union)==sum(SIZES.values()) and
            all(n%BATCH==0 for n in SIZES.values()) and union.isdisjoint(
                (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds())),
            "duplicate or reserved paired starts")
    old = load(b.p.OLD/"revisit/registration.json")["plan"]
    prior = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
        b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),b.make_panel(old["fresh"],1,old["fresh_n"],1),
        load(b.EVID/"panel.json"),b.make_panel("duo-a0-scoped-20261228-01",1,1,192),
        b.make_panel("a0-silent-duo-guard-20261228-r1",1,1,192),b.make_panel(c.NAME,1,1,c.N)]
    prior.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    require(all(union.isdisjoint(s for g in p["partitions"].values() for s in g) for p in prior),
            "previous study overlap")
    return parts


def design():
    prior,assets = c.study()
    _,_,menu,policies = assets
    provenance = c.sources()
    provenance.update({p.name:normalized(p) for p in (Path(__file__),TOOL/"act_choice_fit.py",
        TOOL/"act_choice_world.py",TOOL/"act_path.py",ROUTE.parent/"two/menu.py",ROUTE.parent/"a0/visible.py")})
    d = dict(schema="acts-paired-preparation/1",namespace=NAME,sizes=SIZES,batch=BATCH,
        seeds=digest(partitions()),previous=prior["identity"],mode=c.MODE,ascension=10,seats=b.PLAN["seats"],
        sources=provenance,control=prior["design"]["models"]["deck-E"],
        joined=c.preparation(policies["deck-E"],menu,"ready-both"),
        training=list(TRAIN),models={k:list(v) for k,v in ARMS.items()},dimensions=WIDTH,penalty=SHRINK,salt=SALT,
        change="After reading the initial 640 cases, combine the trained resource menu with deck-E. "
        "Per fresh training seed, replay its frozen joined policy and change one agreed team route vote or "
        "one seat's heal versus smith action in separate runs. Sample from its observed opportunities "
        "without reading wins. Always keep the original outcome if no opportunity. No online search.",
        response="entered + 0.16*reached_boss + 0.08*min(floor,16)/16 + 0.10*both_early. "
        "Ridge on paired intervention minus control, intercept penalty 1. No later choice of checkpoint.",
        endpoints=[list(x) for x in PAIRS],checks=[list(x) for x in EXTRA],
        analysis="Separate standard A10 team panel. All four primary comparisons measure entry to Act 2 "
        "from reset. Two-sided exact McNemar with Holm across four tests. Positive change and adjusted p<0.05 "
        "required for evidence of improvement. 5000 paired bootstrap resamples using 117923 for marginal "
        "95% intervals. Wilson 95% per arm. Other diagnostics descriptive. No pooling with earlier studies.")
    return d,assets


def written(path,doc,write):
    if write and not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        atomic(path,doc)
    require(load(path)==doc,"mismatched "+path.name)


def study(write=False):
    d,assets = design()
    written(SEEDS,partitions(),write)
    if write and not LOCK.exists():
        atomic(LOCK,dict(design=d,identity=digest(d),utc=now()))
    reg = load(LOCK)
    require(reg["design"]==d and reg["identity"]==digest(d),"training and test plan changed")
    return reg["identity"],assets


def file(split):
    return ARTIFACTS/"train.json" if split=="train" else TARGET/(split+".json")


def compare_fork(row,g,h,k):
    if g["trace"]==h["trace"]:
        require(row is None and g==h,"unexpected change to identical trajectory")
        return
    permitted = {"route":("route",),"rest":("rest",),"resources":("shop","cards","rest"),
                 "either":SCOPES}
    require(type(row) is list and len(row)==3 and row[2] in permitted[k] and
            type(row[0]) is int and 0<=row[0]<min(g["steps"],h["steps"]) and
            type(row[1]) is int and row[1] in (0,1),"first change outside scope")


def validate(data,identity,split):
    train = split=="train"
    keys = TRAIN if train else tuple(ARMS)
    starts = partitions()[split]
    n = len(starts)
    require(set(data)=={"id","split","groups","events","exposure","digest"} and
            len(starts)==SIZES[split] and
            data["id"]==identity and data["split"]==split and
            data["digest"]==digest({k:v for k,v in data.items() if k!="digest"}) and
            set(data["groups"])==set(keys) and set(data["exposure"])==set(keys),"invalid paired artifact")
    groups = {}
    for k in keys:
        v = data["groups"][k]
        groups[k] = v["rows"]
        require(set(v)=={"rows","seconds","native"} and len(v["rows"])==n and
                len(v["seconds"])==len(v["native"])==n//BATCH and
                len(data["exposure"][k])==n,"incorrect number of paired starts")
        for i,(r,s,x) in enumerate(zip(v["rows"],starts,data["exposure"][k],strict=True)):
            c.shape(r,i,s)
            require(len(x)==3 and all(type(j) is int and j>=0 for j in x)
                    and x[1]+x[2]<=x[0]<=r["steps"],"wrong camp counts")
        for j,(time,native) in enumerate(zip(v["seconds"],v["native"],strict=True)):
            require(type(time) in (int,float) and math.isfinite(time) and time>0 and
                    native==c.clean(v["rows"][BATCH*j:BATCH*(j+1)]),"native totals")
    events = data["events"]
    if train:
        require(set(events)==set(SCOPES),"wrong training comparisons")
        for k in SCOPES:
            for left,right,e in zip(groups[CONTROL],groups["probe-"+k],events[k],strict=True):
                if e is None:
                    require(left==right,"changed outcome without an intervention")
                else:
                    require(set(e)=={"step","floor","seat","x"} and type(e["floor"]) is int and
                            1<=e["floor"]<=min(left["floor"],right["floor"],16) and
                            len(e["x"])==WIDTH[k] and abs(e["x"][0])==1 and
                            all(type(y) in (float,int) and math.isfinite(y) and abs(y)<32 for y in e["x"]) and
                            (k=="rest" or e["x"][0]==1) and left["trace"]!=right["trace"],
                            "invalid training exposure")
                    compare_fork([e["step"],e["seat"],k],left,right,k)
    else:
        require(set(events)=={a+"_"+b for a,b,_ in PAIRS+EXTRA},"missing evaluation comparisons")
        for x,y,scope in PAIRS+EXTRA:
            for g,h,e in zip(groups[x],groups[y],events[x+"_"+y],strict=True):
                compare_fork(e,g,h,scope)
    return groups


def learn(data,identity):
    groups = validate(data,identity,"train")
    weights = {}
    used = {}
    for scope in SCOPES:
        pairs = zip(groups[CONTROL],groups["probe-"+scope],data["events"][scope],strict=True)
        examples = [(e["x"],value(v)-value(u)) for u,v,e in pairs if e is not None]
        weights[scope] = fit(examples,scope)
        used[scope] = len(examples)
    return dict(plan=identity,source=data["digest"],n=used,weights=weights,model=digest(weights))


def deploy(identity,write=False):
    model = learn(load(file("train")),identity)
    written(FIT,model,write)
    d = dict(plan=identity,training=model["source"],model=model["model"],
             settings={k:{s:digest(model["weights"][s]) for s in scopes} for k,scopes in ARMS.items()})
    if write and not SEAL.exists():
        atomic(SEAL,dict(design=d,identity=digest(d),utc=now()))
    seal = load(SEAL)
    require(seal["design"]==d and seal["identity"]==digest(d),"deployment changed")
    return seal["identity"],model["weights"]



def empty(ref,split,keys,train):
    labels = SCOPES if train else [x+"_"+y for x,y,_ in PAIRS+EXTRA]
    return dict(id=ref,split=split,groups={k:dict(rows=[],native=[],seconds=[]) for k in keys},
                events={k:[] for k in labels},exposure={k:[] for k in keys})


def append(data,pack,plans,train):
    for k,(raw,rows,logs,native,seconds) in pack.items():
        v = data["groups"][k]
        v["rows"].extend(rows)
        v["seconds"].append(seconds)
        v["native"].append(native)
        data["exposure"][k].extend(exposure(r) for r in raw)
        if not train:
            for events in logs:
                for e in events:
                    require(e["scope"] in ARMS[k],"different active intervention")
    if train:
        for scope in SCOPES:
            raw,_,logs,_,_ = pack["probe-"+scope]
            for r,u,p,e in zip(pack[CONTROL][0],raw,plans[scope],logs,strict=True):
                data["events"][scope].append(observe_pair(r,u,scope,p,e))
    else:
        for x,y,scope in PAIRS+EXTRA:
            for r,t in zip(pack[x][0],pack[y][0],strict=True):
                data["events"][x+"_"+y].append(check_fork(r,t,scope))


def run(a):
    from checks import checksum
    from act_merged import Fused
    qa = a.action=="qa"
    train = a.action in ("qa","train")
    if qa:
        d,assets = design()
        identity = "qa-"+digest(d)
        root = a.out/(LOCAL+"-qa-"+uuid.uuid4().hex[:10])
        split,tokens = "qa",b.QA_SEEDS[:4]
        require(len(tokens)==4 and not a.audit and not a.until,"unscored QA length")
    else:
        identity,assets = study()
        root = a.out/LOCAL
        split = a.action
        tokens = partitions()[split]
    model = None
    if not train:
        identity,model = deploy(identity)
    keys = TRAIN if train else tuple(ARMS)
    b.bind(a.out,assets[0])
    b.headroom(a.out)
    b.bind(root/split,dict(id=identity,arms=list(keys),split=split))
    size = a.until or len(tokens)
    require(qa or 0<size<=len(tokens) and size%BATCH==0,"only whole, contiguous batches")
    base = None if a.audit else Fused(a.parent,assets[0])
    data = empty(identity,split,keys,train)
    def play(k,plans=None):
        b.headroom(a.out)
        b.headroom(root)
        pi = agent(base,assets,k,a.out,model,plans,train) if base else None
        return trial(root/split/k,k,identity,offset,chunk,split,pi)

    with checksum(a.native):
        for offset in range(0,size,BATCH):
            chunk = tokens[offset:offset+BATCH]
            pack,plans = {},{}
            for k in keys:
                probe = None
                if train and k!=CONTROL:
                    scope = k.split("-")[1]
                    plans[scope] = probe = schedule(pack[CONTROL],scope)
                pack[k] = play(k,probe)
            append(data,pack,plans,train)
            del pack,plans
            print(now()[11:19],split,"matched",len(data["groups"][CONTROL]["rows"]),"/",len(tokens),
                  "exposures",[sum(bool(x) for x in u) for u in data["events"].values()],flush=True)
        if qa:
            # Artificial zero controls on QA only. Every rollout must agree with the original joined actor.
            train = False
            model = {s:[0.]*WIDTH[s] for s in SCOPES}
            pack = {k:play(k) for k in ARMS if k!=CONTROL}
            pack[CONTROL] = trial(root/split/CONTROL,CONTROL,identity,offset,chunk,split,None)
            # The training reference had no interventions. Its log was for opportunity collection only.
            pack[CONTROL] = (*pack[CONTROL][:2],[[] for _ in chunk],*pack[CONTROL][3:])
            test = empty(identity,split,ARMS,False)
            append(test,pack,{},False)
            require(all(test["groups"][k]["rows"]==data["groups"][CONTROL]["rows"]
                        for k in ARMS if k!="deck-E"),"zero-weight deployment changed actions")
            for k in SCOPES:
                require(any(data["events"][k]),"no QA choices of type "+k)
            print("PASS independent QA, paired branches and equivalent zero heads",
                  sum(sum(x["steps"] for x in g["rows"]) for g in data["groups"].values())+
                  sum(sum(x["steps"] for x in g["rows"]) for k,g in test["groups"].items() if k!=CONTROL),
                  "accepted actions")
    if base:
        from act_model import torch
        base.fixed()
        require(not torch.cuda.is_initialized(),"unexpected CUDA initialization")
        print("CPU inference, PyTorch CUDA uninitialized",flush=True)
    if not qa and size==len(tokens):
        data["digest"] = digest(data)
        validate(data,identity,split)
        written(root/split/"verified.json",data,True)
    print("PASS",split,size,"x",len(keys),"original starts, replay and scope checks")


def export(a):
    identity,_ = study()
    split = a.export
    if split!="train":
        identity,_ = deploy(identity)
    data = load(a.out/LOCAL/split/"verified.json")
    validate(data,identity,split)
    written(file(split),data,True)
    if split=="train":
        key,_ = deploy(identity,True)
        print("Frozen",key,load(FIT)["n"])
    print("PASS",split,data["digest"])


def main(a):
    if a.action=="export":
        require(a.export in SIZES,"choose exported split")
        export(a)
    elif a.action in ("register","verify","model","check"):
        identity,_ = study(a.action=="register")
        print("Locked choices",identity)
        if a.action in ("model","check"):
            identity,_ = deploy(identity)
            print("Reconstructed training",identity,load(FIT)["n"])
        if a.action=="check":
            for split in ("dev","test"):
                validate(load(file(split)),identity,split)
                print("PASS paired choices",split,SIZES[split])
    else:
        run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","verify","qa","train","export","model","dev","test","check"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--export",choices=tuple(SIZES))
    p.add_argument("--audit",action="store_true")
    main(p.parse_args())
