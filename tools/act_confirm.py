"""Independent replication of the two fixed combat replacements. No training or checkpoint choices."""
import argparse

from functools import lru_cache
from math import isfinite
from pathlib import Path
from time import perf_counter
import re
import uuid

import act_base as b
from act_base import (ROOT,TOOL,ROUTE,MODE,BATCH,require,digest,normalized,atomic,load,now,
                      make_panel,headroom,agreement,read_rows,write_rows)
from act_adapt import (training,continued,prep,reserve,seal,weights,menu,publish,variant,preparation,
                       controller,PathAgent,REF,KEYS)
from act_scores import score,clean,aligned,INTS,TEXT,BITS,KINDS,contrast
from act_report import rate
from act_audit import first,ACTORS
from act_stability import exact
from act_robust import holm
from stock_scoring import verify_native

NAME = "a10-duo-acts-confirmation-20261230-01"
N = 2048
KEYS3 = (REF,*KEYS)
PAIRS = ((REF,"deck-B","boss","enter"),("deck-B","deck-E","early","both2"))
REG = ROOT/"docs/evidence/acts-confirmation.json"
PANEL = ROOT/"docs/evidence/acts-confirmation-seeds.json"
TARGET = ROOT/"docs/results-acts-confirm"
LOCAL = "confirmation-v1"
FORMAL = "test"


@lru_cache(None)
def fresh():
    # The panel generator requires all three partitions. The two placeholders are never used.
    t = make_panel(NAME,1,1,N)
    seeds = t["partitions"][FORMAL]
    union = {v for group in t["partitions"].values() for v in group}
    require(len(union)==N+2 and N%BATCH==0 and union.isdisjoint(
            (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds())),"reserved game")
    prev = load(b.p.OLD/"revisit/registration.json")["plan"]
    past = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
            b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),make_panel(prev["fresh"],1,prev["fresh_n"],1),
            load(b.EVID/"panel.json"),make_panel("duo-a0-scoped-20261228-01",1,1,192),
            make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    past.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    require(all(union.isdisjoint(s for g in p["partitions"].values() for s in g) for p in past),
            "seed overlaps a previous experiment")
    return tuple(seeds)


def sources():
    files = [Path(__file__),ROUTE.parent/"a0/metrics0.py",ROUTE/"venue.py",ROUTE/"stock_scoring.py"]
    files.extend(TOOL/(s+".py") for s in ("act_adapt","act_audit","act_base","act_controller",
                 "act_eval","act_host","act_merged","act_model","act_path","act_path_eval","act_prep_model",
                 "act_report","act_robust","act_scores","act_stability"))
    return {p.name:normalized(p) for p in files}


def design():
    lock,bank = training()
    reg,route = continued(lock,bank)
    ready = prep(reg)
    study = reserve(lock,reg,ready)
    prior = seal(lock,reg,ready,study)
    w,x = weights(lock,reg),menu(lock,reg,ready)
    nets = publish(study,w,x)
    policies = {REF:w,**{k:variant(w,nets,k) for k in KEYS}}
    names = {k:preparation(v,x,REF) for k,v in policies.items()}
    prev = {}
    for k in KEYS3:
        doc = load(ACTORS[k][1]/"scores"/(k+".json"))
        require(doc["key"]==k and doc["digest"]==digest({u:v for u,v in doc.items() if u!="digest"})
                and len(doc["rows"])==640 and [r["seed"] for r in doc["rows"]]==b.seeds()["partitions"]["test"]
                and doc["id"]==(prior["design"]["main"] if k==REF else prior["identity"]),"wrong original scores")
        prev[k] = doc["digest"]
    require(all(names[k]==prior["design"]["models"][k] for k in KEYS),"frozen weights changed")
    d = dict(schema="offline-a10-confirmation/1",namespace=NAME,split=FORMAL,n=N,batch=BATCH,
             seeds=digest(list(fresh())),mode=MODE,ascension=10,seats=b.PLAN["seats"],
             models=names,prior=prior["identity"],source_scores=prev,sources=sources(),
             design="Independent, fixed-model confirmation after examining the original 640 matched starts. "
                    "No training and no pooling. All three original policies, one greedy full game per start. "
                    "Native RESET and alternating initial priority by index. No search, edited state, retry or cap. "
                    "Interrupted batches are retained and re-run with exactly the same indices.",
             endpoints=[dict(a=a,b=c,scope=s,metric=k) for a,c,s,k in PAIRS],
             analysis="Two paired, two-sided exact McNemar tests with Holm adjustment at 0.05 on 2048 distinct "
                      "team starts. Positive paired difference and adjusted p below .05 required for evidence "
                      "of improvement. Each change also gets a marginal 95% paired percentile interval, "
                      "5000 resamples, seed 117923. Wilson 95% for single rates. Report exposed denominators, "
                      "first-victory and consecutive-victory counts separately. Same opening required up to "
                      "the specified battle. All other stats are descriptive. Never compare selected winners.")
    return d,(bank,route,x,policies)


def study(write=False):
    d,assets = design()
    panel = list(fresh())
    if write and not PANEL.exists():
        atomic(PANEL,panel)
    require(load(PANEL)==panel,"confirmation seeds changed")
    if write and not REG.exists():
        atomic(REG,dict(design=d,identity=digest(d),utc=now()))
    t = load(REG)
    require(t["design"]==d and t["identity"]==digest(d),"changed confirmation study")
    return t,assets


def game(r,i,seed,split):
    b.check(r)
    require((r["index"],r["seed"],r["priority"],r["method"],r["split"],r["mode"],r["ascension"])==
            (i,seed,i%2,"greedy",split,MODE,10) and r["characters"]==b.PLAN["seats"] and
            r["result"] in ("win","loss") and r["accepted"]==r["steps"]==len(r["moves"])==len(r["latency_us"])
            and not any(r[k] for k in ("retry","replica","prefix_actions","worker","age","lane","version"))
            and len(r["starts"])==len(r["fights"]) and
            all(x["step"]==f["step"] and len(x["prefix"])==64 for x,f in zip(r["starts"],r["fights"],strict=True)),
            "invalid fresh team")
    used = r["confirmed_use"]
    require(len({j for j,w in used})==len(used)
            and all(0<=j<r["steps"] and r["moves"][j][1:3]==[w,4] for j,w in used),"potion receipt")
    v = score(r)
    shape(v,i,seed)
    return v


def shape(x,i,seed):
    require(set(x)==set((*INTS,*TEXT)) and all(type(x[k]) is int and x[k]>=0 for k in INTS)
            and all(type(x[k]) is str for k in TEXT) and all(x[k] in (0,1) for k in BITS)
            and (x["seed"],x["index"],x["priority"])==(seed,i,i%2)
            and x["steps"]>=x["floor"]>=1 and x["battles"]<=x["steps"]
            and x["four"]==int(x["battles"]>=4) and x["uses"]+x["picks"]<=x["steps"]
            and x["outcome"] in KINDS and x["win"]==int(x["outcome"]=="victory")
            and x["win"]<=x["act3"]<=x["enter"]<=x["boss_win"]<=x["boss_read"]<=x["boss"]
            and (not x["boss_left"] or (x["boss_read"] and not x["boss_win"]))
            and x["both2"]<=x["first2"]<=x["one2"] and x["both2"]<=x["two2"]
            and x["two2"]<=x["one2"]<=x["fight2"]<=x["enter"]
            and re.fullmatch("[a-f0-9]{64}",x["trace"]),"invalid confirmation score")
    for phase,prefix,key in (("boss","boss_prefix","boss_enemy"),("fight2","a2_prefix","a2_enemy")):
        require(bool(x[phase])==bool(x[prefix])==bool(x[key]) and
                (not x[phase] or re.fullmatch("[a-f0-9]{64}",x[prefix])),"wrong battle prefix")
    require((x["boss"] or x["boss_hp"]==x["boss_turns"]==0)
            and all(re.fullmatch("[A-Z0-9_+]*",x[k]) for k in ("boss_enemy","a2_enemy","last_enemy")),
            "unexpected public field")


def generate(path,policy,start,tokens,split):
    from stock_train import Ledger
    from venue import RunJob
    from act_host import Arenas
    from stock_cli import files
    jobs = [RunJob(s,j,split,"greedy",0) for j,s in enumerate(tokens,start)]
    ledger = Ledger()
    before = policy.calls
    t = perf_counter()
    with Arenas(path/"native",1,policy.perceive,MODE) as env:
        runs,_ = env.collect(jobs,policy,keep=False,audit=ledger)
    elapsed = perf_counter()-t
    ledger.attach(runs)
    policy.fixed()
    raw = [r.row for r in runs]
    calls = policy.calls-before
    require(calls==sum(r["steps"] for r in raw),"different forward count")
    write_rows(path/"games.jsonl.gz",raw)
    return dict(dir=path.name,calls=calls,seconds=elapsed,files=files(path))


def block(folder,key,ref,start,tokens,split,policy):
    from venue import reconcile
    folder.mkdir(exist_ok=True,parents=True)
    mark = folder/f"done-{start//BATCH:03}.json"
    tag = dict(id=ref,key=key,offset=start,seeds=digest(list(tokens)),split=split)
    new = not mark.exists()
    if new:
        require(policy is not None,"missing complete block")
        home = folder/f"batch-{start//BATCH:03}-{uuid.uuid4().hex[:10]}"
        home.mkdir()
        meta = dict(**tag,**generate(home,policy,start,tokens,split))
    else:
        meta = load(mark)
    require(all(meta[k]==v for k,v in tag.items()) and 0<meta["seconds"]<1.e8,"wrong confirmation receipt")
    home = agreement(folder,meta)
    raw = read_rows(home/"games.jsonl.gz")
    rows = [game(r,i,s,split) for i,(s,r) in enumerate(zip(tokens,raw,strict=True),start)]
    native = reconcile(home/"native/host-0.log",raw,MODE)
    verify_native(home,raw,[native])
    require(native==clean(rows) and meta["calls"]==native["decisions"],"unmatched native totals")
    if new:
        atomic(mark,meta)
    return raw,rows,native,meta["seconds"]


def validate(d,reg,key):
    require(set(d)=={"id","key","rows","native","seconds","digest"} and key in KEYS3 and
            d["key"]==key and d["id"]==reg["identity"] and len(d["rows"])==N and
            len(d["native"])==len(d["seconds"])==N//BATCH and
            d["digest"]==digest({k:v for k,v in d.items() if k!="digest"}),"wrong model, size or score digest")
    for i,(r,s) in enumerate(zip(d["rows"],fresh(),strict=True)):
        shape(r,i,s)
    for j,(native,secs) in enumerate(zip(d["native"],d["seconds"],strict=True)):
        require(native==clean(d["rows"][j*BATCH:(j+1)*BATCH]) and type(secs) in (float,int) and
                isfinite(secs) and secs>0,"different native scores")
    return d["rows"]


def matched(groups):
    for a,c,scope,_ in PAIRS:
        aligned(groups[a],groups[c],scope)


def run(a,qa=False):
    from checks import checksum
    from act_merged import Fused
    from act_prep_model import Prepared
    if qa:
        d,assets = design()
        ref = "qa-"+digest(d)
        split,tokens = "qa",tuple(b.QA_SEEDS[:4])
        root = a.out/(LOCAL+"-qa-"+uuid.uuid4().hex[:10])
        require(len(tokens)==4 and not a.until and a.action=="qa","only four QA starts")
    else:
        reg,assets = study()
        ref,split,tokens = reg["identity"],FORMAL,fresh()
        root = a.out/LOCAL
    bank,route,x,policies = assets
    b.bind(a.out,bank)
    headroom(a.out)
    b.bind(root,dict(study=ref,keys=list(KEYS3),split=split))
    size = a.until or len(tokens)
    require(qa or (0<size<=N and size%BATCH==0),"whole batches only")
    active = a.action in ("run","qa")
    base = Fused(a.parent,bank) if active else None
    saved = {k:dict(id=ref,key=k,rows=[],native=[],seconds=[]) for k in KEYS3}
    with checksum(a.native):
        for offset in range(0,size,BATCH):
            pack,states = {},{}
            for k in KEYS3:
                headroom(a.out)
                headroom(root)
                pi = Prepared(PathAgent(controller(base,policies[k]),route,3),x,REF,a.out) if active else None
                r,view,counts,time = block(root/k,k,ref,offset,tokens[offset:offset+BATCH],split,pi)
                pack[k],states[k] = r,view
                saved[k]["rows"].extend(view)
                saved[k]["native"].append(counts)
                saved[k]["seconds"].append(time)
            matched(states)
            for left,right,scope,_ in PAIRS:
                for u,v in zip(pack[left],pack[right],strict=True):
                    first(u,v,scope)
            del pack,states,r
            print(now()[11:19],split,"matched",len(saved[REF]["rows"]),"/",len(tokens),
                  "enter",[sum(g["enter"] for g in v["rows"]) for v in saved.values()],
                  "both",[sum(g["both2"] for g in v["rows"]) for v in saved.values()],flush=True)
    if base:
        base.fixed()
    if split==FORMAL and size==N:
        dest = root/"share"
        dest.mkdir(exist_ok=True)
        for k,d in saved.items():
            d["digest"] = digest(d)
            validate(d,reg,k)
            f = dest/(k+".json")
            if not f.exists():
                atomic(f,d)
            require(load(f)==d,"different matched panel saved earlier")
    print("PASS",split,size,"x",len(KEYS3),"fresh resets, scopes and original weights")


def results(groups):
    matched(groups)
    d = {}
    for k,items in groups.items():
        n = len(items)
        require(n>0,"missing seeds")
        g = {field:sum(x[field] for x in items) for field in ("boss","enter","fight2","first2","both2","act3","win","steps")}
        g.update(teams=n,entered=rate(g["enter"],n),early=rate(g["both2"],n),
                 best=max(x["floor"] for x in items),mean_floor=sum(x["floor"] for x in items)/n)
        d[k] = g
    pairs = {}
    for x,y,scope,key in PAIRS:
        a,c = groups[x],groups[y]
        delta = contrast([a],[c],(key,))[key]
        exposure = "boss" if scope=="boss" else "fight2"
        n = d[x][exposure]
        gain,loss = delta["improved"],delta["regressed"]
        require(abs(n-d[y][exposure])==0 and gain+loss<=n,"wrong matched denominator")
        pairs[scope] = dict(a=x,b=y,metric=key,exposed=n,effect=delta,
                            changed=sum(u["trace"]!=v["trace"] for u,v in zip(a,c,strict=True)),p=exact(gain,loss))
    for v,p in zip(pairs.values(),holm([q["p"] for q in pairs.values()]),strict=True):
        v.update(adjusted=p,positive=bool(p<.05 and v["effect"]["change"]>0))
    return dict(groups=d,pairs=pairs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","verify","qa","run","audit"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    a = p.parse_args()
    if a.action in ("register","verify"):
        item,_ = study(a.action=="register")
        print("PASS confirmation registry",item["identity"],N,"distinct unused starts",KEYS3)
    else:
        run(a,a.action=="qa")
