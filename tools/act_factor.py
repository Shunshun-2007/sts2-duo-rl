"""Separate confirmation on fresh teams. Remove the two learned adjustments from a mature deployment."""
import argparse
from functools import lru_cache
from math import isfinite
from pathlib import Path
import uuid

import act_base as b
import act_choice as m
import act_confirm as c
import act_cross as x
import act_encounter as e
from act_base import (ROOT,ROUTE,BATCH,MODE,digest,normalized,load,atomic,require,now,headroom,
                      read_rows,write_rows,agreement)
from act_choice_world import check_fork
from act_scores import score,clean

N = 2048
NAME = "silent-a10-final-merge-factorial-20261231-01"
LOCAL = "merge-factorial-v1"
PLAN = ROOT/"docs/evidence/acts-factor-plan.json"
PANEL = ROOT/"docs/evidence/acts-factor-seeds.json"
TARGET = ROOT/"docs/results-acts-factor"
# These are frozen score adjustments, not availability of a potion or card action.
MODES = {"no-extra":("base","ready-camp"),"potions-only":("potion","ready-camp"),
         "offers-only":("card","ready-both"),"rest-combat":("merged","ready-both")}
ARMS = (*MODES,"deck-E","vs-early")
EDGES = (("no-extra","potions-only","potion"),("offers-only","rest-combat","potion"),
         ("no-extra","offers-only","offer"),("potions-only","rest-combat","offer"),
         ("rest-combat","vs-early","route"))
PRIMARY = (("no-extra","rest-combat","both"),("offers-only","rest-combat","potion"),
           ("potions-only","rest-combat","offer"),("deck-E","rest-combat","progress"),
           ("rest-combat","vs-early","route"))


@lru_cache(None)
def fresh():
    curr = b.make_panel(NAME,1,1,N)["partitions"]
    union = {s for g in curr.values() for s in g}
    old = load(b.p.OLD/"revisit/registration.json")["plan"]
    panels = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
        b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),b.make_panel(old["fresh"],1,old["fresh_n"],1),
        load(b.EVID/"panel.json"),b.make_panel("duo-a0-scoped-20261228-01",1,1,192),
        b.make_panel("a0-silent-duo-guard-20261228-r1",1,1,192),b.make_panel(c.NAME,1,1,c.N),
        dict(partitions=m.partitions()),b.make_panel(e.NAME,1,1,e.N)]
    panels.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    require(len(union)==N+2 and N%BATCH==0 and union.isdisjoint(
            (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds())) and
            all(union.isdisjoint(s for g in p["partitions"].values() for s in g) for p in panels),
            "factor study overlap")
    return tuple(curr["test"])


def design():
    cross,reg,assets = x.study()
    identity,menu,nets = e.deploy(reg)
    require(assets[3]["deck-E"]["arm"]=="merged" and set(nets)==set(e.CUES) and
            set(menu)=={"rest","route"},"changed reference deployment")
    files = (Path(__file__),ROUTE/"stock_actor.py",ROUTE/"pick_model.py",ROUTE/"stock_train.py",
             ROUTE/"shared_duo.py",ROUTE/"venue.py",b.TOOL/"act_prep_spec.py",b.TOOL/"act_factor_report.py",
             b.TOOL/"act_scores.py",b.TOOL/"act_stability.py",b.TOOL/"act_robust.py")
    d = dict(schema="final-merge-removals/1",source=cross,deployment=identity,
             menu_results=digest(load(m.TARGET/"effects.json")),namespace=NAME,n=N,seeds=digest(list(fresh())),
             seats=b.PLAN["seats"],mode=MODE,ascension=10,batch=BATCH,arms=list(ARMS),
             adjustments={k:list(v) for k,v in MODES.items()},edges=[list(v) for v in EDGES],
             primary=[list(v) for v in PRIMARY],endpoint="enter",code={p.name:normalized(p) for p in files},
             motivation="The original weak reference seldom completed Act 1. After observing its 640 runs, "
             "the separate 2048 combat confirmation and the 1024 menu study, keep rest-combat as specified "
             "in the registered supplement. Lock this new test before the encounter or cross study is scored.",
             intervention="Keep the entire rest-combat agent fixed except the potion adapter and the two "
             "offer re-rankings. Never remove legal actions. The frozen underlying actor, purchases, travel, "
             "rest and combat residuals remain. Re-evaluate deck-E and vs-early on the same fresh panel.",
             analysis="No further training or model selection. Five exact two-sided McNemar tests of entry to "
             "Act 2 from reset with Holm correction. Require positive effect and adjusted p below .05. "
             "Wilson 95% rates and 5000 paired bootstrap draws, RNG 117923, marginal 95% intervals. "
             "Interactions, stand-alone changes relative to no-extra and second-act progress are descriptive.")
    return d,assets,menu,nets


def study(create=False):
    d,assets,menu,nets = design()
    m.written(PANEL,list(fresh()),create)
    if create and not PLAN.exists():
        atomic(PLAN,dict(identity=digest(d),design=d,utc=now()))
    reg = load(PLAN)
    require(reg["design"]==d and reg["identity"]==digest(d),"changed final removal plan")
    return reg["identity"],assets,menu,nets


def policy(base,assets,out,key,menu,nets):
    from act_encounter_actor import policy as full,Targeted
    from act_prep_model import Prepared
    from act_model import CombatDelta
    from act_choice_world import Choice
    if key in ("deck-E","vs-early"):
        return full(base,assets,out,key,menu,nets)
    if key=="rest-combat":
        return x.agent(base,assets,out,key,menu,nets)
    _,route,w,policies = assets
    arm,scope = MODES[key]
    parent = dict(policies["deck-E"],arm=arm)
    battle = Targeted(base,parent,{k:CombatDelta.unpack(nets[k]) for k in e.CUES})
    return Choice(Prepared(c.PathAgent(battle,route,3),w,scope,out),weights={"rest":menu["rest"]})


class Monitor:
    """Audit opportunity flags after projection. Never provide them to a policy or change a score."""
    def __init__(self,pi):
        self.pi = pi
        self.events = []

    @property
    def calls(self):
        return self.pi.calls

    def perceive(self,f,*args):
        from pick_model import factors
        from visible import Kind
        q = self.pi.perceive(f,*args)
        step = int(f.step_id)
        if not step:
            self.events.append([])
        potion = getattr(q,"factors",None) is not None
        offer = q.stage and q.kind==Kind.CARD_REWARD and factors(q) is not None
        require(not (potion and offer),"overlapping candidate sets")
        if potion or offer:
            self.events[-1].append([step,"potion" if potion else "offer"])
        return q

    def __call__(self,qs):
        return self.pi(qs)

    def fixed(self):
        self.pi.fixed()


def fork(a,z,log_a,log_z,scope):
    if scope=="route":
        return check_fork(a,z,scope)
    require(all(a[k]==z[k] for k in ("index","seed","priority","initial","mode","ascension","characters")),
            "mismatched reset")
    i = next((j for j,(u,v) in enumerate(zip(a["moves"],z["moves"])) if u!=v),None)
    if i is None:
        require(a["moves"]==z["moves"] and a["trace"]==z["trace"] and log_a==log_z and
                score(a)==score(z),"undocumented change")
        return None
    u,v = a["moves"][i],z["moves"][i]
    require(u[0]!=v[0] and u[1]==v[1] and u[3:]==v[3:] and u[-1]>=2 and
            [i,scope] in log_a and [j for j in log_a if j[0]<=i]==[j for j in log_z if j[0]<=i],
            "first divergence outside the enabled correction")
    if scope=="offer":
        require(c.first(a,z,"offer")[:2]==(i,u[1]),"unexpected card choice")
    return [i,u[1],scope]


def check_events(index,rows,events):
    require(len(events)==len(rows),"missing opportunity flags")
    for i,(r,log) in enumerate(zip(rows,events,strict=True),index):
        require(log["index"]==r["index"]==i and log["trace"]==r["trace"] and
                [step for step,k in log["entries"]]==sorted({step for step,k in log["entries"]}) and
                all(k in ("potion","offer") and type(step) is int and
                    0<=step<r["steps"] and r["moves"][step][-1]>1 for step,k in log["entries"]),
                "invalid opportunity audit")


def trial(folder,key,ref,i,tokens,pi,split="test"):
    from stock_cli import files
    from venue import reconcile
    folder.mkdir(parents=True,exist_ok=True)
    stamp = folder/f"done-{i//BATCH:03}.json"
    if not stamp.exists():
        require(pi is not None,"missing audited batch")
        home = folder/f"batch-{i//BATCH:03}-{uuid.uuid4().hex[:10]}"
        home.mkdir()
        watch = Monitor(pi)
        meta = c.generate(home,watch,i,tokens,split)
        raw = read_rows(home/"games.jsonl.gz")
        values = [c.game(r,j,s,split) for j,(s,r) in enumerate(zip(tokens,raw,strict=True),i)]
        native = reconcile(home/"native/host-0.log",raw,MODE)
        c.verify_native(home,raw,[native])
        require(native==clean(values) and meta["calls"]==native["decisions"],"invalid native counts")
        events = [dict(index=r["index"],trace=r["trace"],entries=v)
                  for r,v in zip(raw,watch.events,strict=True)]
        check_events(i,raw,events)
        write_rows(home/"coverage.jsonl.gz",events)
        meta.update(id=ref,key=key,offset=i,seeds=digest(list(tokens)),split=split,files=files(home))
        atomic(stamp,meta)
    else:
        raw,values,native,_ = c.block(folder,key,ref,i,tokens,split,None)
        meta = load(stamp)
        home = agreement(folder,meta)
    records = read_rows(home/"coverage.jsonl.gz")
    check_events(i,raw,records)
    return raw,values,native,meta["seconds"],[d["entries"] for d in records]


def parallel(edges):
    """When all four cells still agree, the first change must occur on both parallel edges."""
    toggles = [edges[x+"_"+y] for x,y,k in EDGES if k!="route"]
    for square in zip(*toggles,strict=True):
        diffs = [v for v in square if v is not None]
        if not diffs:
            continue
        onset = min(t[0] for t in diffs)
        earliest = [v for v in diffs if v[0]==onset]
        require(len(earliest)==2 and earliest[0]==earliest[1],"inconsistent first decision across cells")


def validate(doc,identity):
    require(set(doc)=={"id","groups","edges","digest"} and doc["id"]==identity and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}) and
            set(doc["groups"])==set(ARMS) and set(doc["edges"])=={a+"_"+b for a,b,_ in EDGES},
            "different independent sample")
    rows = {}
    for k in ARMS:
        d = doc["groups"][k]
        require(set(d)=={"rows","native","seconds"} and len(d["rows"])==N and
                len(d["seconds"])==len(d["native"])==N//BATCH,"incomplete panel")
        rows[k] = d["rows"]
        for i,(r,s) in enumerate(zip(rows[k],fresh(),strict=True)):
            c.shape(r,i,s)
        for j,(proof,t) in enumerate(zip(d["native"],d["seconds"],strict=True)):
            require(proof==clean(rows[k][j*BATCH:(j+1)*BATCH]) and type(t) in (int,float) and
                    isfinite(t) and t>0,"bad native receipts")
    for x,y,scope in EDGES:
        for a,b,delta in zip(rows[x],rows[y],doc["edges"][x+"_"+y],strict=True):
            if delta is None:
                require(a==b,"changed outside intervention")
            else:
                step,seat,name = delta
                require(type(step) is int and 0<step<min(a["steps"],b["steps"]) and type(seat) is int and
                        seat in (0,1) and name==scope and a["trace"]!=b["trace"],"incorrect first divergence")
    parallel(doc["edges"])
    return rows


def run(a):
    from act_merged import Fused
    from checks import checksum
    qa = a.action=="qa"
    if qa:
        d,assets,menu,nets = design()
        identity = "qa-"+digest(d)
        root = a.out/(LOCAL+"-qa-"+uuid.uuid4().hex[:10])
        require(not a.audit and not a.until,"fixed unscored QA group")
        split,tokens = "qa",b.QA_SEEDS[:4]
    else:
        identity,assets,menu,nets = study()
        root = a.out/LOCAL
        split,tokens = "test",fresh()
    n = a.until or len(tokens)
    require((qa and n==4) or (not qa and 0<n<=N and n%BATCH==0),"whole batches only")
    b.bind(a.out,assets[0])
    b.bind(root,dict(study=identity))
    headroom(a.out)
    base = None if a.audit else Fused(a.parent,assets[0])
    doc = dict(id=identity,groups={k:dict(rows=[],native=[],seconds=[]) for k in ARMS},
               edges={l+"_"+r:[] for l,r,_ in EDGES})
    with checksum(a.native):
        for i in range(0,n,BATCH):
            chunk = tokens[i:i+BATCH]
            raw,flags = {},{}
            for k in ARMS:
                headroom(a.out)
                headroom(root)
                pi = policy(base,assets,a.out,k,menu,nets) if base else None
                r,v,proof,t,entries = trial(root/k,k,identity,i,chunk,pi,split)
                raw[k],flags[k] = r,entries
                group = doc["groups"][k]
                group["rows"].extend(v)
                group["native"].append(proof)
                group["seconds"].append(t)
            for left,right,name in EDGES:
                values = zip(raw[left],raw[right],flags[left],flags[right],strict=True)
                doc["edges"][left+"_"+right].extend(fork(u,v,g,h,name) for u,v,g,h in values)
            parallel(doc["edges"])
            if qa:
                require({key for entries in flags.values() for row in entries for j,key in row}==
                        {"potion","offer"},"QA lacked one domain")
            del raw,flags,r
            print(now()[11:19],"factorial matched",i+len(chunk),"/",n,flush=True)
    if base:
        from act_model import torch
        base.fixed()
        require(not torch.cuda.is_initialized(),"unexpected GPU load")
    if not qa and n==N:
        doc["digest"] = digest(doc)
        validate(doc,identity)
        m.written(root/"verified.json",doc,True)
    print("PASS",split,n,"x",len(ARMS),"natural games with isolated adjustment checks")


def main(a):
    if a.action in ("test","qa"):
        return run(a)
    ref = study(a.action=="register")[0]
    print("Registered independent merge study",ref,flush=True)
    if a.action in ("export","check"):
        dest = TARGET/"test.json"
        data = load(a.out/LOCAL/"verified.json" if a.action=="export" else dest)
        validate(data,ref)
        m.written(dest,data,a.action=="export")
        print("PASS",N,"independent starts",data["digest"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","verify","qa","test","export","check"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--audit",action="store_true")
    main(p.parse_args())
