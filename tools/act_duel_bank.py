"""New Standard A10 double-Silent splits and greedy training-only openings from the frozen rest-combat policy."""
import argparse
from functools import lru_cache
from pathlib import Path
from math import isfinite
import re

import act_base as b
import act_choice as m
import act_encounter as e
import act_factor as f
import act_confirm as c
from act_base import (MODE,BATCH,ROOT,TOOL,ROUTE,require,load,atomic,digest,normalized,headroom,now)

SCHEMA = "silent-a10-duel-starts/1"
NAME = "silent-standard-a10-survival-tempo-20270101-01"
SIZES = dict(train=2560,dev=384,test=2560)
PARENT = "rest-combat"
LOCAL = "duel-v1"
ARMS = (PARENT,"elite","boss","duo")
ROOMS = ("Elite","Boss")
REG = ROOT/"docs/evidence/acts-duel-bank.json"
PANEL = ROOT/"docs/evidence/acts-duel-seeds.json"
PUBLIC = ROOT/"models/acts-v2/duel"
BANK = PUBLIC/"bank.json"
OUT = ROOT/"docs/results-acts-duel"


@lru_cache(None)
def seeds():
    d = b.make_panel(NAME,**SIZES)
    union = {s for g in d["partitions"].values() for s in g}
    old = load(b.p.OLD/"revisit/registration.json")["plan"]
    panels = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
        b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),b.make_panel(old["fresh"],1,old["fresh_n"],1),
        load(b.EVID/"panel.json"),b.make_panel("duo-a0-scoped-20261228-01",1,1,192),
        b.make_panel("a0-silent-duo-guard-20261228-r1",1,1,192),b.make_panel(c.NAME,1,1,c.N),
        dict(partitions=m.partitions()),b.make_panel(e.NAME,1,1,e.N),b.make_panel(f.NAME,1,1,f.N)]
    panels.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    other = (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds(),
             "000DU0LAB001","000DU0LAB002")
    require(len(union)==sum(SIZES.values()) and all(n%BATCH==0 for n in SIZES.values()) and
            union.isdisjoint(other) and all(union.isdisjoint(
            s for g in p["partitions"].values() for s in g) for p in panels),"duel study overlap")
    return d


def tokens(split):
    return seeds()["partitions"][split]


def register(write=False):
    parent,assets,menu,nets = f.study()
    m.written(PANEL,seeds(),write)
    files = [Path(__file__),TOOL/"act_confirm.py",TOOL/"act_host.py",TOOL/"act_factor.py",
             TOOL/"act_encounter_actor.py",TOOL/"act_choice_world.py",TOOL/"act_merged.py",
             ROUTE/"venue.py",ROUTE/"stock_train.py",ROUTE.parent/"tokens.py",ROUTE.parent/"a0/visible.py"]
    d = dict(schema=SCHEMA,parent=parent,policy=PARENT,mode=MODE,ascension=10,seats=b.PLAN["seats"],
             scheduler=b.PLAN["scheduler"],batch=BATCH,arms=list(ARMS),seeds=seeds()["sha256"],sizes=SIZES,
             collection="One natural greedy run per train seed. Save the first Act 1 Elite and Boss openings. "
                        "Never play dev or test as part of the training bank. No manual edits or substitutions.",
             goal="Improve actual entry into Act 2 by changing only combat decisions in Act 1 Elite and Boss "
                  "rooms. Paired 2x2 ablation on the test split. Test once after freezing the deployment. "
                  "Secondary endpoints include first elite survival, remaining team HP and boss tempo.",
             sources={p.name:normalized(p) for p in files})
    if write and not REG.exists():
        atomic(REG,dict(design=d,id=digest(d),utc=now()))
    plan = load(REG)
    require(plan["design"]==d and plan["id"]==digest(d),"different duel collection or deployment")
    return plan["id"],assets,menu,nets


def position(r,room):
    return next((i for i,z in enumerate(r["fights"]) if z["act"]==1 and z["room"]==room),None)


def record(r):
    parts = {}
    for room in ROOMS:
        j = position(r,room)
        if j is None:
            continue
        t = r["fights"][j]
        require(t["status"] in ("won","loss","departed") and t["step"]==r["starts"][j]["step"],"invalid encounter")
        parts[room] = dict(number=j,step=t["step"],anchor=digest(r["starts"][j]),
                           foes=sorted(t["enemies"]),status=t["status"],won=int(t["status"]=="won"))
    return dict(index=r["index"],trace=r["trace"],steps=r["steps"],enter=int(r["highest_act"]>=2),
                win=int(r["result"]=="win"),openings=parts)


def validate(doc,identity):
    entries,proofs = doc["entries"],doc["batches"]
    require(set(doc)=={"bank","digest","entries","batches"} and doc["bank"]==identity and
            doc["digest"]==digest(dict(bank=identity,entries=entries,batches=proofs)) and
            len(entries)==len(proofs)*BATCH==SIZES["train"],"missing train data")
    for i,r in enumerate(entries):
        parts = r["openings"]
        require(set(r)=={"index","trace","steps","win","enter","openings"} and r["index"]==i and
                set(parts)<=set(ROOMS) and 0<=r["win"]<=r["enter"]<=1 and
                r["enter"]<=parts.get("Boss",{}).get("won",0) and re.fullmatch("[0-9a-f]{64}",r["trace"]),
                "invalid training game")
        for a in parts.values():
            require(set(a)=={"number","step","anchor","foes","status","won"} and
                    0<=a["number"]<=a["step"]<r["steps"] and re.fullmatch("[0-9a-f]{64}",a["anchor"])
                    and a["foes"]==sorted(a["foes"]) and a["foes"] and
                    all(re.fullmatch("[A-Z0-9_]+",k) for k in a["foes"]) and
                    a["status"] in ("won","loss","departed") and a["won"]==int(a["status"]=="won"),"invalid opening")
    for j,(native,s) in enumerate(proofs):
        require(native==c.clean(entries[j*BATCH:(j+1)*BATCH]) and isfinite(s) and s>0,"bad host totals")
    return entries


def work(root,identity,until,pi,consume=None):
    entries,proofs = [],[]
    ref = tokens("train")
    for i in range(0,until,BATCH):
        headroom(root.parent)
        headroom(root)
        raw,_,native,s = c.block(root/"bank",PARENT,identity,i,ref[i:i+BATCH],"train",pi)
        entries.extend(record(r) for r in raw)
        proofs.append([native,s])
        if consume:
            for r in raw:
                consume(r)
        if pi or i+BATCH==until:
            print(now()[11:19],"training resets",i+BATCH,"/",until,
                  "openings",*[sum(room in v["openings"] for v in entries) for room in ROOMS],
                  "steps/s",round(native["decisions"]/s,1),flush=True)
    doc = dict(bank=identity,entries=entries,batches=proofs)
    doc["digest"] = digest(doc)
    if until==len(ref):
        validate(doc,identity)
    return doc


def main(a):
    identity,assets,menu,nets = register(a.action=="register")
    if a.action=="register":
        print("Registered training-only collection",identity)
        return
    if a.action=="verify":
        entries = validate(load(BANK),identity)
        print("PASS",len(entries),"training resets",sum(r["steps"] for r in entries),"actions",
              {room:sum(room in r["openings"] for r in entries) for room in ROOMS})
        return
    from checks import checksum
    from act_merged import Fused
    limit = a.until or SIZES["train"]
    require(0<limit<=SIZES["train"] and limit%BATCH==0 and (not a.audit or not a.until),"whole batches only")
    root = a.out/LOCAL
    headroom(a.out)
    b.bind(a.out,assets[0])
    b.bind(root,dict(bank=identity))
    with checksum(a.native):
        pi = None
        if not a.audit:
            base = Fused(a.parent,assets[0])
            pi = f.policy(base,assets,a.out,PARENT,menu,nets)
        doc = work(root,identity,limit,pi)
    if limit==SIZES["train"]:
        m.written(root/"bank.json",doc,not a.audit)
        if a.audit:
            m.written(BANK,doc,True)
            print("PASS exported audited training summaries",doc["digest"])


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--audit",action="store_true")
    return p


if __name__=="__main__":
    p = parser(__doc__)
    p.add_argument("action",choices=("register","run","verify"))
    main(p.parse_args())
