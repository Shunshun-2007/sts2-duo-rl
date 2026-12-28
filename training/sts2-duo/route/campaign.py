"""Immutable schedule, seed partitions and semantic model identity for the two-PC experiment."""
from platform_duo import (BASE,require,Path,load,dump,digest,sha,normalized,try_native,make_panel,
                          verify_panel,QA,label,p,now,Counter,EVID,HERE,PREV,verified0)
from functools import lru_cache
from pathlib import Path
PLAN=load(BASE/"plan_duo.json")
REPS=PLAN["replicas"]
ARMS=PLAN["arms"]
MODES=("Standard","Dread")
SCRIPT=("platform_duo.py","host-files.json","venue.py","shared_duo.py","signal_duo.py",
        "trainer_duo.py","campaign.py","run_train.py","plan_duo.json")
QA_SEEDS=tuple(label(251279191+i) for i in range(80))
HOLDOUT=("prior","act1-9101","full-9101","dread-9101","mixed-9101")


def config(arm):
    panel,diff=ARMS[arm]
    cfg={**PLAN["batch_config"],**PLAN["panels"][panel],**diff,"name":arm}
    require(cfg["epochs"]%cfg["block"]==0 and (not cfg["group"] or cfg["teams"]%4==0)
            and (not cfg["retry"] or (not cfg["group"] and cfg["mode"]=="Standard"))
            and cfg["offset"]+cfg["teams"]*cfg["epochs"]<=PLAN["per_replica"],"schedule")
    return cfg


@lru_cache(None)
def panel():
    data=verify_panel(make_panel(PLAN["name"],PLAN["per_replica"]*len(REPS),PLAN["dev"],PLAN["test"]))
    values={s for seq in data["partitions"].values() for s in seq}
    old=load(p.OLD/"revisit/registration.json")["plan"]
    panels=[p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),p.erase_panel(),p.panel(),
            make_panel(old["fresh"],1,old["fresh_n"],1),load(EVID/"panel.json"),
            make_panel("duo-a0-scoped-20261228-01",1,1,192),make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    panels.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require(values.isdisjoint(QA_SEEDS+tuple(map(label,QA))+("9CRED1T28A10",)),"QA overlap")
    for other in panels:
        require(values.isdisjoint(s for seq in other["partitions"].values() for s in seq),"previous panel")
    return data


def contract():
    prior,build=try_native()
    document=dict(schema="duo-a10/2",host=build["contract"],prior=prior,panel=panel()["sha256"],
                  scripts={k:normalized(BASE/k) for k in SCRIPT})
    return digest(document),document,build


def assignment(cfg,rep,epoch):
    require(rep in REPS and 0<=epoch<cfg["epochs"],"training slice")
    k=4 if cfg["group"] else 1
    n=cfg["teams"]//k
    start=REPS.index(rep)*PLAN["per_replica"]+cfg["offset"]+epoch*n
    out=[]
    for j in range(n):
        ix=start+j
        mode=cfg["mode"]
        if mode=="mixed":
            # 8:4 with alternating priority in both subsets.
            mode="Standard" if j%3==2 else "Dread"
        out.extend((mode,ix,lane) for lane in range(k))
    return out


def name(arm,rep):
    require(arm in ARMS and rep in REPS,"unregistered training run")
    return f"{arm}-{rep}"


def parse(key):
    if key=="prior":
        return None,None
    arm,rep=key.rsplit("-",1)
    require(key==name(arm,int(rep)),"invalid run name")
    return arm,int(rep)


def verify_ema(folder,key,identity):
    arm,rep=parse(key)
    require(arm is not None,"prior is in the repository")
    d=load(folder/"final.json")
    meta=d["ema"]
    require(d["key"]==key and meta["rep"]==rep and meta["contract"]==identity and
            meta["cfg"]==config(arm) and meta["epoch"]==config(arm)["epochs"] and
            sha(folder/"final-ema.pt")==meta["sha256"],"unrecognized or partial training artifact")
    return meta
