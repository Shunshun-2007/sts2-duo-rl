"""Experiment declaration. A distinct, closed seed registry and separate model interface."""
from boot import (BASE,HERE,DIST,SKILL,SRC,GAME,FLAGS,require,sha,digest,dump,load,verify_host)
from project import interface
from duo_eval import verify_panel,make_panel
from datetime import datetime,timezone
from pathlib import Path
import argparse
import itertools

DESIGN=load(BASE/"design.json")
RUNS=BASE/"evidence"


def config(name):
    return {**DESIGN["ppo"],**DESIGN["experiments"][name],"name":name}


def contract():
    h=interface()
    h.update(schema="duo-two-fights/1",
             reward="1 at second endogenous COMBATS_WON in one team episode, 0 on team death",
             stage="battle1 then every interim prompt then battle2; no resets",
             menu="own deck, printed visible card metadata, local options, public map+2 hops",
             rng="split-by-panel/seat/stage",
             actor="shared v1 transformer + separate macro readout",
             decision="first maximum of canonical local action order or categorical draw")
    for p in (BASE/"menu.py",BASE/"rollout.py",BASE/"pool.py",BASE/"policy.py",
              BASE/"checks.py",BASE/"fnv.c",SKILL/"scripts/duo_probe.py",
              SKILL/"scripts/duo_math.py",SKILL/"scripts/duo_eval.py",HERE/"learner.py"):
        h["files"][p.name]=sha(p)
    return h


def panel():
    cfg=DESIGN
    return make_panel(cfg["namespace"],cfg["train"],cfg["dev"],cfg["test"])


def protocol(dest):
    env=verify_host()
    p=panel()
    old=[]
    for k,o in DESIGN["experiments"].items():
        if o["prior"] is None:
            continue
        d=HERE/"runs"/("pilot-"+str(o["prior"]))
        require(sha(d/"final-ema.pt")==o["prior_sha"],"wrong transfer prior")
        archive=verify_panel(load(d/"panel.json"))
        prev=set(itertools.chain(*archive["partitions"].values()))
        require(prev.isdisjoint(itertools.chain(*p["partitions"].values())),"v1 panel overlap")
        old.append(archive["sha256"])
    spec=contract()
    obj=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),experiment=DESIGN,
             registration=digest(DESIGN),interface=digest(spec),contract=spec,host=env,
             panel=p["sha256"],v1_panels=old,previous_overlap=0,qa_overlap=0,test_episodes=0)
    dest.mkdir(parents=True,exist_ok=False)
    dump(dest/"registration.json",obj)
    print(obj["registration"],obj["interface"],obj["panel"],flush=True)


def validate(dest):
    spec=load(dest/"registration.json")
    p=panel()
    require(spec["registration"]==digest(DESIGN) and spec["experiment"]==DESIGN and
            spec["panel"]==p["sha256"] and spec["interface"]==digest(contract()) and
            verify_host()==spec["host"],"registration drift")
    # Training/evaluation never use the reserved test partition.
    return spec,{k:p["partitions"][k] for k in ("train","dev")}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RUNS)
    protocol(parser.parse_args().out)
