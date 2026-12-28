"""Immutable protocol, seat-local action scopes and registry. Standard library."""
from pathlib import Path
import sys
from datetime import datetime, timezone
from collections import Counter

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent/"two"))
from boot import (BASE as TWO, HERE, ROOT, SKILL, DIST, SRC, GAME, FLAGS,
                  sha, digest, dump, load, require, verify_host)
from design import contract, panel as prior_panel, RUNS as OLD
from duo_eval import make_panel, verify_panel, QA, label

PLAN = load(HOME/"plan.json")
S = PLAN["schedule"]
E = PLAN["evaluation"]
ARMS = PLAN["arms"]
REPS = PLAN["replicas"]
OUT = HOME/"evidence"
PRIOR = OLD/"train"/PLAN["prior"]/"final-ema.pt"
FIT = OLD/"revisit/fit/fit.json"
FAMILIES = ("gate","pick","route")
K = 1 << len(FAMILIES)
GB = S["groups"]*S["epochs"]
CORE = ("base.py","streams.py","residual.py","assign.py","experiment.py","plan.json")
GATE = "CHOOSE_OPTION/REWARD_ITEM/Card"
PICK = "PICK_OFFER_CARD/"
ROUTE = "TRAVEL/"


def scope(kind, choices):
    """Only adjust card openings, picks relative to skip, and actual forks.
    Keep all legal alternatives in the softmax including unmodified logits.
    """
    if len(choices)>1:
        if kind=="REWARD":
            active = [a==GATE for a in choices]
            if any(active):
                return 0,active
        if kind=="CARD_REWARD":
            active = [a.startswith(PICK) for a in choices]
            if any(active):
                return 1,active
        if kind=="MAP":
            active = [a.startswith(ROUTE) for a in choices]
            if sum(active)>=2:
                return 2,active
    return -1,[False]*len(choices)


def panel():
    return make_panel(PLAN["namespace"],PLAN["train"],PLAN["dev"],PLAN["test"])


def history_checks():
    a = load(OLD/"revisit/registration.json")
    prev = [prior_panel(), make_panel(a["plan"]["fresh"],1,a["plan"]["fresh_n"],1)]
    prev += [verify_panel(load(HERE/f"runs/pilot-{k}/panel.json")) for k in (1701,1702,1703)]
    p = panel()
    used = {s for section in p["partitions"].values() for s in section}
    require(len(used)==sum(PLAN[k] for k in ("train","dev","test")) and
            used.isdisjoint(label(x) for x in QA),"panel collision")
    require(prev[0]["sha256"]==load(OLD/"registration.json")["panel"] and
            prev[1]["sha256"]==a["fresh_panel"],"historical panel drift")
    for old in prev:
        require(used.isdisjoint(s for seq in old["partitions"].values() for s in seq),"old overlap")
    return [q["sha256"] for q in prev]


def check_prior():
    require(sha(PRIOR)==PLAN["prior_sha256"] and sha(FIT)==PLAN["history_fit_sha256"] and
            load(FIT)["meta"]["weight"]==PLAN["revisit_weight"],"prior or history fit mismatch")
    require(K==S["cells"] and GB*len(REPS)<=PLAN["train"] and E["cap"]==2048,"schedule")


def lock():
    check_prior()
    parent = load(OLD/"registration.json")
    require(parent["interface"]==digest(parent["contract"])==PLAN["prior_interface"],"parent contract")
    return dict(schema=PLAN["schema"],plan=digest(PLAN),parent=parent["interface"],
                prior=sha(PRIOR),history=sha(FIT),panel=panel()["sha256"],
                files={f:sha(HOME/f) for f in CORE} |
                {"two/"+f:sha(TWO/f) for f in ("design.py","design.json","boot.py","revisit.py",
                                             "stats_two.py","audit_two.py")} |
                {"../"+f:sha(HERE/f) for f in ("project.py","resources.py")})


def register(out):
    spec = lock()
    require(digest(contract())==spec["parent"],"pinned two-fight interface drift")
    env = verify_host()
    require(env==load(OLD/"registration.json")["host"],"host drift")
    doc = dict(utc=datetime.now(timezone.utc).isoformat(),plan=PLAN,lock=spec,
               interface=digest(spec),host=env,previous_panels=history_checks(),
               test_episodes=0,overlap=0)
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"registration.json",doc)
    print("Registered",doc["interface"],spec["panel"],doc["utc"],flush=True)


def validated(out,live=True):
    doc = load(out/"registration.json")
    spec = lock()
    require(doc["plan"]==PLAN and doc["lock"]==spec and doc["interface"]==digest(spec) and
            doc["previous_panels"]==history_checks() and not doc["test_episodes"] and
            not doc["overlap"],"experimental drift")
    if live:
        require(verify_host()==doc["host"] and digest(contract())==spec["parent"],"native drift")
    p = panel()["partitions"]
    return doc["interface"], {k:p[k] for k in ("train","dev")}


def cases():
    yield "frozen_0",None,None,"none"
    yield "frozen_h",None,None,"full"
    for rep in REPS:
        for name in ARMS:
            yield f"{name}-{rep}",name,rep,"full" if ARMS[name]["history"] else "none"
        for variant in E["ablations"]:
            yield f"{variant}-{rep}","paired_h",rep,variant


if __name__=="__main__":
    import argparse
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,default=OUT)
    register(arg.parse_args().out)
