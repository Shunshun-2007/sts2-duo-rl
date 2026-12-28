"""Full-run trial registry, independent of the previous short-horizon test seeds."""
from pathlib import Path
import sys
import argparse
import json
from datetime import datetime,timezone

HOME = Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/"credit"))
from base import (HOME as CREDIT,OUT as PREV,PLAN as TRAIN,PRIOR,FIT,SKILL,TWO,HERE,OLD,DIST,
                  ROOT,FLAGS,SRC,ARMS,QA,label,validated,make_panel,panel as short_panel,prior_panel,
                  load,dump,digest,require,sha,cases,verify_host)
from crossover import panel as mix_panel
from exit_fit import new_panel as fit_panel
from loop_correction import panel as erase_panel
from duo_eval import score as skill_score,wire_id,verify_panel,wilson
from project import append,HIDE

OUT = HOME/"evidence"
CASE = "paired_h-4801"
HEAD = PREV/"train"/CASE/"final-ema.pt"
TARGET = "938f4c8420731f99a80befe2646c1aa97804eeae606357564dc2ee7530fb56b2"
ACTOR = "d37048f2b0a303349e3c26a99b32a41b503dc66c7c1d96bb51d6cb0e6273183c"
PLAN = dict(schema="silent-full/1",mode="Standard",ascension=10,characters=["SILENT","SILENT"],
    deployment=CASE,selection="First pre-designated history + paired-credit replica, epoch 16 EMA. No checkpoint selection from complete games.",
    inference="greedy@1",actor="Same fixed encoder and three frozen heads for both seats. One CPU forward per legal request from the first opening decision through the native terminal. No warm-up, rollbacks, branch selection or scripted decisions.",
    history="Previous count coefficient and 15 features, independent per seat. Acknowledge before recording, continuous all run, clear at RESET.",
    scheduler="alternate_on_joint_combat",initial="index mod 2",flags=FLAGS,auto_gold=False,
    namespace="sts2-115-full-a10-silent-paired-4801-01",split="dev",n=2000,
    protocol="h5-4p, manual gold, wire, default native limits (100000 decisions per run, 500 turns in one combat). No battle-count goal or cap.",
    outcome="Only WIN/WIN and LOSS/DEATH are game outcomes. Track all attempts, errors and truncations separately, never change seeds. No blind-test claim.",
    pass_rule="Entering the next act, or native run victory after the last act. Record all boss kills, including double bosses, without treating one final-act kill as victory.",
    floors="Maximum public native TOTAL_FLOOR on acknowledged frames. Act 1 starts at native index 0. ACT_FLOOR and current map coordinate retained separately.",
    evidence="Per-floor and per-combat snapshots, terminal causes, action receipts, native log reconciliation, QA, held-out replays.",
    failure_detail="Classify by last active combat and native room, or by the non-combat action. Track initial encounter lineup and first observed HP at half or less, early single-seat KO, and public pre-terminal state. No inference of specific lethal enemy or card.",
    menu_audit="After three kinds of menu (REWARD, REST, CARD_REWARD), retain the local alternatives. Report explicit proceeds with unclaimed gold only when it was legal. Diagnostic, no behavioral correction.",
    group=50)
LOCKED = ("protocol.py","episode.py","runner.py")
QA_IDS = tuple(range(160,192))


def now():
    return datetime.now(timezone.utc).isoformat()


def panel():
    p = verify_panel(make_panel(PLAN["namespace"],1,PLAN["n"],1))
    old = load(OLD/"revisit/registration.json")["plan"]
    sources = [short_panel(),prior_panel(),mix_panel(),fit_panel(),erase_panel(),
               make_panel(old["fresh"],1,old["fresh_n"],1)]
    sources.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    values = {s for seq in p["partitions"].values() for s in seq}
    require(len(values)==PLAN["n"]+2 and values.isdisjoint(label(q) for q in QA)
            and "9CRED1T28A10" not in values,"overlap with diagnostic episodes")
    for item in sources:
        require(values.isdisjoint(s for seq in item["partitions"].values() for s in seq),
                "overlap with historical panel")
    return p


def actor_sign():
    require(sha(HEAD)==TARGET and sha(PRIOR)==TRAIN["prior_sha256"] and sha(FIT)==TRAIN["history_fit_sha256"],
            "weight change")
    doc = load(HEAD.with_name("final.json"))
    require(doc["ema"]["sha256"]==TARGET and doc["ema"]["fingerprint"]==ACTOR and
            doc["prior"]==TRAIN["prior_actor"] and doc["arm"]=="paired_h" and
            doc["rep"]==4801 and doc["epoch"]==16,"incorrect EMA")
    return dict(prior=TRAIN["prior_actor"],base_file=sha(PRIOR),revisit=TRAIN["revisit_weight"],
                history=sha(FIT),residual=ACTOR,residual_file=TARGET)


def contract(live=True):
    parent,_ = validated(PREV,live=live)
    host = load(PREV/"registration.json")["host"]
    old = load(OLD/"registration.json")["contract"]
    files = {x:sha(HOME/x) for x in LOCKED}
    files.update({"credit/"+x:sha(CREDIT/x) for x in ("streams.py","residual.py","base.py","experiment.py","plan.json")})
    for x,expected in old["files"].items():
        if x in ("schema.py","proto.py") and not live:
            files["parent/"+x] = expected
            continue
        file = next((p/x for p in (HERE,TWO,SKILL/"scripts",SRC/"py/spire") if (p/x).exists()),None)
        require(file and sha(file)==expected,"dependency drift "+x)
        files["parent/"+x] = expected
    host_hash = old["host"]
    if live:
        require(host_hash==sha(DIST/"dist.json"),"host manifest mismatch")
    return dict(parent=parent,host=host,host_manifest=host_hash,actor=actor_sign(),plan=PLAN,
                files=files,panel=panel()["sha256"])


def verified(out=OUT,live=False):
    doc = load(out/"registration.json")
    p = load(out/"panel.json")
    require(verify_panel(p)==panel(),"panel drift")
    c = contract(live)
    require(doc["identity"]==c and doc["interface"]==digest(c),"full-run registry drift")
    return doc,p


def digests(c):
    return dict(game_sha256=c["host"]["sts2_sha256"],host_sha256=c["host_manifest"],
                interface_sha256=digest(c),policy_sha256=digest(c["actor"]))


def skill_row(info,doc,p):
    return dict(mode="Standard",ascension=10,characters=["SILENT","SILENT"],method="greedy@1",
                split=PLAN["split"],panel_sha256=p["sha256"],scope="seat_local",search=False,
                forced_hp=False,auto_gold=False,auto_single=False,team_votes=False,undo_end_turn=False,
                fallback=False,hidden=False,trained=True,diagnostic=False,shared_policy=True,n_actors=2,
                scheduler=PLAN["scheduler"],first_priority=info["priority"],seed=info["seed"],trial=0,
                result=info["result"],sampling_pair=None,**digests(doc["identity"]))


def register(out,proof):
    q = contract()
    qa = load(proof)
    require(qa["identity"]==digest(q) and qa["clean"] and qa["seeds"]==len(QA_IDS)
            and qa["replayed"]>=4,"clean isolated QA required")
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"panel.json",panel())
    dump(out/"registration.json",dict(identity=q,interface=digest(q),utc=now(),qa=sha(proof)))
    print("Registered",digest(q),q["panel"],PLAN["n"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--qa",type=Path,default=HOME/"qa/summary.json")
    a = ap.parse_args()
    register(a.out,a.qa)
