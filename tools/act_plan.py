"""Preregister the training procedure separately from the frozen bank and final blind test."""
from act_base import (ROOT, TOOL, ROUTE, BATCH, REG, load, plan, normalized, require,
                      digest, atomic, now, SIZES)
import argparse

TRAIN_FILE = ROOT/"docs/evidence/acts-training-v2.json"
STREAMS = (9901,9902,9903)
ROOT_RNG = 67192003
BANK = 1024
BLOCK = 4
SCOUT = 128
MAX_SCOUT = 1024
EPOCHS = {"climb":48,"boss":56,"early":24}
LANES = {"climb":1,"boss":3,"early":4}
GROUPS = {"climb":12,"boss":4,"early":3}
MODULES = ("act_model","act_controller","act_roll","act_credit","act_ppo","act_plan","act_train")


def climb_ids(rep,epoch):
    n = GROUPS["climb"]
    start = BANK+(STREAMS.index(rep)*EPOCHS["climb"]+epoch)*n
    require(0<=epoch<EPOCHS["climb"] and start+n<=3072,"bad climb assignment")
    return list(range(start,start+n))


def scout_ids(rep,j):
    start = 3072+MAX_SCOUT*STREAMS.index(rep)+BATCH*j
    require(0<=j<MAX_SCOUT//BATCH and start+BATCH<=SIZES["train"],"bad scout assignment")
    return list(range(start,start+BATCH))


def spec():
    return dict(schema="acts-learning/2",streams=list(STREAMS),root=ROOT_RNG,bank=BANK,block=BLOCK,
                supersedes=load(ROOT/"docs/evidence/acts-training.json")["identity"],
                scout=SCOUT,max_scout=MAX_SCOUT,epochs=EPOCHS,lanes=LANES,groups=GROUPS,
                assignment="Disjoint 576 fresh training seeds per climb run starting at 1024. "
                    "Boss starts from the merged bank and this stream's climb games. "
                    "Use the first 128 new greedy general+boss training games per stream starting at "
                    "3072+1024*stream_index. If there are no Act 2 encounters across all sources, "
                    "extend in 128-game blocks, at most 1024 scouts. Stop without training if still empty.",
                targets="Climb learns before the Act 1 boss. Both specialists start from its final EMA. "
                    "Boss targets the Act 1 boss. Early targets the first two Act 2 combat encounters. "
                    "Sample up to the fixed number of unique seeds uniformly per update and one prefix "
                    "per seed, with replacement across updates. Independent seat and lane Gumbel streams. "
                    "Re-enact accepted native actions from the original RESET up to the target. "
                    "Match all observations/actions, scheduling and target legality. Keep every attempt.",
                credit="Clipped PPO, public ridge critics for the current round and later payoff. "
                    "Matched specialists additionally compare each attempt to the other lanes of its prefix. "
                    "Credit is given once per accepted team decision. Greedy merged policy outside the target.",
                deployment="Shared parent, potion and card adjustments frozen. The general correction applies "
                    "to Act 1 and the first two encounters of Act 2. Specialists replace the corresponding "
                    "general correction only. Later encounters revert to the merged policy.",
                selection="Keep all final EMAs. Development may motivate a new registered study. "
                    "No testing before a separate model, analysis and test-size lock.")


def training(write=False):
    bank = plan()
    d = dict(spec=spec(),bank=bank["identity"],sources={f.name:normalized(f) for f in (
        *(TOOL/(m+".py") for m in MODULES), ROUTE/"stock_train.py",ROUTE/"stock_scoring.py",
        ROUTE/"shared_duo.py", ROUTE.parent/"a0/visible.py", ROUTE.parent/"tokens.py",
        ROUTE.parent/"two/pool.py", ROUTE.parent/"two/rollout.py")})
    if write and not TRAIN_FILE.exists():
        atomic(TRAIN_FILE,dict(utc=now(),identity=digest(d),design=d))
    r = load(TRAIN_FILE)
    require(r["identity"]==digest(d) and r["design"]==d,"changed training plan, records or source")
    return r,bank


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reserve",action="store_true")
    print(training(p.parse_args().reserve)[0]["identity"])
