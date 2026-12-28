"""Preregistered same-seed card credit on a fresh, disjoint Standard A10 panel."""
from stock_spec import (BASE, PLAN, Path, QA_SEEDS, normalized, load, dump, digest, sha, require,
                        p, QA, label, HERE, EVID, now, contract, verify_ema, seeds as stock_seeds,
                        register, atomic, make_panel, verify_panel, panel)
from stock_scoring import verify_native, agreement
from functools import lru_cache
from statistics import mean
from collections import Counter, defaultdict
from platform_duo import write_rows, read_rows, brief
from analyze import check
from metrics0 import paired
import math

HOME = Path(__file__).resolve().parent
BASELINE = "full-9101"
STREAMS = (9801, 9802, 9803)
METHODS = ("across", "within")
NAMES = (BASELINE, *(f"{k}-{r}" for r in STREAMS for k in METHODS))
FILES = ("pick_plan.py", "pick_model.py", "pick_study.py", "pick_report.py")
STUDY = dict(name="duo-a10-card-rloo-20261228-01", game="0.115.0", seats=PLAN["seats"],
    mode="Standard", ascension=10, scheduler=PLAN["scheduler"], parent=BASELINE,
    streams=list(STREAMS), methods=list(METHODS), epochs=16, block=4, seeds=8, lanes=4,
    root=1280597, dev=96, test=192, temperature=1.7, passes=6, clip=.20, kl=.025, cap=6.,
    lr_key=.12, lr_features=.035, ema=.55, grad=.75,
    training="All actions greedy except eligible CARD_REWARD menus. Four independent draws per seed, "
             "same reset, seat priority and shared parent. PPO of the full team's return. "
             "across uses the other seven seeds as baseline. within uses the other three lanes. "
             "No selection of the best lane or training with test replays.",
    utility="(10 * WIN + 3 * (highest_act - 1) + fights_won + elites_won + 2 * bosses_won) / 3",
    selection="Final EMA after epoch 16 only, all arms, no test tuning. Card residual only.",
    primary="One natural WIN per seed at greedy@1. Contrast within minus across on the test panel.",
    secondary="Exploratory floor, four wins, elite, boss, Act 2, skips and card choices. "
              "Pair by game seed and average three streams before resampling. One frozen parent.")


def ids(rep, epoch):
    require(rep in STREAMS and 0 <= epoch < STUDY["epochs"], "training slice")
    first = (STREAMS.index(rep)*STUDY["epochs"] + epoch)*STUDY["seeds"]
    return list(range(first, first + STUDY["seeds"]))


def keys(split):
    require(split in ("dev", "test"), "split")
    return NAMES if split == "test" else NAMES[:3]


@lru_cache(None)
def partition():
    n = len(STREAMS)*STUDY["epochs"]*STUDY["seeds"]
    data = verify_panel(make_panel(STUDY["name"], n, STUDY["dev"], STUDY["test"]))
    values = {s for group in data["partitions"].values() for s in group}
    require(len(values) == n+STUDY["dev"]+STUDY["test"] and
            values.isdisjoint((*QA_SEEDS, *map(label,QA), "9CRED1T28A10")), "repeated seed")
    old = load(p.OLD/"revisit/registration.json")["plan"]
    prev = [stock_seeds(), panel(), p.short_panel(), p.prior_panel(), p.mix_panel(), p.fit_panel(),
            p.erase_panel(), p.panel(), make_panel(old["fresh"],1,old["fresh_n"],1), load(EVID/"panel.json"),
            make_panel("duo-a0-scoped-20261228-01",1,1,192), make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    prev.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require(all(values.isdisjoint(s for group in d["partitions"].values() for s in group) for d in prev),
            "old panel reused")
    return data


def design(parent):
    identity, _, build = contract()
    w = verify_ema(parent/"train"/BASELINE, BASELINE, identity)
    doc = dict(schema="paired-card-credit/1", plan=STUDY, campaign=identity, parent=w["model"],
               sources={k:normalized(HOME/k) for k in FILES},
               auxiliary={k:normalized(BASE/k) for k in ("stock_spec.py","stock_scoring.py","audit_play.py")},
               panel=partition()["sha256"], host=digest(build["contract"]))
    return doc, build


def utility(r):
    return (10*int(r["result"]=="win")+3*(r["highest_act"]-1)+r["fights_won"]+
            r["elites_won"]+2*r["bosses_won"])/3


def credit(rows, method):
    """One scalar per sampled team. No conditioning on acceptance or length of the trajectory."""
    groups = defaultdict(list)
    for j, r in enumerate(rows):
        require(r["method"]=="sample" and r["split"] in ("train","qa") and not r["retry"] and
                r["priority"] == r["index"] % 2, "not a training lane")
        k = (r["seed"],r["index"],r["priority"],r["initial"],r["mode"],r["ascension"],r["replica"],r["version"])
        groups[k].append(j)
    require(method in METHODS and len(groups)==len({r["seed"] for r in rows})>1 and
            all(len(g)==STUDY["lanes"] and {rows[j]["lane"] for j in g}==set(range(STUDY["lanes"]))
                for g in groups.values()), "partial or mispaired team group")
    y = list(map(utility, rows))
    z = [0.]*len(rows)
    varying = 0
    for group in groups.values():
        varying += int(len({y[j] for j in group}) > 1)
        for j in group:
            peers = ([i for i in group if i != j] if method=="within" else
                     [i for i in range(len(rows)) if i not in group])
            z[j] = y[j] - mean(y[i] for i in peers)
        if method=="within":
            require(abs(sum(z[i] for i in group)) < 1.e-6, "leave-one-out credit")
    require(abs(sum(z)) < 1.e-6 and all(math.isfinite(v) for v in z), "credit mass")
    return z, dict(groups=len(groups), varying=varying, returns=y, credit=z)


def validate(rows, split, rep, epoch, indices):
    train = split in ("train","qa")
    pairs = [(i,l) for i in indices for l in range(STUDY["lanes"] if train else 1)]
    require([(r["index"],r["lane"]) for r in rows] == pairs, "incomplete batch")
    seeds = QA_SEEDS if split=="qa" else partition()["partitions"][split]
    for r in rows:
        check(r)
        require(r["seed"]==seeds[r["index"]] and r["priority"]==r["index"]%2 and r["split"]==split and
                r["characters"]==STUDY["seats"] and r["mode"]=="Standard" and r["ascension"]==10 and
                not r["age"] and not r["prefix_actions"] and not r["retry"] and
                r["replica"]==rep and r["version"]==epoch and r["method"]==("sample" if train else "greedy") and
                r["result"] in ("win","loss"), "unexpected run")
        choices = [m for m in r["menu"] if m["kind"]=="CARD_REWARD" and m["n"]>1 and
                   any(s.startswith("PICK_OFFER_CARD/") for s in m["options"]) and
                   all(s.startswith(("PICK_OFFER_CARD/", "CHOOSE_OPTION/CARD_REWARD_ALT/")) for s in m["options"])]
        first = choices[0] if choices else None
        expected = digest([r["moves"][:first["step"]],first["seat"],first["options"]]) if first else r["trace"]
        require(expected==r["first_menu"] and len(choices)==r["choice_count"] and
                sum(m["move"].startswith("PICK_OFFER_CARD/") for m in choices)==r["taken"], "menu routing")
    if train:
        credit(rows,"within")
        for group in range(0,len(rows),STUDY["lanes"]):
            team = rows[group:group+STUDY["lanes"]]
            # No independently randomized decision before the first eligible menu.
            require(len({r["first_menu"] for r in team})==1, "initial greedy prefix differs")
