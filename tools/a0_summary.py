"""Publish compact numerical A0 evidence or recompute statistics from those exported tables."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from io import StringIO
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
A0 = ROOT/"training/sts2-duo/a0"
sys.path.insert(0, str(A0))
from metrics0 import paired
from common0 import require


PANELS = ("dev", "test", "confirm", "refine")
ARMS = ("focus", "uniform", "no_status", "old_economy", "old_combat", "win_only")
OFF = ("off_reward", "off_treasure", "off_rest", "off_shop", "mask_status", "off_economy", "off_combat")
MAIN = "focus-6201"
FIX = "restricted-6201"
ARMS_R = ("scoped_fit", "guard_equal")
TRIALS = [f"{k}-{r}" for k in ARMS for r in range(6201,6204)]
NAMES = dict(dev=["baseline", *TRIALS, *OFF, *[f"restricted-{r}" for r in range(6201,6204)]],
             test=["baseline", MAIN], confirm=["baseline", MAIN, FIX], refine=["baseline", FIX, *ARMS_R])
MEASURES = ("clear", "floor", "four", "any_elite", "a2")
FIELDS = ("index", "priority", "act", "steps", "choices", "seat0", "seat1", "wins", "elite_wins",
          "boss_wins", "boss_seen", "a3", *MEASURES, "fight4_seen", "fight4_win", "elite_seen",
          "gold", "relic", "left_gold", "left_relic", "picks", "potions", "shop", "camp", "treasure_votes")
META = ("name", "episodes", "steps", "wins", "act2", "act3", "best", "free", "collect", "update",
        "c_updates", "m_updates", "ema")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def table(data):
    it = iter(data)
    first = next(it)
    f = StringIO(newline="")
    out = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
    out.writeheader()
    out.writerow(first)
    out.writerows(it)
    return f.getvalue()


def cohorts():
    models = lambda k: [f"{k}-{i}" for i in range(6201,6204)] if k != "baseline" else [k]*3
    for k in ("baseline", *ARMS[1:]):
        yield "dev", "focus_vs_"+k, models(k), models("focus")
    for k in OFF:
        yield "dev", "retain_vs_"+k, [k], [MAIN]
    for k in ("focus", "baseline"):
        yield "dev", "restricted_vs_"+k, models(k), models("restricted")
    yield "dev", "restricted_vs_off_reward", ["off_reward"], [FIX]
    yield "test", "heldout", ["baseline"], [MAIN]
    yield "confirm", "confirm_repair", [MAIN], [FIX]
    yield "confirm", "confirm_vs_baseline", ["baseline"], [FIX]
    yield "confirm", "confirm_focus", ["baseline"], [MAIN]
    for i, (a, b) in enumerate((("baseline", "guard_equal"), (FIX, "scoped_fit"),
                                ARMS_R, ("baseline", "scoped_fit"))):
        yield "refine", f"refine_{i}", [a], [b]


def seeds(split):
    folder = {"confirm":"scope", "refine":"refine"}.get(split, "")
    panel = read(A0/"evidence"/folder/"panel.json")["partitions"]
    return panel["dev" if split == "dev" else "test"]


def compact(source):
    for split in PANELS:
        for row in rows(source/(split+"-teams.csv")):
            yield dict(panel=split, model=row["model"], seed=row["seed"], trace=row["trace"],
                       **{k:int(row[k]) for k in FIELDS})


def check_row(r):
    require(re.fullmatch("[a-f0-9]{64}", r["trace"]) and r["priority"] in (0, 1) and
            all(type(r[k]) is int and r[k] >= 0 for k in FIELDS), "row types")
    require(r["steps"] == r["seat0"] + r["seat1"] > 0 and r["steps"] >= r["choices"] and
            1 <= r["act"] <= 3 and r["floor"] > 0 and r["clear"] in (0, 1) and
            r["a2"] == int(r["act"] >= 2) and r["a3"] == int(r["act"] >= 3) and
            r["four"] == int(r["wins"] >= 4) and r["any_elite"] == int(r["elite_wins"] > 0) and
            r["any_elite"] <= r["elite_seen"] and r["fight4_win"] <= r["fight4_seen"] and
            r["elite_wins"] + r["boss_wins"] <= r["wins"], "totals or stage")


def rebuild(data, original=None):
    games = {s:defaultdict(list) for s in PANELS}
    for row in data:
        split, model = row["panel"], row["model"]
        require(model in NAMES[split], "unexpected model")
        g = dict(seed=row["seed"], trace=row["trace"], **{k:int(row[k]) for k in FIELDS})
        check_row(g)
        games[split][model].append(g)
    flat = []
    distinct = set()
    for split, arms in games.items():
        panel = seeds(split)
        require(set(panel).isdisjoint(distinct) and len(panel)==len(set(panel)), "seed collision")
        distinct.update(panel)
        for model in NAMES[split]:
            items = arms[model]
            require([x["seed"] for x in items] == panel, "wrong or missing seeds")
            require(len({x["index"] for x in items}) == len(panel), "repeated index")
            cols = ("steps", "clear", "a2", "a3", "boss_seen", "four", "any_elite", "fight4_seen",
                    "fight4_win", "elite_seen", "gold", "left_gold", "relic", "left_relic", "picks",
                    "potions", "shop", "camp", "treasure_votes")
            one = dict(panel=split, model=model, n=len(items),
                       floor=mean(x["floor"] for x in items), best=max(x["floor"] for x in items),
                       **{k:sum(x[k] for x in items) for k in cols})
            if original:
                ref = original["panels"][split][model]
                require(one["floor"] == ref["mean_floor"] and one["best"] == ref["max_floor"] and
                        all(one[k] == ref["totals"][k] for k in cols), "local score mismatch")
            flat.append(one)
    contrasts = []
    for split, key, left, right in cohorts():
        stats = paired([games[split][k] for k in left], [games[split][k] for k in right], MEASURES)
        for metric, v in stats.items():
            if original:
                require(v == original["comparisons"][key]["metrics"][metric], "interval mismatch "+key)
            contrasts.append(dict(panel=split, contrast=key, base=" ".join(left), treatment=" ".join(right),
                                  measure=metric, seeds=v["n_seeds"], repeats=v["replicas"],
                                  before=v["base"], after=v["treatment"], delta=v["change"],
                                  low=v["ci95"][0], high=v["ci95"][1],
                                  by_repeat=" ".join(map(str,v["per_replica"]))))
    return flat, contrasts


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--from-results", type=Path, help="Local A0 results directory, only for a new export")
    p.add_argument("--folder", type=Path, default=ROOT/"docs/results-a0")
    args = p.parse_args()
    out = args.folder
    source = args.from_results
    names = ("teams.csv", "models.csv", "paired.csv", "training.csv")
    identity = out/"sha256.json"
    if source:
        original = read(source/"summary.json")
        data = list(compact(source))
        flat, pairs = rebuild(data, original)
        trains = [{k:r[k] for k in META} for r in original["models"] + original["extra"]["models"]]
        out.mkdir(exist_ok=False, parents=True)
        for name, values in zip(names, (data, flat, pairs, trains), strict=True):
            (out/name).write_text(table(values), encoding="utf-8", newline="\n")
        signatures = {name:digest(out/name) for name in names}
        identity.write_text(json.dumps(signatures, indent=2)+"\n", encoding="utf-8", newline="\n")
    else:
        require({name:digest(out/name) for name in names} == read(identity), "evidence file changed")
        flat, pairs = rebuild(rows(out/"teams.csv"))
        for path, stats in (("models.csv",flat), ("paired.csv",pairs)):
            require((out/path).read_bytes()==table(stats).encode(), "statistical mismatch")
    train = list(rows(out/"training.csv"))
    require(sorted(r["name"] for r in train)==sorted([*TRIALS, *ARMS_R]) and
            all(int(x["episodes"])==288 and re.fullmatch("[a-f0-9]{64}", x["ema"]) for x in train), "training series")
    print("PASS A0", len(train), "training summaries,", sum(x["n"] for x in flat),
          "greedy games,", len(pairs), "paired estimates. Full training and trace audit requires local evidence.")


if __name__ == "__main__":
    run()
