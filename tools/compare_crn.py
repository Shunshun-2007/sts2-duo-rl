"""Read two committed CRN training runs and compare matched trials. Never imports torch or starts a game."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/sts2-duo/route"))
from audit_training import inspect, verify_plan
from campaign import config, digest, load, name, require, REPS
from platform_duo import read_rows


def load_run(folder, arm, rep, contract):
    key = name(arm, rep)
    card = inspect(folder, key, contract, complete=True)
    cfg = config(arm)
    run = folder / "train" / key
    starts, cases = [], []
    for start in range(0, cfg["epochs"], cfg["block"]):
        block = load(run / f"completed-{start:03}.json")
        starts.append({"workers": block["workers"]["Standard"], "ema": block["ema"],
                       "actor": block["current"]})
        for epoch in range(start, start + cfg["block"]):
            rows = read_rows(run / block["dir"] / f"{epoch:03}.jsonl.gz")
            cases.append(rows)
    proof = dict(key=key, init=card["init"], model=card["model"], evidence=card["evidence"],
                 parent=load(run/"final.json")["ema"]["parent"], events=card["events"],
                 alpha=cfg["alpha"], blocks=starts, groups={kind:card["statistics"].get(kind, 0)
                      for kind in ("all_loss", "all_win", "mixed")})
    return proof, cases


def compare(base, other, rep):
    contract = verify_plan(base)
    require(verify_plan(other) == contract, "different campaign")
    a, first = load_run(base, "crn0", rep, contract)
    b, second = load_run(other, "rloo", rep, contract)
    require(a["parent"] == b["parent"] and a["init"] == b["init"], "different starting weights")
    fields = ("index", "lane", "priority", "seed", "initial", "version", "replica", "age", "mode")
    epochs = []
    for i, (left, right) in enumerate(zip(first, second, strict=True), 1):
        same = same_steps = 0
        for u, v in zip(left, right, strict=True):
            require(all(u[k] == v[k] for k in fields), "trial identity mismatch")
            if u["moves"] == v["moves"] and u["trace"] == v["trace"]:
                require(u["steps"] == v["steps"] and u["result"] == v["result"], "inconsistent receipt")
                same += 1
                same_steps += u["steps"]
        epochs.append(dict(epoch=i, teams=len(left), identical=same, identical_steps=same_steps,
                           control_steps=sum(r["steps"] for r in left),
                           treatment_steps=sum(r["steps"] for r in right)))
    totals = {k:sum(d[k] for d in epochs) for k in epochs[0] if k != "epoch"}
    same_workers = all(x["workers"] == y["workers"] for x,y in zip(a["blocks"], b["blocks"], strict=True))
    data = dict(schema="paired-crn/1", contract=contract, control=a, treatment=b, epochs=epochs,
                totals=totals, same_workers=same_workers, same_ema=a["model"] == b["model"],
                all_corrections_zero=b["groups"]["mixed"] == 0)
    return {**data, "sha256": digest(data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True, help="campaign root containing crn0")
    parser.add_argument("--treatment", type=Path, help="campaign root containing rloo, defaults to control")
    parser.add_argument("--rep", type=int, choices=REPS, default=9101)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    proof = compare(args.control, args.treatment or args.control, args.rep)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    with args.result.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(proof, f, indent=2, allow_nan=False)
        f.write("\n")
    print(proof["totals"], "workers matched", proof["same_workers"], "EMA matched", proof["same_ema"],
          "no terminal contrast", proof["all_corrections_zero"])
