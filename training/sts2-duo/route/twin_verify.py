"""Portable cross-check of twin receipts. Does not need an installed game, Torch or a GPU."""
import argparse
import json
import math
import re
from collections import Counter
from campaign import MODES, QA_SEEDS, Path, digest, parse, require, verify_ema


def natural(x):
    return type(x) is int and x >= 0


def finite(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def check_proof(d, models=None):
    key = d["key"]
    parse(key)
    n = d["games_per_mode"]
    require(d["schema"] == "local-seat-v1" and d["live"] is False and d["steam"] is False and
            d["transport"] == "local stdio with a single native host" and
            d["checks"] == ["misrouted", "stale", "extra_field"] and
            natural(n) and 0 < n <= len(QA_SEEDS) and set(d["results"]) == set(MODES) and
            all(re.fullmatch("[a-f0-9]{64}", d[k]) for k in ("campaign", "policy")), "scope or schema")
    linked = False
    if key != "prior" and models is not None:
        meta = verify_ema(models / key, key, d["campaign"])
        expected = digest(dict(menu=meta["prior"], head=meta["head"], prior=d["campaign"],
                               model=meta["model"], gate=meta["cfg"]["gate"]))
        require(d["policy"] == expected, "weights differ from receipt")
        linked = True
    summary = dict(key=key, file_checked=linked, games_per_mode=n, modes={}, seats=[])
    counts = [0, 0]
    for mode in MODES:
        a, b = d["results"][mode]
        require((a["label"], b["label"]) == ("reference", "two_process") and
                a["rows"] == b["rows"] and len(a["rows"]) == n and
                a["native"] == b["native"] and len(a["native"]) == 1, "trace or native divergence")
        prompts = Counter()
        wins = steps = battle_steps = 0
        calls = [0, 0]
        for i, r in enumerate(a["rows"]):
            require((r["index"], r["seed"], r["mode"]) == (i, QA_SEEDS[i], mode) and
                    re.fullmatch("[0-9a-f]{64}", r["trace"]) and r["reason"] in ("WIN", "DEATH") and
                    natural(r["steps"]) and r["steps"] > 0 and r["highest_act"] in (1, 2, 3) and
                    natural(r["highest_floor"]) and r["highest_floor"] > 0 and
                    all(natural(r[k]) for k in ("bosses_won", "fights_won", "elites_won")) and
                    r["fights_won"] >= r["elites_won"] + r["bosses_won"], "non-QA or incomplete team")
            combat, menu = r["actions"]
            p = r["prompts"]
            # CARD_SELECT can be in a fight or outside one. Stage is the policy routing signal.
            require(len(combat) == len(menu) == 2 and all(natural(x) for x in combat + menu) and
                    sum(combat) >= p.get("COMBAT", 0) and sum(menu) + sum(combat) == r["steps"] and
                    all(natural(x) for x in p.values()) and sum(p.values()) == r["steps"], "action accounting")
            prompts.update(p)
            steps += r["steps"]
            battle_steps += sum(combat)
            wins += r["reason"] == "WIN"
            for seat in range(2):
                calls[seat] += combat[seat] + menu[seat]
        native = dict.fromkeys(("caps", "aborts", "abandoned", "errors", "debug", "refused",
                                "order", "choice_order", "unmapped", "overflows", "unknown"), 0)
        native.update(mode=mode, teams=n, wins=wins, deaths=n-wins, decisions=steps)
        require(a["native"][0] == native and min(calls) > 0, "native counters")
        for group in (a, b):
            t = group["timing"]
            require(t["episodes"] == n and t["events"] == t["with_prefix"] == steps and
                    t["batches"] == {"1": steps} and finite(t["wall_s"]) and t["wall_s"] > 0 and
                    math.isclose(t["events_s"] * t["wall_s"], steps, rel_tol=1.e-6), "timing")
        require(a["timing"]["eligible"] == b["timing"]["eligible"], "candidate count drift")
        counts = [x+y for x, y in zip(counts, calls)]
        summary["modes"][mode] = dict(teams=n, decisions=steps, by_seat=calls,
                                      combat=battle_steps, menu=steps-battle_steps,
                                      prompts=prompts, digest=digest(a["rows"]),
                                      decisions_per_s=[round(r["timing"]["events_s"], 2) for r in (a, b)])
    require(len(d["clients"]) == 2, "missing seat")
    for i, c in enumerate(d["clients"]):
        times = c["latency_ms_p50_p95_p99"]
        require(c["seat"] == i and c["calls"] == counts[i] and
                natural(c["projection_bytes"]) and c["projection_bytes"] > counts[i] and
                len(times) == 3 and all(finite(t) for t in times) and sorted(times) == times, "seat counter")
        summary["seats"].append(dict(seat=i, calls=counts[i], p50_p95_p99_ms=[round(t, 3) for t in times]))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--models", type=Path, help="Folder containing <key>/final.json and final-ema.pt")
    parser.add_argument("--compare", action="store_true", help="Same model, modes and QA panel across computers")
    args = parser.parse_args()
    first = None
    for path in args.inputs:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
        proof = check_proof(d, args.models)
        if args.compare:
            identity = [d["key"], d["campaign"], d["policy"], [proof["modes"][m]["digest"] for m in MODES]]
            if first is not None:
                require(identity == first, "mismatched policies, QA coverage or traces between computers")
            first = identity
        print(json.dumps(proof, ensure_ascii=False))
    require(not args.compare or len(args.inputs) >= 2, "specify two or more proofs to compare")
    print("PASS offline QA receipts. Re-run Twin for a fresh execution check.")


if __name__ == "__main__":
    main()
