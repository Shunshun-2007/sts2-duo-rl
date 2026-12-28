"""Seed registry and strict paired team evaluator. Standard library only.
See references/evaluation.md for schemas. One input row = one full TEAM attempt.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
LIMIT = 34 ** 12
SPLITS = ("train", "dev", "test")
MODES = ("Standard", "Dread")
METHODS = {"greedy@1": 1, "sampled_pass@8": 8}
DIGEST = re.compile(r"[0-9a-f]{64}")
# The probe has its own reserved labels. All training and benchmark seeds stay out.
QA = range(13_661_170_750_181_222, 13_661_170_750_181_222 + 256)


def need(ok, text):
    if not ok:
        raise ValueError(text)


def strict_json(raw, *, root=dict):
    def record(pairs):
        obj = {}
        for key, value in pairs:
            need(key not in obj, f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def number(text):
        value = float(text)
        need(math.isfinite(value), "nonfinite JSON number")
        return value

    data = json.loads(raw, object_pairs_hook=record, parse_constant=number, parse_float=number)
    need(type(data) is root, f"expected a JSON root of type {root.__name__}")
    return data


def label(code):
    need(type(code) is int and 0 <= code < LIMIT, "seed must fit the 12-character base-34 codec")
    out = ""
    for _ in range(12):
        code, r = divmod(code, 34)
        out = ALPHABET[r] + out
    return out


def wire_id(token):
    need(type(token) is str and len(token) == 12 and all(c in ALPHABET for c in token),
         "expected canonical 12-character seed without I/O, whitespace or case aliases")
    value = 0
    for c in token:
        value = value * 34 + ALPHABET.index(c)
    return value


def sampler_pair(token, trial):
    """Paired, private policy stream IDs, small enough for JSON number round trips."""
    wire_id(token)
    need(type(trial) is int and 0 <= trial < 8, "bad trial")
    return [int.from_bytes(hashlib.sha256(
        f"duo-eval-streams-v1/{token}/{trial}/{seat}".encode()).digest()[:6], "big")
        for seat in (0, 1)]


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_panel(panel):
    need(panel.get("schema") == "sts2-duo-panel/1", "panel version")
    need(isinstance(panel.get("namespace"), str) and panel["namespace"].strip(), "missing namespace")
    body = {k: v for k, v in panel.items() if k != "sha256"}
    need(panel.get("sha256") == fingerprint(body), "panel was edited")
    parts = panel["partitions"]
    need(set(parts) == set(SPLITS), "missing or unknown split")
    used = set()
    for part in SPLITS:
        need(isinstance(parts[part], list) and parts[part], "empty partition")
        for token in parts[part]:
            code = wire_id(token)
            need(code not in used and code not in QA, "duplicate, split overlap or QA seed")
            used.add(code)
    return panel


def make_panel(namespace, train, dev, test):
    need(namespace.strip() and all(type(n) is int and n > 0 for n in (train, dev, test)),
         "name and positive split sizes required")
    parts = {}
    # Stable split-specific streams. Increase train size without moving dev/test.
    for split, count in zip(SPLITS, (train, dev, test)):
        labels = []
        for i in range(count):
            key = ("sts2-duo-1/" + namespace + "/" + split + "/" + str(i)).encode()
            labels.append(label(int.from_bytes(hashlib.sha256(key).digest(), "big") % LIMIT))
        parts[split] = labels
    panel = dict(schema="sts2-duo-panel/1", namespace=namespace, partitions=parts)
    panel["sha256"] = fingerprint(panel)
    return verify_panel(panel)


def wilson(wins, n):
    need(n > 0 and 0 <= wins <= n, "bad binomial counts")
    z = 1.959963984540054
    p = wins / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    error = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [max(0., center-error), min(1., center+error)]


def paired_ci(a, b, samples=5000):
    """Resample paired team-seed differences. b - a; no inference across modes."""
    need(len(a) == len(b) and a, "need aligned panels")
    hist = Counter(y - x for x, y in zip(a, b))
    n = len(a)
    rng = random.Random(12053)
    # Categorical bootstrap of {-1,0,1} pairs; do not pool the 8 lanes.
    draws = sorted(sum(rng.choices((-1, 0, 1), weights=[hist[-1], hist[0], hist[1]], k=n))/n
                   for _ in range(samples))
    return {"change_b_minus_a": (hist[1]-hist[-1])/n, "improved": hist[1],
            "regressed": hist[-1], "unchanged": hist[0],
            "bootstrap95": [draws[int(.025*samples)], draws[math.ceil(.975*samples)-1]]}


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield strict_json(line)


def score(rows, panel, split, mode, method):
    verify_panel(panel)
    need(split in ("dev", "test") and mode in MODES and method in METHODS, "bad scope")
    tokens = panel["partitions"][split]
    first = {s: i % 2 for i, s in enumerate(tokens)}
    allow, k = set(tokens), METHODS[method]
    grouped = defaultdict(dict)
    run_sign = None
    invalid, counts = [], Counter()
    contract = dict(mode=mode, ascension=10, characters=["SILENT", "SILENT"], method=method,
                    split=split, panel_sha256=panel["sha256"], scope="seat_local",
                    search=False, forced_hp=False, auto_gold=False, auto_single=False,
                    team_votes=False, fallback=False, hidden=False, trained=True,
                    shared_policy=True, n_actors=2, undo_end_turn=False, diagnostic=False,
                    scheduler="alternate_on_joint_combat")
    for line, row in enumerate(rows, 1):
        for field, expected in contract.items():
            x = row.get(field)
            need(type(x) is type(expected) and x == expected, f"row {line}: wrong or absent {field}")
        sig = tuple(row[f] for f in ("game_sha256", "host_sha256", "interface_sha256", "policy_sha256"))
        need(all(isinstance(x, str) and DIGEST.fullmatch(x) for x in sig), "invalid build/policy digest")
        if run_sign is None:
            run_sign = sig
        need(sig == run_sign, "mixed policy, host, game or interface")
        token, trial, result = row["seed"], row["trial"], row["result"]
        wire_id(token)
        need(token in allow, "wrong seed split")
        need(type(row.get("first_priority")) is int and row["first_priority"] == first[token],
             "missing or biased initial priority")
        need(type(trial) is int and 0 <= trial < k and trial not in grouped[token],
             "duplicate or invalid team attempt")
        need(result in ("win", "loss", "cap", "abort", "desync", "invalid"), "unrecognized result")
        counts[result] += 1
        if result not in ("win", "loss"):
            invalid.append((token, trial, result))
        if k > 1:
            samplers = row["sampling_pair"]
            need(type(samplers) is list and all(type(x) is int for x in samplers)
                 and samplers == sampler_pair(token, trial), "wrong actor stream IDs")
        else:
            need(row.get("sampling_pair") is None, "greedy result cannot use sampling")
            samplers = []
        grouped[token][trial] = (result == "win", samplers)
    missing = len(tokens)*k - sum(len(g) for g in grouped.values())
    if missing or invalid:
        reason = f"incomplete panel, {missing} missing" if missing else "unclean evaluation"
        raise ValueError(f"{reason}, withhold benchmark. Counts {dict(counts)}, first invalid {invalid[:3]}")
    if k > 1:
        ids = [s for g in grouped.values() for _, samplers in g.values() for s in samplers]
        need(len(set(ids)) == len(ids), "reused actor sampler within a panel")
    vector = [int(any(w for w, _ in grouped[t].values())) for t in tokens]
    wins, n = sum(vector), len(tokens)
    return dict(mode=mode, split=split, method=method, panel_sha256=panel["sha256"],
                policy_sha256=run_sign[3], game_sha256=run_sign[0], host_sha256=run_sign[1],
                interface_sha256=run_sign[2], team_attempts=n*k, independent_seed_groups=n,
                successful_seeds=wins, rate=wins/n, wilson95=wilson(wins, n),
                attempt_results=dict(counts)), vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    x = sub.add_parser("panel")
    x.add_argument("--namespace", required=True)
    x.add_argument("--train", type=int, default=4096)
    x.add_argument("--dev", type=int, default=256)
    x.add_argument("--test", type=int, default=2000)
    x.add_argument("--out", type=Path, required=True)
    x = sub.add_parser("score")
    x.add_argument("--panel", type=Path, required=True)
    x.add_argument("--split", choices=["dev", "test"], required=True)
    x.add_argument("--mode", choices=MODES, required=True)
    x.add_argument("--method", choices=METHODS, required=True)
    x.add_argument("--rows", type=Path, required=True)
    x.add_argument("--compare", type=Path, help="optional B, same protocol; report B minus A")
    opt = p.parse_args()
    if opt.command == "panel":
        panel = make_panel(opt.namespace, opt.train, opt.dev, opt.test)
        with opt.out.open("x", encoding="utf-8") as dst:
            json.dump(panel, dst, ensure_ascii=False, indent=2)
        print(panel["sha256"])
        return
    args = (strict_json(opt.panel.read_text(encoding="utf-8-sig")), opt.split, opt.mode, opt.method)
    a, va = score(read_rows(opt.rows), *args)
    result = {"A": a}
    if opt.compare:
        b, vb = score(read_rows(opt.compare), *args)
        need(all(a[key] == b[key] for key in ("game_sha256", "host_sha256", "interface_sha256")),
             "incomparable builds")
        need(a["policy_sha256"] != b["policy_sha256"],
             "same policy digest, audit reproducibility separately from comparing two policies")
        result.update(B=b, paired=paired_ci(va, vb))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
