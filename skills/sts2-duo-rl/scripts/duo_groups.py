"""Measure the sparsity of leave-one-out credit on QA seeds. No training/benchmark."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import subprocess
import sys

from duo_math import relative_team_credit, require
from duo_probe import BUILD, FLAGS, SMOKE_BASE


def report(lanes):
    k = len(lanes)
    require(k >= 2, "multiple independent lanes required")
    n = lanes[0]["runs"]
    mode = lanes[0]["mode"]
    require(1 <= n <= 256 and mode in ("Standard", "Dread"), "wrong diagnostic scope")
    require(len(set(d["policy_seed"] for d in lanes)) == k, "reused actor sampler root")
    for d in lanes:
        require(d["diagnostic"] and not d["trained"] and d["flags"] == FLAGS
                and d["game_sha256"] == BUILD and d["mode"] == mode and d["ascension"] == 10
                and d["characters"] == ["SILENT", "SILENT"] and d["runs"] == len(d["episodes"]) == n,
                "mixed or incomplete diagnostic")
        for field in ("manifest_sha256", "weights_sha256", "policy", "numpy", "python"):
            require(d[field] == lanes[0][field], "mismatched " + field)
        for i, row in enumerate(d["episodes"]):
            require(row["qa_seed"] == str(SMOKE_BASE + i) and row["first_priority"] == i % 2
                    and row["result"] in ("WIN", "DEATH"), "misaligned, stale or corrupt lane")
    by_seed = list(zip(*(d["episodes"] for d in lanes), strict=True))
    def summarize(fn):
        mat = [[int(fn(r)) for r in rows] for rows in by_seed]
        credits = [relative_team_credit(x) for x in mat]
        require(all(abs(sum(x)) < 1.e-9 for x in credits), "LOO identity")
        hist = Counter(sum(x) for x in mat)
        return dict(positive_attempts=sum(map(sum, mat)), mixed_seed_groups=sum(0 < sum(x) < k for x in mat),
                    all_negative_groups=hist[0], all_positive_groups=hist[k],
                    positive_trials_by_group={str(i): hist[i] for i in range(k+1)},
                    mean_absolute_credit=statistics.fmean(abs(x) for group in credits for x in group))
    return dict(mode=mode, diagnostic=True, trained=False, groups=n, k=k, team_attempts=n*k,
                manifest_sha256=lanes[0]["manifest_sha256"], shared_weights=lanes[0]["weights_sha256"],
                policy_roots=[d["policy_seed"] for d in lanes],
                first_combat=summarize(lambda x: x["first_combat_won"]),
                at_least_two_combats=summarize(lambda x: x["combats_won"] >= 2),
                at_least_three_combats=summarize(lambda x: x["combats_won"] >= 3),
                whole_run=summarize(lambda x: x["result"] == "WIN"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dist", type=Path, required=True)
    p.add_argument("--checkout", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new QA directory")
    p.add_argument("--runs", type=int, default=8, help="QA seed groups per mode")
    p.add_argument("--lanes", type=int, choices=(2, 4, 8), default=4)
    args = p.parse_args()
    require(1 <= args.runs <= 256, "QA panel size")
    args.out.mkdir(parents=True, exist_ok=False)
    paths = []
    for lane in range(args.lanes):
        dest = args.out / f"lane-{lane}"
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("duo_probe.py")), "--dist",
               str(args.dist), "--out", str(dest), "--runs", str(args.runs), "--check-frames",
               "0", "--policy-seed", str(63000 + lane), "--verify-all"]
        if args.checkout:
            cmd.extend(["--checkout", str(args.checkout)])
        subprocess.run(cmd, check=True)
        paths.append(dest)
    data = [report([json.loads((d / (m + ".json")).read_text(encoding="utf-8")) for d in paths])
            for m in ("Standard", "Dread")]
    (args.out / "sparsity.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("PASS: QA signal-density experiment, no benchmark or updates")


if __name__ == "__main__":
    main()
