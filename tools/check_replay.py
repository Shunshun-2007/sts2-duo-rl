"""Check a local A10 replay against already scored seeds. No games or policy files are loaded."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training/sts2-duo/route"))
from campaign import load, require, sha
from platform_duo import read_rows
from local_review import verify
from compare_scores import confirmed
from merge_duo import portable


def match(folder, report, split, twin=False):
    local = verify(folder)
    require(split in ("dev", "test"), "choose dev or test")
    require(not twin or local["twin"], "two-process replay required")
    manifest = load(report / "files.json")
    mode = local["mode"]
    verified = []
    for model, details in local["runs"].items():
        name = f"scores/{split}-{mode}/{model}.json"
        score = report / name
        require(name in manifest and score.resolve().is_relative_to(report.resolve()) and
                sha(score) == manifest[name], "missing or modified score table for " + model)
        data = confirmed(load(score))
        identity = data["identity"]
        require((identity["mode"], identity["split"], identity["key"], identity["campaign"],
                 identity["policy_sha256"]) ==
                (mode, split, model, local["campaign"], details["policy"]),
                "different mode, experiment, split or policy")
        reference = {g["seed"]: g for g in data["rows"]}
        for g in details["games"]:
            require(g["seed"] in reference, f'{g["seed"]} not in {split}')
            original = reference[g["seed"]]
            require(g["index"] == original["index"],
                    f'{g["seed"]} needs index {original["index"]}, check -Start and seed order')
        for member in (["reference", "two_process"] if local["twin"] else ["reference"]):
            rows = read_rows(folder / model / (member + ".jsonl.gz"))
            for g, row in zip(details["games"], rows, strict=True):
                require(portable(row) == reference[g["seed"]],
                        f'{model} {g["seed"]} {member} differs from existing score')
        verified.extend((model, g) for g in details["games"])
    for key, game in verified:
        print("MATCH", split, mode, key, game["seed"], "floor", game["floor"],
              "decisions", game["steps"], "trace", game["trace"])
    print("PASS", len(verified), "existing scores reproduced. No extra evaluation samples.")
    return len(verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", type=Path, required=True, help="Local play.ps1 output folder")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--twin", action="store_true", help="Reject single-process diagnostics")
    p.add_argument("--report", type=Path, default=ROOT / "docs/results-a10")
    args = p.parse_args()
    match(args.result, args.report, args.split, args.twin)
