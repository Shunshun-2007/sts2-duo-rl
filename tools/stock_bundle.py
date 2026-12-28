"""Verify the six published stock adjustments offline. Import into a local study only on request."""
import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
ROUTE = ROOT / "training/sts2-duo/route"
sys.path.insert(0, str(ROUTE))
from campaign import load, digest, normalized, require, sha, verify_ema
from stock_spec import KEYS, PARENT, SCRIPTS, SPEC, seeds

BUNDLE = ROOT / "models/stock"


def fingerprint(actor):
    require(set(actor) == {"item", "weights", "model"}, "unexpected stock parameters")
    h = hashlib.sha256()
    for name, width in (("item", 512), ("weights", 24)):
        h.update(name.encode())
        matrix = actor[name]
        require(len(matrix) == 4, "four stock actions required")
        for row in matrix:
            require(len(row) == width and all(type(x) in (int,float) and math.isfinite(x)
                    and abs(x) < 100 for x in row), "malformed stock parameter")
            h.update(struct.pack(f"<{width}f", *row))
    require(h.hexdigest() == actor["model"], "stock parameter digest")
    return h.hexdigest()


def verify_item(data, key, identity):
    require(set(data) == {"schema","final","training"} and data["schema"] == "consumables/1",
            "wrong exchange format")
    card, final = data["training"], data["final"]
    require(card["key"] == final["key"] == key and card["identity"] == final["identity"] == identity
            and card["evidence"] == final["evidence"], "wrong study or record")
    counts, series = card["counts"], card["series"]
    require(len(series) == SPEC["epochs"] and counts["games"] == SPEC["teams"] * SPEC["epochs"]
            and all(r["epoch"] == i and r["batch"]["n"] == SPEC["teams"]
                    for i,r in enumerate(series,1)), "incomplete training")
    require(fingerprint(final["actor"]) == series[-1]["ema"] == card["ema"], "unknown model")
    for field, expected in (("events", sum(r["rates"]["events"] for r in series)),
                            ("eligible", sum(r["valid"] for r in series)),
                            ("updates", sum(r["updates"] for r in series)),
                            ("successful", sum(r["ledger"].get("removed_use",0) for r in series))):
        require(counts[field] == expected, "stock training counts")
    return dict(key=key, model=card["ema"], episodes=counts["games"], steps=counts["events"],
                eligible=counts["eligible"], used=counts["successful"], updates=counts["updates"],
                seconds=card["seconds"])


def verify(folder=BUNDLE, check_scores=False):
    index = load(folder/"index.json")
    design, files = index["design"], index["sha256"]
    require(index["schema"] == "duo-stock-actors/1" and set(files) == set(KEYS[1:])
            and {x.name for x in folder.iterdir()} == {"index.json", *(k+".json" for k in files)},
            "incomplete stock release")
    require(design["spec"] == SPEC and design["panel"] == seeds()["sha256"]
            and design["sources"] == {k:normalized(ROUTE/k) for k in SCRIPTS}
            and design["scoring"] == {k:normalized(ROUTE/k) for k in
                                       ("audit_play.py","merge_duo.py","compare_scores.py")},
            "stock design changed")
    campaign = load(ROOT/"models/a10/index.json")["identity"]
    parent = verify_ema(ROOT/"models/a10"/PARENT, PARENT, campaign)
    require(design["campaign"] == campaign and design["parent"] == parent["model"],
            "different parent actor")
    identity = digest(design)
    cards = []
    for key in KEYS[1:]:
        f = folder/(key+".json")
        require(f.stat().st_size <= 2**20 and sha(f) == files[key], "stock file digest")
        cards.append(verify_item(load(f), key, identity))
    if check_scores:
        for split, n in (("dev",2),("test",6)):
            scores = load(ROOT/("docs/results-stock-"+split)/"evidence.json")
            require(identity == scores["identity"] and cards[:n] == scores["training"],
                    "published weights and report differ")
    print("PASS", len(cards), "stock adjustments,", sum(x["episodes"] for x in cards), "training games.")
    return design, files


def compare_local(local, expected, split, names):
    """Rebuild a local score from accepted actions before comparing it with the released one."""
    from stock_scoring import verify_eval
    from stock_spec import pick
    public = ROOT/("docs/results-stock-"+split)
    receipt = load(public/"files.json")
    require(sha(public/"evidence.json") == receipt["evidence.json"], "score digest mismatch")
    data = load(public/"evidence.json")
    identity = digest(expected)
    registry = load(local/"study.json")
    require(registry["design"] == expected and registry["identity"] == identity == data["identity"]
            and data["split"] == split and data["panel"] == expected["panel"], "different study or panel")
    if split == "test":
        require(data["lock"] == digest(load(local/"lock.json")), "model lock mismatch")
    for key in names or pick(split):
        require(key in pick(split), "model outside this panel")
        actor = None
        if key != PARENT:
            actor = fingerprint(load(local/"train"/key/"final.json")["actor"])
        model = digest(dict(parent=PARENT,study=identity,model=actor))
        require(model == data["models"][key], "local actor differs")
        rebuilt = verify_eval(local,key,split,identity,model,data["lock"])
        require(rebuilt == load(local/"eval"/split/key/"scores.json"), "local score was changed")
        reference = data["scores"][key]
        require(all(rebuilt[k] == reference[k] for k in ("teams","rows","wilson95")) and
                rebuilt["behavior"]["summary"].get("boss_reached",0) == reference["boss_reached"],
                "a local score or trajectory differs from the release")
        print("PASS", key, split, len(rebuilt["rows"]), "trajectories,", rebuilt["teams"]["steps"], "decisions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores",action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--accept",type=Path)
    mode.add_argument("--compare-local",type=Path,help="recheck a completed local evaluation against the release")
    p.add_argument("--split",choices=("dev","test"),default="dev")
    p.add_argument("--parent",type=Path)
    p.add_argument("--models",choices=KEYS,nargs="+")
    args = p.parse_args()
    expected, hashes = verify(check_scores=args.scores)
    if args.accept:
        from stock_spec import design, register
        from stock_exchange import exchange, local_or_peer
        require(PARENT not in (args.models or []), "install the parent with duo.ps1")
        require(args.parent is not None, "supply --parent for import")
        spec, _ = design(args.parent)
        require(spec == expected, "different local study")
        identity = register(args.accept, spec)
        for k in args.models or KEYS[1:]:
            exchange(args.accept, k, identity, BUNDLE/(k+".json"), hashes[k])
            receipt = local_or_peer(args.accept,k,identity)
            require(receipt["ema"] == load(BUNDLE/(k+".json"))["final"]["actor"]["model"],
                    "installed model and release differ")
            print("PASS", k, receipt["source"], receipt["counts"]["games"], "games")
    elif args.compare_local:
        require(not args.parent, "--parent is for imports")
        compare_local(args.compare_local,expected,args.split,args.models)
    else:
        require(not args.parent and not args.models, "provide --accept or --compare-local")
