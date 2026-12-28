"""Offline invariants. No runs, models, profiles or blind results are required."""
import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import duo_eval as ev
import duo_math as algebra

HERE = Path(__file__).resolve().parent


def check(cond, reason):
    if not cond:
        raise AssertionError(reason)


def reject(fn):
    try:
        fn()
    except (ValueError, KeyError):
        return
    raise AssertionError("expected rejection")


def fixture(panel, mode="Standard", method="greedy@1"):
    # The scorer's metadata contract is mocked. These rows live in a tempdir only.
    k = ev.METHODS[method]
    return [dict(seed=t, trial=j, mode=mode, ascension=10, characters=["SILENT", "SILENT"],
                 panel_sha256=panel["sha256"], method=method, split="dev", scope="seat_local",
                 search=False, forced_hp=False, auto_gold=False, auto_single=False, fallback=False,
                 hidden=False, trained=True, team_votes=False, shared_policy=True, n_actors=2,
                 undo_end_turn=False, diagnostic=False, scheduler="alternate_on_joint_combat",
                 first_priority=i % 2, policy_sha256="a"*64, game_sha256="b"*64,
                 host_sha256="c"*64, interface_sha256="d"*64,
                 sampling_pair=None if k == 1 else ev.sampler_pair(t, j),
                 result="win" if i % 2 and j + 1 == k else "loss")
            for i, t in enumerate(panel["partitions"]["dev"]) for j in range(k)]


def algebra_and_score():
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    algebra.unit_tests()
    for bad in ['{"result":"abort","result":"loss"}', '{"meta":{"n":0,"n":1}}',
                '{"score":NaN}', '{"aux":Infinity}', '{"nested":[-Infinity]}', '{"x":1e1200}', '[]']:
        reject(lambda: ev.strict_json(bad))
    check(ev.strict_json('{"score":0.4}') == {"score": .4}, "valid JSON")
    for v in [0, 1, 34, 34**11, ev.LIMIT-1]:
        check(ev.wire_id(ev.label(v)) == v, "wire codec")
    for v in [-1, True, ev.LIMIT]:
        reject(lambda: ev.label(v))
    for v in ["ALLTHESEEDSO", "I"*12, "x"*12, "0000"]:
        reject(lambda: ev.wire_id(v))
    panel = ev.make_panel("qa-fixture-only", 9, 4, 8)
    big = ev.make_panel("qa-fixture-only", 35, 4, 8)
    check(all(panel["partitions"][s] == big["partitions"][s] for s in ("dev", "test")), "holdout moved")
    bad = copy.deepcopy(panel)
    bad["namespace"] = "changed"
    reject(lambda: ev.verify_panel(bad))
    for token in (panel["partitions"]["dev"][0], ev.label(ev.QA.start)):
        bad = copy.deepcopy(panel)
        bad["partitions"]["train"][0] = token
        bad["sha256"] = ev.fingerprint({k: v for k, v in bad.items() if k != "sha256"})
        reject(lambda: ev.verify_panel(bad))
    for mode in ev.MODES:
        for method, k in ev.METHODS.items():
            rows = fixture(panel, mode, method)
            def assess(batch):
                return ev.score(batch, panel, "dev", mode, method)
            ans, vec = assess(rows[::-1])
            check(vec == [0, 1, 0, 1] and ans["rate"] == .5 and ans["team_attempts"] == 4*k,
                  "attempt aggregation")
            check(math.isclose(ans["wilson95"][0], .15003898915214947), "Wilson bound")
            reject(lambda: assess(rows[:-1]))
            reject(lambda: assess(rows + rows[:1]))
            try:
                assess([dict(rows[0], result="desync")] + rows[1:-1])
            except ValueError as exc:
                check("1 missing" in str(exc) and "desync" in str(exc), "lost anomaly accounting")
            else:
                raise AssertionError("accepted broken evaluation")
            for key, wrong in [
                ("seed", panel["partitions"]["test"][0]), ("policy_sha256", "f"*64),
                ("host_sha256", "f"*64), ("mode", "other"), ("trained", False),
                ("diagnostic", True), ("n_actors", 1), ("ascension", 9),
                ("characters", ["SILENT", "IRONCLAD"]), ("first_priority", 1),
                ("shared_policy", False), ("scope", "TEAM"), ("search", True),
                ("auto_single", True), ("team_votes", True), ("auto_gold", True),
                ("undo_end_turn", True), ("fallback", True), ("hidden", True),
                ("forced_hp", True), ("trial", True), ("sampling_pair", [8, 8]),
                ("result", "desync"), ("result", "cap"), ("result", "abort"),
                ("result", "invalid"), ("result", "other")]:
                reject(lambda: assess([dict(rows[0], **{key: wrong})] + rows[1:]))
    check(ev.paired_ci([1, 1], [0, 0])["bootstrap95"] == [-1., -1.], "paired sign")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        cmd = [sys.executable, "-B", str(HERE / "duo_eval.py")]
        mk = cmd + ["panel", "--namespace", "only-a-test", "--train", "10", "--dev", "4",
                    "--test", "8", "--out", str(p / "panel.json")]
        h = subprocess.check_output(mk, text=True).strip()
        check(subprocess.run(mk, capture_output=True).returncode != 0, "overwrite")
        x = json.loads((p / "panel.json").read_text())
        check(x["sha256"] == h, "manifest digest")
        a = fixture(x)
        b = [dict(row, result="win", policy_sha256="e"*64) for row in a]
        def put(name, rows):
            (p / name).write_text("".join(json.dumps(t) + "\n" for t in rows))
        put("A", a)
        put("B", b)
        sc = cmd + ["score", "--mode", "Standard", "--method", "greedy@1", "--split", "dev",
                    "--panel", str(p / "panel.json"), "--rows", str(p / "A"), "--compare", str(p / "B")]
        ans = json.loads(subprocess.check_output(sc))
        check(ans["paired"]["change_b_minus_a"] == .5, "paired CLI")
        valid = (p / "B").read_text()
        for pre in ['"result":"abort",', '"extra":Infinity,', '"extra":NaN,']:
            (p / "B").write_text("{" + pre + valid[1:])
            check(subprocess.run(sc, capture_output=True).returncode != 0, "malformed result JSONL")
        put("B", [dict(t, policy_sha256="a"*64) for t in b])
        check(subprocess.run(sc, capture_output=True).returncode != 0, "same checkpoint comparison")
        put("B", [dict(t, interface_sha256="f"*64) for t in b])
        check(subprocess.run(sc, capture_output=True).returncode != 0, "accepted mixed build")
    print("PASS: seed isolation, greedy / eight-lane team scoring, rejected invalid panels, paired CLI")


def adapter_tests(root):
    sys.path.insert(0, str(root.resolve() / "py"))
    import numpy as np
    from spire.schema import (ActionCol as A, CreatureCol as E, CreatureKind, G, Kind,
                              OptionCol as O, OptionKind, SeatCol as S, Table as T, Verb)
    from duo_view import Agent, FrozenProbe, choose_seat, project

    class Frame:
        n_seats, is_obs, hdraw, overflow, elided = 2, True, None, False, False
        kind = Kind.REST
        def __init__(self, seat):
            self.gvals = np.zeros(128, dtype=int)
            self.gvals[G.ACTING_SEAT] = seat
            self.tables = {k: np.zeros((0, 128), dtype=int) for k in T}
            self.tables[T.SEATS] = np.zeros((2, 128), dtype=int)
            self.tables[T.SEATS][:, S.SEAT] = (0, 1)
            self.tables[T.SEATS][:, S.HP] = (56, 47) if seat == 0 else (47, 56)
            self.tables[T.OPTIONS] = np.zeros((1, 128), dtype=int)
            self.tables[T.OPTIONS][0, [O.SEAT, O.KIND, O.KEY_ID]] = (seat, OptionKind.REST_OPTION, 7)
            self.actions = np.zeros((1, 128), dtype=int)
            self.actions[0, [A.SEAT, A.VERB, A.SRC_TABLE, A.TGT_ROW, A.AUX]] = (
                seat, Verb.CHOOSE_OPTION, T.OPTIONS, -1, 1-seat)
        def table(self, t):
            return self.tables[t]

    net = FrozenProbe()
    f, g = Frame(0), Frame(1)
    u, v = project(f, 0, 7)[0], project(g, 1, 7)[0]
    check(u == v and np.array_equal(net.logits(u), net.logits(v)), "seat swap + MEND seat 0")
    check(choose_seat(g, 0) == 1, "prompt owner")
    g.actions[0, A.AUX] = 1
    reject(lambda: project(g, 1, 7))
    g.hdraw = [0]
    reject(lambda: project(g, 1, 7))
    reject(lambda: project(f, 1, 7))
    f.actions[0, A.SEAT] = 1
    reject(lambda: choose_seat(f, 0))
    reject(lambda: project(f, 1, 7))
    f.kind = Kind.COMBAT
    f.gvals[G.ACTING_SEAT] = -1
    check(choose_seat(f, 0) == 1, "one available")
    f.actions = np.repeat(f.actions, 2, axis=0)
    f.actions[0, A.SEAT] = 0
    check([choose_seat(f, i) for i in (0, 1)] == [0, 1], "arbiter")
    agents = [Agent(net, i) for i in (0, 1)]
    check(agents[0].policy is agents[1].policy and agents[0].rng is not agents[1].rng, "parameter sharing")
    check(sum(p.size for p in net.params) == 1224, "probe parameter count")
    print("PASS: symmetric seat views, MEND target zero, cross-seat refusal, prompt ownership, scheduling")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="also run local H5 adapter fixtures (NumPy)")
    options = parser.parse_args()
    algebra_and_score()
    if options.checkout:
        adapter_tests(options.checkout)
