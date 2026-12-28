"""Two separate random-weight actors on one offline SpireHost H5 transport.

For the version-pinned local research port only. Runs no learner and never reads
a game profile. No held-out panels should be used for this diagnostic.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import threading
import time

FLAGS = 2118  # map + deck in combat + ASK_EVERY_SEAT + KNOWN_DRAW_POSITIONS
BUILD = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
EXPECTED = (0xD47C2735, 0x19EDFBF9)
# Small denominator-free diagnostic seed range. Never consume dev/blind for QA.
SMOKE_BASE = 13_661_170_750_181_222


def require(ok, why):
    if not ok:
        raise ValueError(why)


def record_observation(digest, frame):
    """Keep step and auto counts. Exclude run-local sequence id and wall time."""
    from spire.schema import H
    stable = bytearray(frame.payload)
    for word in (H.HOST_US, H.EPISODE_ID):
        struct.pack_into("<I", stable, 4 * int(word), 0)
    digest.update(stable)


def test_projection(f, seat, mend, network, stats):
    from spire.schema import ActionCol as A, CardCol as C, SeatCol as S, Table as T, Zone
    from duo_view import project
    import numpy as np
    # Mutation after decoding. Tests adapter non-interference, not host-side
    # independence of observations from unrevealed room/roll/draw information.
    orig, mapping = project(f, seat, mend)
    cards = f.table(T.CARDS)
    other = (cards[:, C.SEAT] != seat) & (cards[:, C.ZONE] == Zone.HAND)
    if not other.any():
        return
    mutated = copy.copy(f)
    t = list(f.tables)
    mutated.tables = t
    t[T.CARDS] = cards.copy()
    t[T.CARDS][other, C.CARD_ID] += 137
    t[T.CARDS][other, C.ENERGY_COST] += 99
    t[T.CARDS][other, C.POS] += 100
    own = f.actions[:, A.SEAT] == seat
    # Shift absolute source rows and remove all other-seat candidates.
    t[T.CARDS] = np.concatenate((t[T.CARDS][other], t[T.CARDS]))
    t[T.ACTIONS] = f.actions[own].copy()
    refs = t[T.ACTIONS][:, A.SRC_TABLE] == T.CARDS
    t[T.ACTIONS][refs, A.SRC_ROW] += int(other.sum())
    changed, bound = project(mutated, seat, mend)
    require(changed == orig, "private hand / action set / row offset leak")
    require(np.array_equal(network.logits(changed), network.logits(orig)), "logits changed")
    require(len(mapping) == len(bound) and tuple(bound) == tuple(range(len(mapping))), "bad binding")
    stats["private_mutations"] += 1
    # Positive control: a public HP change must reach the model.
    t[T.SEATS] = t[T.SEATS].copy()
    t[T.SEATS][seat, S.HP] -= 1
    public, _ = project(mutated, seat, mend)
    require(public != orig and not np.array_equal(network.logits(public), network.logits(orig)),
            "public positive control failed")
    stats["public_controls"] += 1


def run_mode(args, dist, manifest, mode, vocab, network):
    import numpy as np
    from spire import proto
    from spire.schema import (ActionCol as A, ErrorCode, G, Kind, Result, SeatCol as S,
                             Table as T, TerminalReason, Verb, ViewMode)
    from duo_view import Agent, choose_seat, project
    cmd = [str(dist / manifest["exe"]), "--serve", "--manual-gold", "--wire"]
    if mode == "Dread":
        cmd += ["--dread"]
    silent = vocab.id("character", "SILENT")
    mend = vocab.id("rest_option", "MEND")
    seat_counts, kinds, verbs, checks = (collections.Counter() for _ in range(4))
    rows, resets = [], {}
    audit = None
    if args.gradient_audit:
        from duo_gradient import GradientCheck
        audit = GradientCheck()
    identity = hashlib.sha256(b"".join(x.tobytes() for x in network.params)).hexdigest()
    # The child writes diagnostic logs to a regular file so stderr cannot block.
    path = args.out / (mode + ".log")
    with path.open("xb") as err:
        start = time.monotonic()
        c = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                             cwd=dist, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        expired = threading.Event()

        def stop():
            expired.set()
            c.kill()

        timer = threading.Timer(args.timeout, stop)
        timer.daemon = True
        timer.start()

        def exchange(msg=None):
            if msg is not None:
                c.stdin.write(msg)
                c.stdin.flush()
            raw = proto.read_message(c.stdout)
            require(raw is not None, f"no frame (timeout={expired.is_set()}), see {path}")
            f = proto.parse_frame(raw, verify_hashes=args.verify_all or not rows)
            require((f.vocab_hash & 0xffffffff, f.catalog_hash & 0xffffffff) == EXPECTED, "schema drift")
            require(f.hdraw is None, "unexpected hidden trainer data")
            return f

        def reset(seed, **extra):
            return proto.encode_reset(proto.ResetCmd((silent, silent), 10, seed, **extra))

        try:
            # Exactly these handshakes must fail on this pinned API.
            for label, kwargs in (
                ("multi_seat_view", dict(view_mode=ViewMode.SEAT, view_seat=1)),
                ("v22_solo_flags", dict(flags=134216475)),
                ("hidden_flag", dict(flags=FLAGS | (1 << 10))),
            ):
                f = exchange(reset(SMOKE_BASE, **kwargs))
                require(f.is_error and f.error_code == ErrorCode.BAD_MESSAGE, "unexpected RESET acceptance")
                resets[label] = int(f.error_code)
            for n in range(args.runs):
                t0 = time.monotonic()
                # Same weights, separate objects and RNG streams. Sampling seeds are not game seeds.
                actors = [Agent(network, np.random.SeedSequence([args.policy_seed, n, j])) for j in (0, 1)]
                require(actors[0].policy is actors[1].policy and actors[0].rng is not actors[1].rng,
                        "incorrect sharing")
                preferred = n % 2
                decisions = [0, 0]
                first_floor, prefix, first_reward = None, [], False
                won_first, combats_won = False, 0
                f = exchange(reset(SMOKE_BASE + n, flags=FLAGS))
                require(f.is_obs and f.n_seats == 2, "RESET failed")
                require(vocab.name("enum:GameMode", f.gvals[G.GAME_MODE]) == mode, "mode mismatch")
                require(f.gvals[G.ASCENSION] == 10, "ascension mismatch")
                require(all(x == silent for x in f.table(T.SEATS)[:, S.CHARACTER_ID]), "wrong heroes")
                if n == 0:
                    for step, index, code in [(f.step_id + 1, 0, ErrorCode.STALE_STEP),
                                              (f.step_id, f.n_actions, ErrorCode.BAD_INDEX)]:
                        failure = exchange(proto.encode_step(step, index))
                        require(failure.is_error and failure.error_code == code, "bad STEP not rejected")
                        resent = exchange()
                        require(resent.payload == f.payload, "bad STEP changed current obs")
                        checks["stale_or_invalid_rejected_and_resent"] += 1
                episode = int(f.episode_id)
                trace = hashlib.sha256()
                decisions_only = hashlib.sha256()
                while f.is_obs:
                    require(f.episode_id == episode and f.step_id == sum(decisions), "stale decision")
                    require(f.auto_steps == 0, "auto-selection unexpectedly enabled")
                    seat = choose_seat(f, preferred)
                    if f.kind == Kind.COMBAT and f.gvals[G.ACTING_SEAT] == -1:
                        preferred = 1 - seat
                        checks["union_combat"] += 1
                        if checks["mutations_run"] < args.check_frames:
                            for j in sorted({int(x) for x in f.actions[:, A.SEAT]}):
                                test_projection(f, j, mend, network, checks)
                            checks["mutations_run"] += 1
                    view, binding = project(f, seat, mend)
                    local_index = actors[seat].pick(view)
                    floor = int(f.gvals[G.TOTAL_FLOOR])
                    if f.kind == Kind.COMBAT and first_floor is None:
                        first_floor = floor
                    if first_floor == floor and not first_reward:
                        if f.kind == Kind.REWARD and not f.gvals[G.IN_COMBAT]:
                            first_reward = True
                        elif audit is not None and not won_first and (f.kind == Kind.COMBAT or f.gvals[G.IN_COMBAT]):
                            prefix.append((seat, view, local_index))
                    idx = binding[local_index]
                    a = f.actions[idx]
                    require(a[A.SEAT] == seat and f.step_id == sum(decisions), "wrong actor")
                    record_observation(trace, f)
                    trace.update(idx.to_bytes(4, "little"))
                    decisions_only.update(struct.pack("<IIII", f.step_id, seat, local_index, idx))
                    seat_counts[seat] += 1
                    kinds[Kind(f.kind).name] += 1
                    verbs[Verb(int(a[A.VERB])).name] += 1
                    decisions[seat] += 1
                    if a[A.VERB] == Verb.TRAVEL:
                        checks[f"map_votes_{seat}"] += 1
                    if f.kind == Kind.CARD_SELECT:
                        checks[f"card_prompts_{seat}"] += 1
                    f = exchange(proto.encode_step(f.step_id, idx))
                    if f.is_obs or f.is_terminal:
                        updated = int(f.gvals[G.COMBATS_WON])
                        require(updated >= combats_won, "combat counter regression")
                        if updated > 0 and combats_won == 0:
                            won_first = first_floor == int(f.gvals[G.LAST_WON_TOTAL_FLOOR])
                        combats_won = updated
                require(f.is_terminal and f.episode_id == episode and f.step_id == sum(decisions), "bad terminal")
                require(f.auto_steps == 0, "auto-selection on terminal")
                reason = TerminalReason(f.gvals[G.TERMINAL_REASON])
                require((f.result, reason) in ((Result.WIN, TerminalReason.WIN),
                                               (Result.LOSS, TerminalReason.DEATH)), f"abnormal ending: {reason.name}")
                record_observation(trace, f)
                if audit is not None:
                    audit.accept(network, prefix, won_first, f.result == Result.WIN)
                rows.append(dict(qa_seed=str(SMOKE_BASE + n), first_priority=n % 2,
                                 first_combat_won=won_first, combats_won=combats_won,
                                 first_combat_floor=first_floor, postcombat_reward_prompt=first_reward,
                                 result=reason.name, floor=int(f.gvals[G.TOTAL_FLOOR]),
                                 actor_steps=decisions, trace=trace.hexdigest(), actions=decisions_only.hexdigest(),
                                 seconds=round(time.monotonic() - t0, 5)))
            c.stdin.write(proto.encode_quit())
            c.stdin.flush()
            require(c.wait(timeout=15) == 0, "server returned failure")
        finally:
            timer.cancel()
            if c.poll() is None:
                c.kill()
                c.wait()
            c.stdin.close()
            c.stdout.close()
    wall = time.monotonic() - start
    require(all(seat_counts[j] for j in (0, 1)), "no calls for an actor")
    if args.check_frames:
        require(checks["private_mutations"] == checks["public_controls"] > 0, "no privacy controls")
    decision_count = sum(seat_counts.values())
    return dict(mode=mode, ascension=10, characters=["SILENT", "SILENT"],
                diagnostic=True, trained=False, flags=FLAGS, policy="shared_random_mlp", weights_sha256=identity,
                policy_seed=args.policy_seed, reset_refusals=resets, checks=dict(checks),
                gradient_audit=audit.result() if audit is not None else None,
                first_combat_wins=sum(x["first_combat_won"] for x in rows),
                reward_prompts_after_first=sum(x["postcombat_reward_prompt"] for x in rows),
                reward_proxy_mismatches=sum(x["postcombat_reward_prompt"] != x["first_combat_won"] for x in rows),
                outcomes=dict(collections.Counter(x["result"] for x in rows)), runs=len(rows),
                actor_decisions=dict(seat_counts), decisions=decision_count,
                kinds=dict(kinds), verbs=dict(verbs), boot_inclusive_seconds=round(wall, 5),
                boot_inclusive_decisions_s=round(decision_count / wall, 2), episodes=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dist", type=Path, required=True, help="local manual-gold port, with dist.json")
    ap.add_argument("--checkout", type=Path, help="corresponding SpireNet source root")
    ap.add_argument("--out", type=Path, required=True, help="new output directory")
    ap.add_argument("--runs", type=int, default=4, help="QA runs per mode, 1-256")
    ap.add_argument("--policy-seed", type=int, default=1199)
    ap.add_argument("--check-frames", type=int, default=64)
    ap.add_argument("--verify-all", action="store_true", help="check table hashes beyond the first run")
    ap.add_argument("--gradient-audit", action="store_true", help="finite differences only, no updates")
    ap.add_argument("--timeout", type=int, default=600, help="per mode, seconds")
    args = ap.parse_args()
    require(1 <= args.runs <= 256 and args.check_frames >= 0 and args.timeout > 0 and args.policy_seed >= 0,
            "invalid probe limits")
    dist = args.dist.resolve()
    manifest = json.loads((dist / "dist.json").read_text(encoding="utf-8-sig"))
    require(manifest["driver_api_version"] == "h5-4p" and manifest["game"]["sts2_sha256"] == BUILD,
            "unverified host build")
    require(manifest["exe"] in ("SpireHost.exe", "SpireHost"), "unexpected host name")
    check = subprocess.run([str(dist / manifest["exe"]), "--verify-dist"], cwd=dist,
                           capture_output=True, check=True, timeout=args.timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    verified = json.loads(check.stdout.decode("utf-8-sig"))
    require(verified["ok"] and not verified["differences"] and verified["sts2_sha256"] == BUILD,
            "local dist verification failed")
    root = (args.checkout or dist.parents[2]).resolve()
    require((root / "py/spire/proto.py").is_file(), "pass the matching local --checkout")
    sys.path.insert(0, str(root / "py"))
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    from spire.vocab import Vocab
    from duo_view import FrozenProbe
    vocab = Vocab.load(dist / "vocab/vocab.json")
    network = FrozenProbe()
    args.out.mkdir(parents=True, exist_ok=False)
    for mode in ("Standard", "Dread"):
        d = run_mode(args, dist, manifest, mode, vocab, network)
        d.update(game_sha256=BUILD, vocab_hash=hex(EXPECTED[0]), catalog_hash=hex(EXPECTED[1]),
                 manifest_sha256=hashlib.sha256((dist / "dist.json").read_bytes()).hexdigest(),
                 numpy=__import__("numpy").__version__,
                 dist=dist.name, python=sys.version.split()[0],
                 trace_exclusions=["HOST_US", "EPISODE_ID"])
        (args.out / (mode + ".json")).write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
        print(mode, d["runs"], d["actor_decisions"], d["outcomes"], d["checks"], flush=True)


if __name__ == "__main__":
    main()
