"""One normal Standard A10 opening, then exactly the first team battle."""
from dataclasses import dataclass, field
import hashlib
import subprocess
import threading
import time
from time import perf_counter as clock

import numpy as np

from project import CATALOG, DIST, EXE, FLAGS, HIDE, VOCAB, require
from duo_eval import wire_id
from duo_probe import record_observation
from duo_view import Agent, FrozenProbe, choose_seat, project as prefix_view
from spire import proto
from spire.schema import (ActionCol as A, G, Kind, Result, SeatCol as S,
                          Table as T, TerminalReason, Verb)
from spire.vocab import Vocab
from tokens import View, project


@dataclass(slots=True)
class Step:
    view: View
    seat: int
    index: int
    logp: float


@dataclass(slots=True)
class Trial:
    row: dict
    steps: list = field(default_factory=list)


class FirstFight:
    def __init__(self, log, verify=True):
        self.log = log
        self.verify = verify
        self.vocab = Vocab.load(DIST/"vocab/vocab.json")
        self.silent = self.vocab.id("character", "SILENT")
        self.mend = self.vocab.id("rest_option", "MEND")
        self.prefix = FrozenProbe(20261227)
        self.n = 0
        self.last = None
        self.deadline = None
        self.stop = threading.Event()

    def __enter__(self):
        self.err = open(self.log, "xb")
        self.child = subprocess.Popen([str(EXE),"--serve","--manual-gold","--wire"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                                      cwd=DIST, creationflags=HIDE)
        def watchdog():
            while not self.stop.wait(1):
                limit = self.deadline
                if limit and clock() > limit and self.child.poll() is None:
                    self.child.kill()
                    return
        self.timer = threading.Thread(target=watchdog, daemon=True)
        self.timer.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        c = self.child
        try:
            if c.poll() is None:
                try:
                    c.stdin.write(proto.encode_quit())
                    c.stdin.flush()
                    c.wait(timeout=20)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    if c.poll() is None:
                        c.kill()
                        c.wait()
        finally:
            c.stdin.close()
            c.stdout.close()
            self.err.close()
            self.timer.join(timeout=2)
        if exc_type is None:
            require(c.returncode == 0, f"host returned {c.returncode}, see {self.log}")

    def exchange(self, cmd):
        self.deadline = clock() + 90
        try:
            self.child.stdin.write(cmd)
            self.child.stdin.flush()
            raw = proto.read_message(self.child.stdout)
        finally:
            self.deadline = None
        require(raw is not None, f"host stopped or timed out, see {self.log}")
        f = proto.parse_frame(raw, verify_hashes=self.verify)
        require(not f.is_error, f"protocol error, see {self.log}")
        require((f.vocab_hash & 0xffffffff, f.catalog_hash & 0xffffffff) == (VOCAB, CATALOG),
                "unexpected protocol revision")
        require(f.hdraw is None and not f.elided and not f.overflow and f.auto_steps == 0,
                "hidden data, elision, overflow or auto decision")
        return f

    def run(self, seed, idx, split, policy, greedy, sampler_root, *, audit=None, keep=True):
        start = clock()
        # The same two independent pre-battle streams and frozen weights are used
        # by every checkpoint on the panel. The opening never enters the learner.
        split_tag = {"train":1, "dev":2, "qa":3, "test":4}[split]
        pre = [Agent(self.prefix, np.random.SeedSequence([18073,split_tag,idx,j])) for j in (0,1)]
        rng = [np.random.default_rng(np.random.SeedSequence([sampler_root,split_tag,idx,j]))
               for j in (0,1)]
        preferred = idx % 2
        cmd = proto.ResetCmd((self.silent, self.silent), 10, wire_id(seed), flags=FLAGS)
        f = self.exchange(proto.encode_reset(cmd))
        self.n += 1
        episode = int(f.episode_id)
        require(f.is_obs and f.n_seats == 2 and f.step_id == 0 and f.gvals[G.ASCENSION] == 10
                and self.vocab.name("enum:GameMode",f.gvals[G.GAME_MODE]) == "Standard"
                and all(x == self.silent for x in f.table(T.SEATS)[:,S.CHARACTER_ID])
                and f.gvals[G.COMBATS_WON] == 0, "wrong episode")
        prefix_digest, digest = hashlib.sha256(), hashlib.sha256()
        steps, total, begin, first = [], 0, None, None
        seats, choices, ends, plays = [0,0], [0,0], [0,0], [0,0]
        host_time, encode_time, infer_time, rounds = 0., 0., 0., 0
        start_hp = None
        while f.is_obs:
            self.last = dict(split=split,seed=seed,idx=idx,step=total,kind=int(f.kind),episode=episode)
            require(total < 2048, "decision_cap")
            require(f.step_id == total and f.episode_id == episode, "stale frame")
            seat = choose_seat(f, preferred)
            if f.kind == Kind.COMBAT and f.gvals[G.ACTING_SEAT] == -1:
                preferred = 1-seat
            if begin is None and (f.kind == Kind.COMBAT or f.gvals[G.IN_COMBAT] > 0):
                begin, first = total, int(f.gvals[G.TOTAL_FLOOR])
                start_hp = [int(x) for x in f.table(T.SEATS)[:,S.HP]]
                record_observation(prefix_digest, f)
                opening_sec = clock()-start
            if begin is None:
                require(total < 100, "opening_cap")
                v, bind = prefix_view(f, seat, self.mend)
                chosen = pre[seat].pick(v)
                record_observation(prefix_digest, f)
                prefix_digest.update(int(bind[chosen]).to_bytes(4, "little"))
            else:
                require(f.gvals[G.TOTAL_FLOOR] == first and f.gvals[G.COMBATS_WON] == 0,
                        "unresolved fight boundary")
                rounds = max(rounds, int(f.gvals[G.COMBAT_ROUND]))
                t0 = clock()
                v, bind = project(f, seat)
                encode_time += clock() - t0
                t0 = clock()
                logits = np.asarray(policy(v), dtype=np.float64)
                infer_time += clock()-t0
                require(logits.shape == (len(bind),) and np.isfinite(logits).all(), "bad policy")
                if audit is not None:
                    audit(f, seat, v, bind, logits, policy)
                x = logits - logits.max()
                p = np.exp(x)
                p /= p.sum()
                chosen = int(logits.argmax()) if greedy else int(rng[seat].choice(len(bind), p=p))
                logp = float(np.log(p[chosen]))
            action = int(bind[chosen])
            a = f.actions[action]
            require(int(a[A.SEAT]) == seat and f.step_id == total, "actor mismatch")
            verb = int(a[A.VERB])
            record_observation(digest, f)
            digest.update(action.to_bytes(4, "little"))
            t0 = clock()
            f = self.exchange(proto.encode_step(total, action))
            total += 1
            require(f.episode_id == episode and f.step_id == total, "unacknowledged action")
            if begin is not None:
                host_time += clock()-t0
                seats[seat] += 1
                choices[seat] += int(len(bind)>1)
                plays[seat] += int(verb == Verb.PLAY_CARD)
                ends[seat] += int(verb == Verb.END_TURN)
                if keep:
                    steps.append(Step(v,seat,chosen,logp))
            if f.is_terminal:
                require(f.result == Result.LOSS and
                        f.gvals[G.TERMINAL_REASON] == TerminalReason.DEATH and
                        f.gvals[G.COMBATS_WON] == 0, "unexpected terminal or technical fault")
                won = False
                break
            require(f.is_obs, "expected next observation")
            if f.gvals[G.COMBATS_WON]:
                require(begin is not None and f.gvals[G.COMBATS_WON] == 1 and
                        f.gvals[G.LAST_WON_TOTAL_FLOOR] == first, "ambiguous first win")
                # This is a completed short task. Do not act on the reward screen.
                # A subsequent RESET closes the remaining run in the host.
                won = True
                break
        require(begin is not None and sum(seats)>0, "no first battle")
        record_observation(digest, f)
        end_hp = [int(x) for x in f.table(T.SEATS)[:,S.HP]]
        require(len(end_hp)==2 and (not keep or len(steps)==sum(seats)), "trajectory shape")
        row = dict(seed=seed, index=idx, split=split, method="greedy" if greedy else "sample",
                   priority=idx%2, result="first_win" if won else "team_death", first_floor=first,
                   prefix_actions=begin, start_hp=start_hp, end_hp=end_hp, rounds=rounds,
                   seats=seats, choices=choices, plays=plays, ends=ends,
                   opening=prefix_digest.hexdigest(), trace=digest.hexdigest(),
                   wall_s=clock()-start, opening_s=opening_sec, host_combat_s=host_time,
                   project_s=encode_time, actor_s=infer_time)
        return Trial(row,steps)
