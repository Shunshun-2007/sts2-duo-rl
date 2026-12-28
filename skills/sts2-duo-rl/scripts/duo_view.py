"""Small, deliberately incomplete seat-local view for the SpireHost H5 transport probe.

The policy gets only immutable numeric features. Original frame, seat numbers, row
bindings, absolute step, environment seed and identifiers stay with the adapter.
Projection omits many public fields. It is not a production tokenizer.
"""
from dataclasses import dataclass
from math import tanh
import numpy as np
from spire.schema import (ActionCol as A, CardCol as C, CreatureCol as E,
    CreatureKind, G, IntentCol as I, Kind, MapNodeCol as M, OptionCol as O,
    OptionKind, PotionCol as P, SeatCol as S, Table as T, Verb, Zone)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class LocalView:
    state: tuple[float, ...]
    candidates: tuple[tuple[float, ...], ...]


def choose_seat(f, preferred):
    """A fixed arbiter. No rank by predicted score, private hand or action count."""
    require(preferred in (0, 1), "bad priority")
    present = {int(seat) for seat in f.actions[:, A.SEAT]}
    require(bool(present) and present <= {0, 1}, "empty or invalid legal set")
    actor = int(f.gvals[G.ACTING_SEAT])
    if actor != -1:
        require(present == {actor}, "prompt misrouted")
        return actor
    require(f.kind == Kind.COMBAT, "only combat can be unassigned")
    return preferred if preferred in present else 1 - preferred


def _target(creatures, index, seat):
    if index == -1:
        return (0.,) * 6
    require(0 <= index < len(creatures), "unresolved target")
    x = creatures[index]
    # No transport row addresses. In particular Player.POS is an absolute seat.
    enemy = x[E.KIND] == CreatureKind.ENEMY
    relative = 3 if enemy else (1 if x[E.SEAT] == seat else 2)
    return (relative / 3, int(x[E.POS]) / 8 if enemy else 0., int(x[E.MODEL_ID]) / 256,
            tanh(int(x[E.HP]) / 100), tanh(int(x[E.BLOCK]) / 30), float(x[E.ALIVE]))


def _source(f, a, seat, mend_id):
    table, idx = int(a[A.SRC_TABLE]), int(a[A.SRC_ROW])
    src = [0.] * 7
    if table < 0:
        require((table, idx) == (-1, -1), "partial source")
        return tuple(src)
    tab = f.table(table)
    require(0 <= idx < len(tab), "unresolved source")
    x = tab[idx]
    src[0] = (table + 1) / 16
    # Do not send absolute offsets, link rows, other players' options or flags.
    if table == T.CARDS:
        require(int(x[C.SEAT]) == seat, "cross-seat card source")
        require(int(x[C.ZONE]) in (Zone.HAND, Zone.CHOICE, Zone.OFFER), "invalid card zone")
        src[1:6] = (int(x[C.CARD_ID]) / 1024, int(x[C.UPGRADE_LEVEL]) / 4,
                    int(x[C.ENERGY_COST]) / 8, int(x[C.ZONE]) / 10, int(x[C.POS]) / 32)
    elif table == T.POTIONS:
        require(int(x[P.SEAT]) == seat, "cross-seat potion")
        src[1:3] = (int(x[P.POTION_ID]) / 128, int(x[P.SLOT]) / 8)
    elif table == T.MAP_NODES:
        # Vote bits 4 and 5 become self, ally. Never use unresolved room content.
        flags = int(x[M.FLAGS])
        src[1:6] = (int(x[M.ROW]) / 32, int(x[M.COL]) / 16, int(x[M.POINT_TYPE]) / 32,
                    (flags >> (4 + seat)) & 1, (flags >> (5 - seat)) & 1)
    elif table == T.OPTIONS:
        require(int(x[O.SEAT]) == seat, "cross-seat menu")
        kind = int(x[O.KIND])
        src[1:5] = (kind / 10, int(x[O.POS]) / 16, int(x[O.KEY_ID]) / 512,
                    tanh(int(x[O.PRICE]) / 100))
        if kind == OptionKind.REST_OPTION and x[O.KEY_ID] == mend_id:
            require(int(a[A.AUX]) == 1 - seat, "MEND must target partner")
            src[5] = 1.  # target zero is a real target
    elif table == T.CELLS:
        # Cell coordinates only. No hidden contents.
        src[1:3] = (int(x[0]) / 16, int(x[1]) / 16)
    elif table == T.CREATURES:
        src[1:] = _target(f.table(T.CREATURES), idx, seat)
    else:
        raise ValueError(f"unreviewed source table {table}")
    return tuple(src)


def project(f, seat, mend_id):
    """Return features and a separate one-use mapping from local to host actions."""
    require(seat in (0, 1) and f.n_seats == 2 and f.is_obs, "expected 2-seat OBS")
    require(f.hdraw is None and not f.overflow and not f.elided, "unexpected frame extension")
    rows = f.table(T.SEATS)
    require([int(x) for x in rows[:, S.SEAT]] == [0, 1], "ambiguous seat rows")
    me, ally = rows[seat], rows[1 - seat]
    g = f.gvals
    creatures = f.table(T.CREATURES)
    # Strict allow-list. No partner cards, piles, prompts, legal set or damage preview.
    # No future room or derived CALC/FORECAST, no arbitrary aux, no global party phase.
    damage = sum(max(0, int(x[I.DMG_SEAT0 + seat])) * max(0, int(x[I.HITS]))
                 for x in f.table(T.INTENTS))
    state = (f.kind / 16, g[G.GAME_MODE] / 8, g[G.ASCENSION] / 10, g[G.ACT_INDEX] / 3,
             g[G.TOTAL_FLOOR] / 60, tanh(g[G.COMBAT_ROUND] / 10),
             tanh(damage / 30), int(me[S.GOLD]) / 500,
             *(float(x[col]) / div for x in (me, ally) for col, div in
               ((S.ALIVE, 1), (S.HP, 100), (S.MAX_HP, 100), (S.BLOCK, 50),
                (S.ENERGY, 6), (S.HAND_COUNT, 10), (S.READY_TO_END_TURN, 1))))
    choices, indices = [], []
    for idx, row in enumerate(f.actions):
        if int(row[A.SEAT]) != seat:
            continue
        v = Verb(int(row[A.VERB]))
        require(v not in (Verb.INVALID, Verb.UNDO_END_TURN), "invalid or disabled action")
        onehot = tuple(float(v == j) for j in range(1, 16))
        choices.append(onehot + _source(f, row, seat, mend_id)
                       + _target(creatures, int(row[A.TGT_ROW]), seat))
        indices.append(idx)
    require(bool(indices), "no legal local action")
    return LocalView(tuple(state), tuple(choices)), tuple(indices)


class FrozenProbe:
    """Random 1-hidden-layer scoring network with no updates or game heuristics."""
    def __init__(self, weight_seed=20261227):
        r = np.random.default_rng(weight_seed)
        self.params = (r.normal(0, 0.16, (22, 24)), r.normal(0, 0.16, (28, 24)),
                       r.normal(0, 0.16, (24,)))
        for p in self.params:
            p.flags.writeable = False

    def logits(self, view):
        ws, wa, out = self.params
        z = np.tanh(np.asarray(view.state) @ ws + np.asarray(view.candidates) @ wa)
        scores = z @ out
        require(np.isfinite(scores).all(), "nonfinite local logits")
        return scores


class Agent:
    def __init__(self, policy, sampler_seed):
        self.policy = policy
        self.rng = np.random.default_rng(sampler_seed)

    def pick(self, view):
        logits = self.policy.logits(view)
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        return int(self.rng.choice(len(prob), p=prob))
