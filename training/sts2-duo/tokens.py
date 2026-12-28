"""Seat-local numeric features. Neither frame, indices, seed nor partner private inputs enter the net."""
from dataclasses import dataclass
from math import tanh
import numpy as np

from project import require
from spire.schema import (ActionCol as A, CardCol as C, CreatureCol as E, CreatureKind,
                          G, IntentCol as I, Kind, OptionCol as O, PotionCol as P,
                          SeatCol as S, Table as T, Verb, Zone)

# kind, verb, self-visible object id, enemy id, relative target
DIMS = (6, 16, 2048, 1024, 4)
PUBLIC, NUM = 24, 32
STATE, HAND, FOE, ACTION = 1, 2, 3, 4
SEAT_SCALE = ((S.ALIVE,1), (S.HP,75), (S.MAX_HP,75), (S.BLOCK,25), (S.ENERGY,4),
              (S.HAND_COUNT,8), (S.READY_TO_END_TURN,1))


@dataclass(slots=True)
class View:
    cats: np.ndarray  # context, hand and enemies, then legal actions
    nums: np.ndarray
    public: np.ndarray
    n: int


def project(f, seat):
    """Actor token order is local. Only the environment adapter receives the binding."""
    require(f.n_seats == 2 and f.is_obs and seat in (0, 1) and not f.overflow and
            not f.elided and f.hdraw is None, "bad seat or extended frame")
    s = f.table(T.SEATS)
    require(len(s) == 2 and int(s[0, S.SEAT]) == 0 and int(s[1, S.SEAT]) == 1,
            "noncanonical seating")
    g, cards, cr, intents = f.gvals, f.table(T.CARDS), f.table(T.CREATURES), f.table(T.INTENTS)
    hand = [x for x in cards if x[C.SEAT] == seat and x[C.ZONE] == Zone.HAND]
    enemies = [(j, x) for j, x in enumerate(cr) if x[E.KIND] == CreatureKind.ENEMY and x[E.ALIVE]]
    picks = tuple(j for j, a in enumerate(f.actions) if a[A.SEAT] == seat)
    require(picks, "no local action")
    length = 1 + len(hand) + len(enemies) + len(picks)
    # No lossy truncation or use of team tensor lengths.
    cats = np.zeros((length, len(DIMS)), dtype=np.int32)
    nums = np.zeros((length, NUM), dtype=np.float32)
    cats[0,0] = STATE
    # A team critic receives only public seat stats and aggregate room facts.
    # No hand IDs, private prompt, actor-only candidates, seed or environment handles.
    p = [float(s[j, k]) / div for j in (seat, 1-seat) for k, div in SEAT_SCALE]
    p += [tanh(int(g[G.COMBAT_ROUND])/6), int(g[G.TOTAL_FLOOR])/10,
          len(enemies)/4, sum(int(e[E.HP]) for _, e in enemies)/120,
          sum(int(e[E.MAX_HP]) for _, e in enemies)/120, sum(int(e[E.BLOCK]) for _, e in enemies)/40,
          min((int(e[E.HP]) for _,e in enemies), default=0)/60,
          max((int(e[E.HP]) for _,e in enemies), default=0)/60,
          len(intents)/5, sum(max(0,int(x[I.HITS])) for x in intents)/8]
    public = np.array(p, dtype=np.float32)
    nums[0,:PUBLIC] = public
    # Only incoming, displayed per-seat intent damage. Never a hidden HP simulation.
    by_enemy = {}
    for x in intents:
        j = int(x[I.OWNER_ROW])
        data = by_enemy.setdefault(j, [0, 0])
        hits = max(0, int(x[I.HITS]))
        data[0] += max(0, int(x[I.DMG_SEAT0 + seat])) * hits
        data[1] += hits
    nums[0,PUBLIC:PUBLIC+4] = (sum(x[0] for x in by_enemy.values())/30,
                               float(f.kind == Kind.CARD_SELECT), float(f.kind == Kind.COMBAT),
                               int(s[seat, S.GOLD])/200)

    def own_card(i, x):
        require(x[C.SEAT] == seat and x[C.ZONE] in (Zone.HAND, Zone.CHOICE, Zone.OFFER),
                "card outside local visible sources")
        cid = int(x[C.CARD_ID])
        require(0 <= cid < 1024, "unexpected card vocabulary")
        cats[i,2] = cid
        nums[i,:6] = (int(x[C.ENERGY_COST])/4, int(x[C.UPGRADE_LEVEL])/2,
                      int(x[C.POS])/10, float(x[C.ZONE] == Zone.HAND),
                      float(x[C.ZONE] == Zone.CHOICE), int(x[C.REPLAY_COUNT])/4)

    def target(i, j):
        require(0 <= j < len(cr), "bad creature ref")
        e = cr[j]
        enemy = e[E.KIND] == CreatureKind.ENEMY
        cats[i,4] = 3 if enemy else 1 if e[E.SEAT] == seat else 2
        if enemy:
            cats[i,3] = int(e[E.MODEL_ID])
        dmg, hits = by_enemy.get(j, (0,0))
        nums[i,8:16] = (int(e[E.HP])/60, int(e[E.MAX_HP])/60, int(e[E.BLOCK])/30,
                         int(e[E.POS])/6 if enemy else 0, float(e[E.ALIVE]),
                         float(e[E.HITTABLE]), dmg/30, hits/6)

    for i, x in enumerate(hand, 1):
        cats[i,0] = HAND
        own_card(i, x)
    for i, (j, _) in enumerate(enemies, 1 + len(hand)):
        cats[i,0] = FOE
        target(i, j)
    for i, j in enumerate(picks, length-len(picks)):
        a = f.actions[j]
        verb = Verb(int(a[A.VERB]))
        require(verb not in (Verb.INVALID, Verb.UNDO_END_TURN), "invalid or disabled action")
        cats[i,0:2] = (ACTION, verb)
        table, row = int(a[A.SRC_TABLE]), int(a[A.SRC_ROW])
        if table == -1:
            require(row == -1, "partial source")
        else:
            require(0 <= table < len(f.tables), "unrecognized source")
            tab = f.table(table)
            require(0 <= row < len(tab), "bad source ref")
            x = tab[row]
            if table == T.CARDS:
                own_card(i, x)
            elif table == T.POTIONS:
                require(x[P.SEAT] == seat and 0 <= x[P.POTION_ID] < 512, "invalid potion")
                cats[i,2] = 1024 + int(x[P.POTION_ID])
                nums[i,6] = int(x[P.SLOT])/5
            elif table == T.CREATURES:
                target(i, row)
            elif table == T.OPTIONS:
                require(x[O.SEAT] == seat and 0 <= x[O.KEY_ID] < 512, "invalid option")
                cats[i,2] = 1536 + int(x[O.KEY_ID])
                nums[i,7] = int(x[O.POS])/10
            else:
                raise RuntimeError(f"unreviewed combat source table {table}")
        t = int(a[A.TGT_ROW])
        if t != -1:
            target(i,t)
    require((cats >= 0).all() and (cats < DIMS).all() and np.isfinite(nums).all(), "token bounds")
    return View(cats, nums, public, len(picks)), picks
