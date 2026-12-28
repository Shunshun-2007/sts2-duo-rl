"""One RESET per team. A lane cannot have two outstanding actions."""
from boot import require, append, dump, sha, FLAGS, VOCAB, CATALOG
from battle import (FirstFight, Trial, Agent, wire_id, proto, record_observation,
                    choose_seat, prefix_view, project as project_combat)
from menu import project_menu, describe, MAP_TYPES
from spire.schema import (G, ActionCol as A, Kind, Result, SeatCol as S, CardCol as C,
                          CreatureCol as E, CreatureKind, Table as T, TerminalReason, Verb, Zone)
from dataclasses import dataclass
import numpy as np
from contextlib import ExitStack
from time import perf_counter as clock
from pathlib import Path
import hashlib
import re

STAGES = ("battle1","macro","battle2")
STATUS = re.compile(
    r"serve done: exit 0, (\d+) episodes \(0 win, (\d+) loss, 0 truncated, 0 aborted, (\d+) abandoned\), "
    r"(\d+) decisions, 0 errors, debug episodes 0, debug RESETs refused 0, .*?"
    r"order violations 0, choice order 0, unmapped refs 0, overflows 0, UNK lookups 0")


@dataclass(slots=True)
class Job:
    seed: str
    index: int
    split: str
    method: str
    root: int


@dataclass(slots=True)
class Request:
    view: object
    stage: int
    seat: int
    kind: int


@dataclass(slots=True)
class Accepted(Request):
    index: int
    logp: float


def hp(f):
    return [int(x) for x in f.table(T.SEATS)[:,S.HP]]


def enemies(f,vocab):
    return [vocab.name("monster",int(x[E.MODEL_ID])) for x in f.table(T.CREATURES)
            if x[E.KIND]==CreatureKind.ENEMY]


def own_decks(f,vocab):
    # Diagnostic only. Does not feed either actor and contains no draw order.
    return [sorted([vocab.name("card",int(x[C.CARD_ID]))+"+"+str(x[C.UPGRADE_LEVEL])
                    for x in f.table(T.CARDS)
                    if x[C.SEAT]==seat and x[C.ZONE]==Zone.DECK for _ in range(int(x[C.COUNT]))])
            for seat in (0,1)]


def decode(f):
    require(not f.is_error,"host protocol error")
    require((f.vocab_hash&0xffffffff,f.catalog_hash&0xffffffff)==(VOCAB,CATALOG),
            "wire schema or vocab changed")
    require(f.hdraw is None and not f.elided and not f.overflow and f.auto_steps==0,
            "hidden, elided, overflow or auto action")
    return f


class Lane(FirstFight):
    def __init__(self, log, lane):
        super().__init__(log,verify=True)
        self.lane=lane
        self.accepted=self.native_wins=self.losses=self.capped=0
        self.last_ended_win=False

    def send(self,cmd):
        require(self.deadline is None,"pending response")
        self.deadline=clock()+90
        self.child.stdin.write(cmd)
        self.child.stdin.flush()

    def receive(self):
        require(self.deadline is not None,"nothing in flight")
        try:
            raw=proto.read_message(self.child.stdout)
        finally:
            self.deadline=None
        require(raw is not None,"offline host connection lost")
        return decode(proto.parse_frame(raw,verify_hashes=True))

    def reconcile(self):
        txt=Path(self.log).read_text(encoding="utf-8-sig",errors="replace")
        m=STATUS.search(txt)
        require(m is not None,f"host warnings or failure in {self.log}")
        episodes,losses,abandoned,decisions=map(int,m.groups())
        pending=episodes-losses-abandoned
        require(episodes==self.n==self.native_wins+self.losses+self.capped and losses==self.losses
                and pending in (0,int(self.last_ended_win)) and
                decisions==self.accepted+self.native_wins+self.capped,"native counters vs acknowledged actions")
        return dict(lane=self.lane,episodes=episodes,losses=losses,two_wins=self.native_wins,
                    capped=self.capped,abandoned=abandoned,pending=pending,accepted=self.accepted,
                    host_frames=decisions,log=Path(self.log).name,sha256=sha(self.log))

    def play(self,job,keep=True,audit=None):
        """Yield a wire request or a local inference request. Never read ahead."""
        idx,seed=job.index,job.seed
        tag={"train":1,"dev":2,"qa":3}[job.split]
        require(job.method in ("sample","greedy"),"unknown sampling method")
        pre=[Agent(self.prefix,np.random.SeedSequence([18073,tag,idx,j])) for j in (0,1)]
        # Independent phase streams keep a menu ablation from consuming combat draws.
        rng=[[np.random.default_rng(np.random.SeedSequence([job.root,tag,idx,k,j]))
              for j in (0,1)] for k in range(3)]
        self.last=dict(index=idx,seed=seed,split=job.split,step=0,phase="reset",lane=self.lane)
        start=clock()
        f=yield proto.encode_reset(proto.ResetCmd((self.silent,self.silent),10,wire_id(seed),flags=FLAGS))
        self.n+=1
        ep=int(f.episode_id)
        require(f.is_obs and f.step_id==0 and f.n_seats==2 and f.gvals[G.ASCENSION]==10
                and self.vocab.name("enum:GameMode",f.gvals[G.GAME_MODE])=="Standard"
                and all(x==self.silent for x in f.table(T.SEATS)[:,S.CHARACTER_ID])
                and f.gvals[G.COMBATS_WON]==0, "bad Standard A10 RESET")
        preferred=idx%2
        total=wins=0
        prefix_n=opening_ts=opening=first_hash=None
        trace=hashlib.sha256()
        menu,steps,starts=[],[],[]
        phase_counts=[[0,0] for _ in STAGES]
        choices=[[0,0] for _ in STAGES]
        rounds=[0,0]
        ends=[0,0]
        plays=[0,0]
        first_hp=None
        min_alive=2
        b1_decks=b2_decks=None
        capped=False
        while f.is_obs:
            g=f.gvals
            floor=int(g[G.TOTAL_FLOOR])
            combat=bool(g[G.IN_COMBAT] or f.kind==Kind.COMBAT)
            self.last.update(step=total,kind=int(f.kind),wins=wins,episode=ep,
                             phase="combat" if combat else "menu")
            require(f.step_id==total and f.episode_id==ep and g[G.COMBATS_WON]==wins,
                    "stale frame or victory count")
            if total>=2048:
                require(not keep and job.split in ("dev","qa"),"unresolved training trace at cap")
                self.capped+=1
                self.last_ended_win=True  # OBS remains pending, as for a short-task win
                capped=True
                break
            require(prefix_n is not None or total<100,"prefix cap")
            seat=choose_seat(f,preferred)
            if f.kind==Kind.COMBAT and g[G.ACTING_SEAT]==-1:
                preferred=1-seat
            record_observation(trace,f)
            if combat and len(starts)==wins:
                if wins==0:
                    prefix_n=total
                    b1_decks=own_decks(f,self.vocab)
                    opening=trace.hexdigest()
                    opening_ts=clock()-start
                else:
                    require(len(starts)==1 and first_hash is not None,"no first win")
                    b2_decks=own_decks(f,self.vocab)
                starts.append(dict(floor=floor,step=total,hp=hp(f),enemies=enemies(f,self.vocab)))
            if len(starts)>wins:
                require(combat and starts[-1]["floor"]==floor,"combat ended without result")
                rounds[wins]=max(rounds[wins],int(g[G.COMBAT_ROUND]))
            min_alive=min(min_alive,int(g[G.PLAYERS_ALIVE]))
            detail=None
            if prefix_n is None:
                v,b=prefix_view(f,seat,self.mend)
                pick=pre[seat].pick(v)
            else:
                stage=2*wins if combat else 1
                require(combat or wins==1,"unexpected post-battle state")
                v,b=project_combat(f,seat) if combat else project_menu(f,seat,self.mend)
                req=Request(v,stage,seat,int(f.kind))
                z=yield req
                z=np.asarray(z,np.float64)
                require(z.shape==(len(b),) and np.isfinite(z).all(),"policy scores")
                if audit is not None:
                    audit(f,seat,v,b,z,stage,job)
                if job.method=="greedy":
                    pick=int(z.argmax())
                    logp=0.
                else:
                    p=np.exp(z-z.max())
                    p/=p.sum()
                    pick=int(rng[stage][seat].choice(len(b),p=p))
                    logp=float(np.log(p[pick]))
                if stage==1:
                    detail=describe(f,seat,b,pick,self.vocab)
            action=int(b[pick])
            a=f.actions[action]
            verb=Verb(int(a[A.VERB]))
            require(a[A.SEAT]==seat and verb not in (Verb.UNDO_END_TURN,Verb.INVALID),"action mismatch")
            trace.update(action.to_bytes(4,"little"))
            f=yield proto.encode_step(total,action)
            total+=1
            require(f.step_id==total and f.episode_id==ep and (f.is_obs or f.is_terminal),
                    "unacknowledged action")
            self.accepted+=1
            if prefix_n is not None:
                phase_counts[stage][seat]+=1
                choices[stage][seat]+=int(len(b)>1)
                ends[seat]+=int(verb==Verb.END_TURN)
                plays[seat]+=int(verb==Verb.PLAY_CARD)
                if detail is not None:
                    menu.append(detail)
                if keep:
                    steps.append(Accepted(v,stage,seat,req.kind,pick,logp))
            turn_wins=int(f.gvals[G.COMBATS_WON])
            if f.is_terminal:
                require(f.result==Result.LOSS and f.gvals[G.TERMINAL_REASON]==TerminalReason.DEATH
                        and turn_wins==wins,"fault, timeout or invalid terminal")
                self.losses+=1
                self.last_ended_win=False
                break
            if turn_wins!=wins:
                require(turn_wins==wins+1==len(starts)
                        and f.gvals[G.LAST_WON_TOTAL_FLOOR]==starts[-1]["floor"],
                        "unconfirmed combat victory")
                wins=turn_wins
                if wins==1:
                    first_hp=hp(f)
                    first=trace.copy()
                    record_observation(first,f)
                    first_hash=first.hexdigest()
                else:
                    self.native_wins+=1
                    self.last_ended_win=True
                    break
        record_observation(trace,f)
        require(prefix_n is not None and total>prefix_n and
                sum(map(sum,phase_counts))==total-prefix_n and
                (not keep or len(steps)==total-prefix_n),"incomplete team trace")
        row=dict(seed=seed,index=idx,split=job.split,method=job.method,priority=idx%2,
                 result="decision_cap" if capped else "two_wins" if wins==2 else "team_death",wins=wins,
                 lane=self.lane,episode=ep,prefix_actions=prefix_n,accepted=total-prefix_n,
                 starts=starts,first_hp=first_hp,end_hp=hp(f),rounds=rounds,min_alive=min_alive,
                 counts=phase_counts,choices=choices,ends=ends,plays=plays,menu=menu,
                 opening=opening,first=first_hash,trace=trace.hexdigest(),b1_decks=b1_decks,b2_decks=b2_decks,
                 wall_s=clock()-start,opening_s=opening_ts)
        return Trial(row,steps)
