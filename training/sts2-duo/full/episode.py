"""One native game from the opening menu to an actual terminal. No combat-count cap."""
from protocol import (FLAGS,PLAN,TRAIN,CASE,HEAD,ACTOR,wire_id,require,sha,load,PREV,actor_sign)
from battle import FirstFight,choose_seat,record_observation,project as project_combat
from menu import project_menu,describe
from rollout import hp,enemies,decode
from streams import Diary,Local,Request
from residual import runtime,frozen,fixed,read_ema,fingerprint,Policy
from spire import proto
from spire.schema import (G,SeatCol as S,Table as T,Kind,ActionCol as A,Verb,Result,TerminalReason,
                          CardCol as C,PotionCol as P,CreatureCol as EC,CreatureKind)
from collections import Counter
from time import perf_counter_ns as tick
import numpy as np
import hashlib


def model():
    runtime()
    prior = frozen()
    actor_sign()
    parent = load(PREV/"registration.json")["interface"]
    adapter = read_ema(HEAD,parent,"paired_h",4801)
    pi = Policy(prior,adapter,"full")
    check(pi)
    return pi


def check(pi):
    import torch
    fixed(pi.prior)
    require(not pi.head.training and all(not p.requires_grad and p.grad is None for p in pi.head.parameters())
            and fingerprint(pi.head)==ACTOR and not torch.cuda.is_initialized(),"actor drift")


def fields(f,col):
    return [int(x[col]) for x in f.table(T.SEATS)]


def counters(f):
    return [int(f.gvals[k]) for k in (G.COMBATS_WON,G.ELITES_WON,G.BOSSES_WON)]


def decision(f,preferred,diary,mend,vocab):
    seat = choose_seat(f,preferred)
    joint = f.kind==Kind.COMBAT and f.gvals[G.ACTING_SEAT]==-1
    require(seat in (0,1) and int(f.gvals[G.ACTING_SEAT]) in (-1,seat),"wrong seat")
    combat = bool(f.gvals[G.IN_COMBAT] or f.kind==Kind.COMBAT)
    if combat:
        v,b = project_combat(f,seat)
        q = Local(v,0,seat,f.kind,-1,None,None)
        return q,b,None,None,joint
    v,b = project_menu(f,seat,mend)
    choices = describe(f,seat,b,0,vocab)["choices"]
    key,q = diary.before(Request(v,1,seat,f.kind),choices)
    return q,b,key,choices,joint


def latest_action(f,a,vocab):
    verb = Verb(int(a[A.VERB])).name
    t,r = int(a[A.SRC_TABLE]),int(a[A.SRC_ROW])
    if t==T.CARDS and r>=0:
        verb+="/"+vocab.name("card",int(f.table(T.CARDS)[r,C.CARD_ID]))
    elif t==T.POTIONS and r>=0:
        verb+="/"+vocab.name("potion",int(f.table(T.POTIONS)[r,P.POTION_ID]))
    return verb


def result(f):
    reason = TerminalReason(int(f.gvals[G.TERMINAL_REASON]))
    if f.result==Result.WIN and reason==TerminalReason.WIN:
        return "win"
    if f.result==Result.LOSS and reason==TerminalReason.DEATH:
        return "loss"
    if reason in (TerminalReason.DECISION_CAP,TerminalReason.COMBAT_TURN_CAP,TerminalReason.OTHER_TRUNCATION):
        return "cap"
    if f.result==Result.ABORTED:
        return "abort"
    raise RuntimeError(f"inconsistent terminal {f.result} {reason.name}")


def point(f,vocab):
    g = f.gvals
    return dict(act=1+int(g[G.ACT_INDEX]),region=vocab.name("act",int(g[G.ACT_ID])),
        floor=int(g[G.TOTAL_FLOOR]),local=int(g[G.ACT_FLOOR]),
        coord=[int(g[G.CUR_ROW]),int(g[G.CUR_COL])],room=vocab.name("enum:RoomType",int(g[G.ROOM_TYPE])))


class History:
    """Write-only diagnostics, kept separate from the two actor memories."""
    def __init__(self,vocab):
        self.vocab = vocab
        self.floors = []
        self.fights = []
        self.active = None
        self.actions = [[0,0],[0,0]]
        self.moves = []
        self.menu = []
        self.kinds = Counter()
        self.actions_free = 0
        self.downs = []
        self.victories = []
        self.final_action = None
        self.min_gap = float("inf")

    def arrive(self,f):
        p = point(f,self.vocab)
        if not self.floors or (p["act"],p["floor"])!=(self.floors[-1]["act"],self.floors[-1]["floor"]):
            self.floors.append(dict(**p,step=int(f.step_id),hp=hp(f),max_hp=fields(f,S.MAX_HP),
                deck=fields(f,S.DECK_COUNT),gold=fields(f,S.GOLD),wins=counters(f),rooms=[],events=[]))
        position = self.floors[-1]
        if p["room"] not in position["rooms"]:
            position["rooms"].append(p["room"])
        if f.kind==Kind.EVENT:
            ev = self.vocab.name("event",int(f.gvals[G.EVENT_ID]))
            if ev not in position["events"]:
                position["events"].append(ev)
        return p

    def accept(self,f,nxt,q,b,j,key,choices,joint,z,p):
        seat = q.seat
        native = int(b[j])
        a = f.actions[native]
        combat = q.stage==0
        ix = int(f.step_id)
        verb = Verb(int(a[A.VERB]))
        label = latest_action(f,a,self.vocab) if combat else choices[j]
        self.kinds[Kind(f.kind).name]+=1
        self.actions[q.stage][seat]+=1
        self.actions_free+=int(len(b)>1)
        self.moves.append([native,seat,int(verb),int(joint),len(b)])
        if len(b)>1:
            pair = np.partition(np.asarray(z,dtype=np.float64),-2)[-2:]
            self.min_gap = min(self.min_gap,float(pair[1]-pair[0]))
        self.final_action = dict(step=ix,seat=seat,move=label,hp=hp(f),block=fields(f,S.BLOCK),
                kind=Kind(f.kind).name,combat=combat,alive=fields(f,S.ALIVE),**p)
        if nxt.is_terminal:
            # Diagnostics use the public frame before the last accepted choice.
            # One STEP may resolve several effects. Do not infer a killing blow.
            self.final_action.update(energy=fields(f,S.ENERGY),legal=len(b),
                   enemies=[dict(id=self.vocab.name("monster",int(x[EC.MODEL_ID])),
                                hp=int(x[EC.HP]),block=int(x[EC.BLOCK]),alive=int(x[EC.ALIVE]))
                          for x in f.table(T.CREATURES) if x[EC.KIND]==CreatureKind.ENEMY])
        if combat:
            if self.active is None:
                self.active = dict(**p,step=ix,enemies=enemies(f,self.vocab),hp=hp(f),
                    deck=fields(f,S.DECK_COUNT),max_hp=fields(f,S.MAX_HP),gold=fields(f,S.GOLD),
                    actions=[0,0],cards=[0,0],potions=[0,0],end_turn=[0,0],rounds=0,first_down=None,
                    energy_at_end=[0,0],first_hp_below_half=None)
                self.fights.append(self.active)
            battle = self.active
            battle["rounds"] = max(battle["rounds"],int(f.gvals[G.COMBAT_ROUND]))
            battle["actions"][seat]+=1
            battle["cards"][seat]+=int(verb==Verb.PLAY_CARD)
            battle["potions"][seat]+=int(verb==Verb.USE_POTION)
            battle["end_turn"][seat]+=int(verb==Verb.END_TURN)
            if verb==Verb.END_TURN:
                battle["energy_at_end"][seat]+=max(0,fields(f,S.ENERGY)[seat])
            if battle["first_hp_below_half"] is None and 2*sum(hp(f))<=sum(battle["max_hp"]):
                battle["first_hp_below_half"]=ix
        else:
            # Audit the visible local menu only after STEP has been accepted.
            # Never use these receipts as inputs or use them to change a decision.
            audit = f.kind in (Kind.REWARD,Kind.REST,Kind.CARD_REWARD)
            self.menu.append(dict(step=ix,seat=seat,floor=p["floor"],act=p["act"],kind=Kind(f.kind).name,
                        move=label,n=len(b),family=q.family,prior_visits=int(q.hist[:,0].sum()),
                        chosen_before=int(q.hist[j,0]),selected=j,options=list(choices) if audit else [],
                        hp=hp(f)[seat],after_hp=hp(nxt)[seat],gold=fields(f,S.GOLD)[seat],
                        after_gold=fields(nxt,S.GOLD)[seat]))
        newly_down = [i for i,(x,y) in enumerate(zip(fields(f,S.ALIVE),fields(nxt,S.ALIVE))) if x and not y]
        if newly_down:
            self.downs.append(dict(step=ix+1,indices=newly_down,act=p["act"],floor=p["floor"],
                             combat=combat,round=int(f.gvals[G.COMBAT_ROUND])))
            if combat and self.active["first_down"] is None:
                self.active["first_down"]=self.downs[-1]
        previous,new = counters(f),counters(nxt)
        require(all(0<=b-a<=1 for a,b in zip(previous,new)),"nonmonotonic native counters")
        won = previous[0]!=new[0]
        if won:
            self.victories.append(dict(step=ix+1,floor=int(nxt.gvals[G.LAST_WON_TOTAL_FLOOR]),
                act=p["act"],room=self.vocab.name("enum:RoomType",int(nxt.gvals[G.LAST_WON_ROOM_TYPE])),
                counters=new))
        if self.active is not None and (won or nxt.is_terminal or
                (not nxt.gvals[G.IN_COMBAT] and nxt.kind!=Kind.COMBAT)):
            status = "won" if won else result(nxt) if nxt.is_terminal else "departed"
            self.active.update(end=ix+1,status=status,end_hp=hp(nxt),last_action=label)
            self.active = None

    def finish(self,f):
        last = self.arrive(f)
        status = result(f)
        c,e,b = counters(f)
        require(len(self.victories)==c and self.active is None and len(self.moves)==f.step_id,
                "incomplete terminal record")
        return dict(result=status,reason=TerminalReason(int(f.gvals[G.TERMINAL_REASON])).name,
             abort_code=int(f.gvals[G.ABORT_REASON]),terminal=last,hp=hp(f),max_hp=fields(f,S.MAX_HP),
             highest_floor=max(x["floor"] for x in self.floors),highest_act=max(x["act"] for x in self.floors),
             fights_won=c,elites_won=e,bosses_won=b,actions=self.actions,free=self.actions_free,
             prompts=dict(self.kinds),final_action=self.final_action,downs=self.downs,steps=len(self.moves),
             fights=self.fights,floors=self.floors,menu=self.menu,moves=self.moves,victories=self.victories,
             min_gap=self.min_gap if self.actions_free else None)


class FullHost(FirstFight):
    def game(self,seed,index,policy,latency,split="dev"):
        self.n+=1
        self.last=dict(seed=seed,index=index,step=0,stage="RESET")
        start = tick()
        f = decode(self.exchange(proto.encode_reset(proto.ResetCmd(
            (self.silent,self.silent),10,wire_id(seed),flags=FLAGS))))
        require(f.is_obs and f.step_id==0 and f.n_seats==2 and f.gvals[G.ASCENSION]==10 and
                self.vocab.name("enum:GameMode",int(f.gvals[G.GAME_MODE]))=="Standard" and
                all(int(s[S.CHARACTER_ID])==self.silent for s in f.table(T.SEATS)) and
                counters(f)==[0,0,0] and int(f.gvals[G.ACT_INDEX])==0,"expected fresh Standard A10 duo")
        tracker = History(self.vocab)
        diary = Diary()
        preferred = index%2
        count = policy.calls
        episode = int(f.episode_id)
        trace = hashlib.sha256()
        while f.is_obs:
            i = int(f.step_id)
            require(i==len(tracker.moves) and int(f.episode_id)==episode,"stale native frame")
            p = tracker.arrive(f)
            self.last = dict(seed=seed,index=index,step=i,stage=Kind(f.kind).name,
                             point=p,hp=hp(f),wins=counters(f),recent=tracker.menu[-5:])
            record_observation(trace,f)
            t = tick()
            q,b,key,choices,joint = decision(f,preferred,diary,self.mend,self.vocab)
            if joint:
                preferred = 1-q.seat
            scores, = policy([q])
            require(len(scores)==len(b)==q.view.n and np.isfinite(scores).all(),"score shape")
            j = int(np.argmax(scores))
            native = int(b[j])
            a = f.actions[native]
            require(int(a[A.SEAT])==q.seat and int(a[A.VERB]) not in (Verb.UNDO_END_TURN,Verb.INVALID),
                    "unbound local action")
            latency[min(10000000,(tick()-t)//1000)]+=1
            trace.update(native.to_bytes(4,"little"))
            nxt = decode(self.exchange(proto.encode_step(i,native)))
            require(nxt.step_id==i+1 and nxt.episode_id==episode and (nxt.is_obs or nxt.is_terminal),
                    "unacknowledged choice")
            if choices is not None:
                diary.ack(q.seat,key,j,choices[j])
            tracker.accept(f,nxt,q,b,j,key,choices,joint,scores,p)
            f = nxt
        require(f.is_terminal and policy.calls-count==f.step_id==f.gvals[G.POLICY_DECISIONS],
                "native decision totals")
        record_observation(trace,f)
        info = tracker.finish(f)
        return dict(seed=seed,index=index,split=split,episode=episode,priority=index%2,
                    trace=trace.hexdigest(),wall_s=(tick()-start)/1.e9,**info)
