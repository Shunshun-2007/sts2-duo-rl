"""A frozen replay in two isolated Python workers, one native offline host. No network or game UI."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import math
import sys
import uuid

from act_base import (ROOT, ROUTE, TOOL, MODE, PARENT, STOCK_FILE, require, card_state, digest, load,
                      atomic, normalized, headroom, validate as game_check)
from act_plan import STREAMS, training
from act_proof import RELEASE, state
from act_eval import validate, lock_test
from act_scores import score, clean

WIRE = "act-seat/4"
FIELDS = ("seat","seq","local","counts","phase","wire")
PHASES = (None,"climb","boss","early")
MENUS = ("path","offer","camp","shop")
CHECKS = ("seat","sequence","seed","inventory","hidden","phase")


def code_id():
    return digest({q.name:normalized(q) for q in
                   (Path(__file__),ROUTE/"twin_probe.py",ROUTE/"seat_worker.py",TOOL/"act_model.py",
                    TOOL/"act_controller.py",TOOL/"act_path.py",ROUTE/"pick_model.py",ROUTE/"stock_actor.py",
                    TOOL/"act_prep_model.py",TOOL/"act_prep_spec.py")})


def binding(rep,path=False,continued=False,prepared=False,rescue=False,mirror=False,visible=False,
            deck=False,focus=False,adapt=False):
    lock,bank = training()
    weights = state(RELEASE,lock,f"E-{rep}")
    route = None
    prep = None
    require(sum((path,continued,prepared,rescue,mirror,visible,deck,focus,adapt))<=1,"choose one evaluation")
    if continued or prepared or rescue or mirror or visible or deck or focus or adapt:
        from act_continue import BASE,reserve,seal,deploy,BUNDLE
        require(rep==BASE and not path,"continued replay has its own model and route")
        reg,route = reserve(lock,bank)
        study = seal(lock,reg)
        key = "long-E"
        weights = deploy(lock,reg,BUNDLE,key)
        folder = ROOT/"docs/results-acts-continue/scores"
        if mirror or visible:
            if mirror:
                import act_mirror as paired
                folder = ROOT/"docs/results-acts-mirror/scores"
            else:
                import act_visible as paired
                folder = ROOT/"docs/results-acts-visible/scores"
            registered = paired.reserve(reg)
            study = paired.seal(lock,reg,registered)
            weights = paired.variant(weights,registered)
            key = paired.KEY
        if prepared or rescue or deck or focus or adapt:
            from act_prep import seal as prep_study,publish
            from act_prep_spec import reserve as prep_protocol
            ready = prep_protocol(reg)
            study = prep_study(lock,reg,ready)
            key = "ready-deck" if deck or focus else "ready-both"
            prep = publish(lock,reg,ready)
            folder = ROOT/"docs/results-acts-ready/scores"
            if adapt:
                import act_adapt as fitted
                registered = fitted.reserve(lock,reg,ready)
                study = fitted.seal(lock,reg,ready,registered)
                key = fitted.KEYS[1]
                weights = fitted.variant(weights,fitted.publish(registered,weights,prep),key)
                folder = ROOT/"docs/results-acts-adapt/scores"
            elif focus:
                import act_focus as focused
                registered = focused.reserve(lock,reg,ready)
                study = focused.seal(lock,reg,ready,registered)
                key = focused.KEY
                prep = focused.publish(registered,weights,prep)
                folder = ROOT/"docs/results-acts-focus/scores"
            elif rescue:
                import act_rescue as sil
                registered = sil.reserve(ready)
                study = sil.seal(lock,reg,ready,registered)
                key = "ready-sil-E"
                weights = sil.variant(weights,sil.publish(registered,weights),key)
                folder = ROOT/"docs/results-acts-rescue/scores"
    elif path:
        from act_path_eval import path_test,FILE,verify
        d = load(FILE)
        route = verify(d,bank,load(RELEASE/"bank.json"))
        study = path_test(lock,d)
        key = f"P-{rep}"
        folder = ROOT/"docs/results-acts-path/scores"
    else:
        study = lock_test(lock)
        key = f"E-{rep}"
        folder = ROOT/"docs/results-acts/scores"
    group = load(folder/(key+".json"))
    rows = validate(group,study,key)
    # Fixed rule, not a second sample for estimating performance.
    selected = {0,1}
    for field in ("boss","fight2","first2"):
        idx = next((i for i,r in enumerate(rows) if r[field]),None)
        if idx is not None:
            selected.add(idx)
    subset = [rows[i] for i in sorted(selected)]
    parent = bank["design"]["models"][PARENT]
    campaign = load(ROOT/"models/a10/index.json")["identity"]
    packet = dict(campaign=campaign,parent=parent,stock=load(STOCK_FILE)["final"]["actor"],
                  cards=card_state(),heads=weights["heads"],route=route,prep=prep,
                  menu_scope=("ready-deck" if deck or focus or adapt else "ready-both") if prep is not None else None)
    tag = dict(schema=WIRE,code=code_id(),model=key,weights=digest(packet),test=study["identity"],
               indices=sorted(selected),live=False,checks=list(CHECKS))
    return tag,packet,subset,bank


def header(d,seat,seq):
    require(type(d) is dict and set(d)==set(FIELDS) and d["wire"]==WIRE
            and type(d["seat"]) is type(d["seq"]) is int and (d["seat"],d["seq"])==(seat,seq)
            and (d["phase"] in PHASES+MENUS) and type(d["counts"]) is list and len(d["counts"])==2
            and all(type(x) is int and 0<=x<=4096 for x in d["counts"])
            and (d["phase"] is None or d["local"]["stage"]==int(d["phase"] in MENUS)),"unexpected local request")


def worker(a):
    from types import SimpleNamespace
    from seat_worker import unpack, send, LIMIT, verified0
    from evaluate_duo import actor
    from campaign import verify_ema
    from shared_duo import prior, runtime, torch, np
    from stock_actor import features,decode
    from pick_model import factors,Delta
    from act_model import CombatDelta,inputs
    from act_path import rerank
    from act_prep_model import Update,SCOPES,project as menu_input,revise
    from menu import Kind
    runtime()
    verified0(live=False)
    packet = load(a.packet)
    require(set(packet)=={"campaign","parent","stock","cards","heads","route","prep","menu_scope"} and
            ((packet["prep"] is None and packet["menu_scope"] is None) or
             (packet["prep"] is not None and packet["menu_scope"] in ("ready-both","ready-deck"))) and
            set(packet["heads"])==set(PHASES[1:]),"numeric models only")
    campaign = packet["campaign"]
    require(verify_ema(a.parent/"train"/PARENT,PARENT,campaign)["model"]==packet["parent"],"wrong parent")
    core = actor(a.parent,PARENT,campaign,prior())
    stock = decode(packet["stock"])
    card = Delta.load(packet["cards"]).requires_grad_(False)
    heads = {k:CombatDelta.unpack(v) for k,v in packet["heads"].items()}
    prep = Update.unpack(packet["prep"]) if packet["prep"] is not None else None
    send(dict(wire=WIRE,seat=a.seat,code=code_id(),weights=digest(packet)))
    seq = 0
    with torch.no_grad():
        while True:
            raw = sys.stdin.buffer.readline(LIMIT+1)
            if not raw:
                break
            require(len(raw)<=LIMIT and raw.endswith(b"\n"),"frame bounds")
            d = json.loads(raw)
            header(d,a.seat,seq)
            q = unpack(d["local"],a.seat)
            z = core([q])[0]
            adj = features(q,*d["counts"])
            if adj is not None:
                z = z+stock([SimpleNamespace(factors=adj,view=q.view)])[0].numpy()
            offer = factors(q)
            if offer is not None:
                require(adj is None,"overlap")
                z = z+card(*(torch.from_numpy(x) for x in offer)).numpy()
            if d["phase"]=="path":
                require(packet["route"] is not None and q.kind==Kind.MAP,"unexpected travel request")
                z = rerank(q,z,packet["route"],3)
            elif d["phase"] in MENUS:
                allowed = {"camp":(Kind.REST,Kind.CARD_SELECT),"shop":(Kind.SHOP,Kind.CARD_SELECT),
                           "offer":(Kind.CARD_REWARD,)}
                require(prep is not None and q.kind in allowed[d["phase"]],"invalid menu phase")
                z = revise(z,menu_input(q,z,d["phase"],SCOPES[packet["menu_scope"]]),prep)
            elif d["phase"] is not None:
                info = inputs(q)
                if info is not None:
                    z = heads[d["phase"]].scores(z,info)
            require(z.shape==(q.view.n,) and np.isfinite(z).all() and core.calls==seq+1,"actor call")
            send(dict(seat=a.seat,seq=seq,index=int(z.argmax())))
            seq += 1


def check(receipt,tag,rows):
    require(set(receipt)=={"binding","games","clients","native"} and receipt["binding"]==tag
            and len(receipt["games"])==len(rows) and receipt["native"]==[clean(rows)]
            and len(receipt["clients"])==2,"different model, protocol or host totals")
    counts = [0,0]
    for actual,r in zip(receipt["games"],rows,strict=True):
        require(set(actual)=={"index","trace","seats"} and actual["index"]==r["index"] and
                actual["trace"]==r["trace"] and len(actual["seats"])==2 and
                all(type(n) is int and n>0 for n in actual["seats"]) and sum(actual["seats"])==r["steps"],
                "changed replay")
        for i,n in enumerate(actual["seats"]):
            counts[i] += n
    for i,c in enumerate(receipt["clients"]):
        times = c["latency_ms_p50_p95_p99"]
        require(c["seat"]==i and c["calls"]==counts[i] and c["projection_bytes"]>0 and
                len(times)==3 and times==sorted(times) and all(math.isfinite(t) and t>=0 for t in times),
                "bad process receipt")
    print("PASS",tag["model"],len(rows),"matched games",counts,"decisions by seat",flush=True)


def replay(a,tag,packet,rows,bank):
    from dataclasses import dataclass,fields
    from time import perf_counter_ns
    from seat_worker import pack,unpack,LIMIT
    from twin_probe import Client
    from stock_spec import design
    from stock_train import Ledger
    from stock_actor import own
    from shared_duo import S,T,G,Kind,LocalState,project,runtime,np
    from act_controller import Phase
    from act_prep_model import room_marker
    from venue import RunJob
    from act_host import Arenas
    from stock_scoring import verify_native
    from checks import checksum
    runtime()
    cfg,_ = design(a.parent)
    require(digest(cfg)==bank["design"]["stock_digest"],"engine or parent drift")
    headroom(a.out)
    home = a.out/("twin-"+tag["model"]+"-"+uuid.uuid4().hex[:10])
    home.mkdir(parents=True)
    path = home/"weights.json"
    atomic(path,packet)
    phase = Phase()

    @dataclass(slots=True)
    class Local(LocalState):
        counts: object = None
        slot: object = None

    def perceive(f,*args):
        q = project(f,*args)
        counts = [len(own(f,q.seat)),int(f.table(T.SEATS)[q.seat,S.POTION_SLOTS])]
        slot = phase.read(f,q,args[-1])
        if packet["route"] is not None and q.kind==Kind.MAP and f.gvals[G.ACT_INDEX]==0:
            slot = "path"
        elif packet["prep"] is not None and q.stage:
            slot = room_marker(f,q,args[-1])
        return Local(**{x.name:getattr(q,x.name) for x in fields(LocalState)},
                     counts=counts,slot=slot)

    class Channel(Client):
        def __init__(self,i):
            self.seat,self.d,self.seq,self.bytes = i,home,0,0
            self.cmd = [sys.executable,"-B","-u",str(Path(__file__).resolve()),"worker",
                        "--seat",str(i),"--parent",str(a.parent),"--packet",str(path)]
            self.hello = dict(wire=WIRE,seat=i,weights=tag["weights"],code=tag["code"])
            self.latency = []

        def decide(self,q):
            require(q.seat==self.seat,"misrouted observation")
            start = perf_counter_ns()
            doc = pack(q)
            req = dict(wire=WIRE,seat=q.seat,seq=self.seq,local=doc,counts=q.counts,phase=q.slot)
            if not self.seq:
                for bad in (dict(req,seat=1-q.seat),dict(req,seq=1),dict(req,seed=1),dict(req,counts=[1,2,3]),
                            dict(req,local=dict(doc,enemy_hand=[])),dict(req,phase="private")):
                    try:
                        header(bad,self.seat,0)
                        unpack(bad["local"],self.seat)
                    except RuntimeError:
                        continue
                    raise RuntimeError("accepted forbidden local fields")
            line = json.dumps(req,separators=(",",":"),allow_nan=False).encode()+b"\n"
            require(len(line)<=LIMIT,"oversized local observation")
            self.bytes += len(line)
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            ans = self.read(40)
            require(set(ans)=={"seat","seq","index"} and all(type(x) is int for x in ans.values())
                    and ans["seat"]==q.seat and ans["seq"]==self.seq and 0<=ans["index"]<q.view.n,
                    "invalid decision")
            self.seq += 1
            self.latency.append((perf_counter_ns()-start)/1.e6)
            indicator = np.zeros(q.view.n,np.float32)
            indicator[ans["index"]] = 1.
            return indicator

    jobs = [RunJob(r["seed"],r["index"],"test","greedy",0) for r in rows]
    ledger = Ledger()
    with checksum(a.native),ExitStack() as stack:
        channels = [stack.enter_context(Channel(i)) for i in range(2)]
        with Arenas(home/"native",1,perceive,MODE) as env:
            games,_ = env.collect(jobs,lambda qs:[channels[q.seat].decide(q) for q in qs],audit=ledger)
    ledger.attach(games)
    verify_native(home,[g.row for g in games],env.summaries)
    runs = []
    for g,r in zip(games,rows,strict=True):
        x = g.row
        game_check(x,"test",r["index"])
        require(score(x)==r,"local workers produced a different team trajectory")
        runs.append(dict(index=x["index"],trace=x["trace"],seats=[sum(t[i] for t in x["actions"]) for i in range(2)]))
    doc = dict(binding=tag,games=runs,clients=[c.summary() for c in channels],native=env.summaries)
    check(doc,tag,rows)
    atomic(home/"proof.json",doc)
    print("Recorded",home/"proof.json",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("run","verify","worker"))
    p.add_argument("--rep",type=int,choices=STREAMS,default=STREAMS[0])
    p.add_argument("--route",action="store_true")
    p.add_argument("--continued",action="store_true")
    p.add_argument("--prepared",action="store_true")
    p.add_argument("--rescue",action="store_true")
    p.add_argument("--mirror",action="store_true")
    p.add_argument("--visible",action="store_true")
    p.add_argument("--deck",action="store_true")
    p.add_argument("--focus",action="store_true")
    p.add_argument("--adapt",action="store_true")
    p.add_argument("--seat",type=int,choices=[0,1])
    for name in ("packet","parent","out","native","receipt"):
        p.add_argument("--"+name,type=Path)
    a = p.parse_args()
    if a.action=="worker":
        worker(a)
    else:
        ref,weights,games,bank = binding(a.rep,a.route,a.continued,a.prepared,a.rescue,a.mirror,a.visible,
                                        a.deck,a.focus,a.adapt)
        if a.action=="verify":
            check(load(a.receipt),ref,games)
        else:
            replay(a,ref,weights,games,bank)
