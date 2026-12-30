"""Re-run the new joint deployment on the same 1,024 starts in isolated seat processes."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass,fields
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace
import uuid

import act_confirm as c
import act_twin as twin
from act_base import (ROOT,TOOL,BATCH,PARENT,STOCK_FILE,digest,load,require,normalized,atomic,
                      card_state,read_rows)
from act_choice import SIZES,LOCAL,TARGET,file,validate,study,deploy
from act_choice_fit import WIDTH,pick,project as changes
from act_seat_panel import checked,blocks,welcome,read_block

OUTPUT = TARGET/"seats.json"
N = SIZES["test"]


def source(specialized=False):
    d = dict(previous=twin.code_id(),runner=normalized(Path(__file__)),
             fit=normalized(TOOL/"act_choice_fit.py"),panel=normalized(TOOL/"act_seat_panel.py"))
    if specialized:
        d.update(cues=normalized(TOOL/"act_encounter.py"),tests=normalized(TOOL/"act_encounter_twin.py"))
    return digest(d)


def binding():
    ref,(bank,route,menu,policies) = study()
    identity,weights = deploy(ref)
    doc = load(file("test"))
    rows = validate(doc,identity,"test")["joint"]
    packet = dict(campaign=load(ROOT/"models/a10/index.json")["identity"],parent=bank["design"]["models"][PARENT],
                  stock=load(STOCK_FILE)["final"]["actor"],cards=card_state(),heads=policies["deck-E"]["heads"],
                  route=route,prep=menu,coeff=weights)
    tag = dict(schema=twin.WIRE,model="joint",live=False,test=identity,source=doc["digest"],
               code=source(),weights=digest(packet))
    return tag,packet,rows,bank


def worker(a):
    from seat_worker import unpack,send,LIMIT,verified0
    from evaluate_duo import actor
    from campaign import verify_ema
    from shared_duo import prior,runtime,torch,np
    from stock_actor import features,decode
    from pick_model import factors,Delta
    from act_model import CombatDelta,inputs
    from act_path import rerank
    from act_prep_model import Update,SCOPES,project as prepare,revise
    from visible import Kind
    runtime()
    verified0(live=False)
    p = load(a.packet)
    required = {"campaign","parent","stock","cards","heads","route","prep","coeff"}
    require(set(p) in (required,required|{"experts"}) and
            set(p["heads"])==set(twin.PHASES[1:]) and {k:len(w) for k,w in p["coeff"].items()}==WIDTH and
            all(np.isfinite(w).all() for w in p["coeff"].values()),"joint policy packet")
    require(verify_ema(a.parent/"train"/PARENT,PARENT,p["campaign"])["model"]==p["parent"],"parent weights")
    pi = actor(a.parent,PARENT,p["campaign"],prior())
    potions = decode(p["stock"])
    cards = Delta.load(p["cards"]).requires_grad_(False)
    prep = Update.unpack(p["prep"])
    heads = {k:CombatDelta.unpack(m) for k,m in p["heads"].items()}
    experts = {}
    if "experts" in p:
        from act_encounter import visible,CUES
        from tokens import FOE
        require(set(p["experts"])==set(CUES),"incomplete specialist deployment")
        experts = {k:CombatDelta.unpack(v) for k,v in p["experts"].items()}
    send(dict(wire=twin.WIRE,seat=a.seat,code=source(bool(experts)),weights=digest(p)))
    seq = 0
    with torch.no_grad():
        while True:
            raw = sys.stdin.buffer.readline(LIMIT+1)
            if not raw:
                break
            require(raw.endswith(b"\n") and len(raw)<=LIMIT,"wire frame")
            d = json.loads(raw)
            twin.header(d,a.seat,seq)
            q = unpack(d["local"],a.seat)
            z = pi([q])[0]
            adj = features(q,*d["counts"])
            if adj is not None:
                z = z+potions([SimpleNamespace(factors=adj,view=q.view)])[0].numpy()
            offer = factors(q)
            if offer is not None:
                require(adj is None,"overlapping adjustments")
                z = z+cards(*(torch.from_numpy(x) for x in offer)).numpy()
            slot = d["phase"]
            change = None
            if slot=="path":
                require(q.kind==Kind.MAP,"map phase")
                z = rerank(q,z,p["route"],3)
                change = "route"
            elif slot in twin.MENUS:
                valid = {"camp":(Kind.REST,Kind.CARD_SELECT),"shop":(Kind.SHOP,Kind.CARD_SELECT),
                         "offer":(Kind.CARD_REWARD,)}
                require(q.kind in valid[slot],"preparation phase")
                z = revise(z,prepare(q,z,slot,SCOPES["ready-both"]),prep)
                if slot=="camp" and q.kind==Kind.REST:
                    change = "rest"
            elif slot is not None:
                info = inputs(q)
                if info is not None:
                    head = heads[slot]
                    if experts:
                        ids = q.view.cats
                        head = experts.get(visible(slot,ids[ids[:,0]==FOE,3]),head)
                    z = head.scores(z,info)
            require(z.shape==(q.view.n,) and np.isfinite(z).all() and pi.calls==seq+1,"one seat forward")
            j = int(z.argmax())
            if change:
                j = pick(j,changes(q,z,change),p["coeff"][change])
            send(dict(seat=a.seat,seq=seq,index=j))
            seq += 1


def replay(a,folder,tag,packet,rows):
    from shared_duo import S,T,G,Kind,LocalState,project,np
    from seat_worker import pack,LIMIT
    from stock_actor import own
    from twin_probe import Client
    from act_controller import Phase
    from act_prep_model import room_marker
    from venue import reconcile

    home = folder/("twin-joint-"+uuid.uuid4().hex[:10])
    home.mkdir(parents=True)
    path = home/"weights.json"
    atomic(path,packet)

    @dataclass(slots=True)
    class View(LocalState):
        counts: object = None
        phase: object = None

    class Channel(Client):
        def __init__(self,i):
            self.seat,self.d,self.seq,self.bytes = i,home,0,0
            self.cmd = [sys.executable,"-B","-u",str(Path(__file__).resolve()),"worker","--seat",str(i),
                        "--parent",str(a.parent),"--packet",str(path)]
            self.hello = dict(wire=twin.WIRE,seat=i,code=tag["code"],weights=tag["weights"])
            self.latency = []

        def decide(self,q):
            start = perf_counter_ns()
            require(q.seat==self.seat,"wrong seat")
            d = dict(wire=twin.WIRE,seat=q.seat,seq=self.seq,local=pack(q),counts=q.counts,phase=q.phase)
            twin.header(d,self.seat,self.seq)
            line = json.dumps(d,separators=(",",":"),allow_nan=False).encode()+b"\n"
            require(len(line)<=LIMIT,"oversize projection")
            self.bytes += len(line)
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            ans = self.read(40)
            require(set(ans)=={"seq","seat","index"} and all(type(v) is int for v in ans.values()) and
                    ans["seq"]==self.seq and ans["seat"]==self.seat and 0<=ans["index"]<q.view.n,"invalid response")
            self.seq += 1
            self.latency.append((perf_counter_ns()-start)/1.e6)
            z = np.zeros(q.view.n,np.float32)
            z[ans["index"]] = 1.
            return z

    phase = Phase()

    class Remote:
        def perceive(self,f,*args):
            q = project(f,*args)
            counts = [len(own(f,q.seat)),int(f.table(T.SEATS)[q.seat,S.POTION_SLOTS])]
            slot = phase.read(f,q,args[-1])
            if q.kind==Kind.MAP and f.gvals[G.ACT_INDEX]==0 and not f.gvals[G.BOSSES_WON]:
                slot = "path"
            elif q.stage:
                slot = room_marker(f,q,args[-1])
            return View(**{x.name:getattr(q,x.name) for x in fields(LocalState)},counts=counts,phase=slot)

        def __call__(self,qs):
            return [channels[q.seat].decide(q) for q in qs]

        @property
        def calls(self):
            return sum(z.seq for z in channels)

        def fixed(self):
            require(all(channel.seq for channel in channels),"inactive seat")

    log = home/"game"
    log.mkdir()
    with ExitStack() as stack:
        channels = [stack.enter_context(Channel(i)) for i in range(2)]
        c.generate(log,Remote(),rows[0]["index"],[g["seed"] for g in rows],"test")
    raw = read_rows(log/"games.jsonl.gz")
    native = reconcile(log/"native/host-0.log",raw,c.MODE)
    c.verify_native(log,raw,[native])
    records = []
    for x,y in zip(raw,rows,strict=True):
        require(c.game(x,y["index"],y["seed"],"test")==y,"joint deployment disagrees")
        records.append(dict(index=y["index"],trace=y["trace"],seats=[sum(t[i] for t in x["actions"]) for i in (0,1)]))
    proof = dict(binding=tag,games=records,clients=[client.summary() for client in channels],native=[native])
    checked(proof,tag,rows)
    atomic(home/"proof.json",proof)


def verify(d,tag,rows):
    require(set(d)=={"schema","panels"} and d["schema"]=="choices-seats/1" and
            len(rows)==N and len(d["panels"])==N//BATCH,"not all teams checked")
    calls = [0,0]
    for i,t,group in blocks(tag,rows,N):
        p = checked(d["panels"][i],t,group)
        for j,v in enumerate(p["clients"]):
            calls[j] += v["calls"]
    require(sum(calls)==sum(r["steps"] for r in rows),"missing decision")
    return calls


def main(a):
    if a.action=="worker":
        return worker(a)
    tag,packet,rows,bank = binding()
    if a.action!="run":
        require(not a.until,"full twins only")
    if a.action=="verify":
        counts = verify(load(OUTPUT),tag,rows)
    else:
        parts = []
        limit = a.until or N
        if a.action=="run":
            from checks import checksum
            from shared_duo import runtime
            from stock_spec import design
            runtime()
            require(digest(design(a.parent)[0])==bank["design"]["stock_digest"],"base identity")
        for i,t,group in blocks(tag,rows,limit):
            folder = a.out/LOCAL/"seats"/f"block-{i:03}"
            if a.action=="run" and not any(folder.glob("twin-*/proof.json")):
                welcome(a.out)
                with checksum(a.native):
                    replay(a,folder,t,packet,group)
            parts.append(read_block(folder,t,group))
            print("Verified joint offline",(i+1)*BATCH,"/",N,flush=True)
        if a.action=="run":
            return
        d = dict(schema="choices-seats/1",panels=parts)
        counts = verify(d,tag,rows)
        if not OUTPUT.exists():
            atomic(OUTPUT,d)
        require(load(OUTPUT)==d,"different replay proof")
    print("PASS",N,"joint teams",counts,"decisions by seat")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("verify","export","run","worker"))
    p.add_argument("--packet",type=Path)
    p.add_argument("--seat",type=int,choices=(0,1))
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--native",type=Path)
    main(p.parse_args())
