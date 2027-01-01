"""Reproduce frozen paired-test games with two seat processes. No network or online play."""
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
import act_duel_bank as bank
import act_duel_eval as study
import act_relative as rel
from act_base import (ROOT,TOOL,BATCH,PARENT,STOCK_FILE,digest,load,require,normalized,atomic,
                      card_state,read_rows,headroom)
from act_choice_fit import WIDTH,pick,project as changes
from act_seat_panel import checked,blocks,welcome,read_block
from act_cross_twin import coefficients

WIRE = "act-duel-seat/1"
PANEL = bank.SIZES["test"]
SIZES = (256,512,1024,rel.N,PANEL)


def code_id():
    return digest(dict(parent=twin.code_id(),runner=normalized(Path(__file__)),models={
        f:normalized(TOOL/f) for f in ("act_duel_model.py","act_duel.py","act_relative.py","act_relative_model.py",
                                      "act_encounter.py","act_choice_fit.py")}))


def header(message,seat,seq):
    # One new public phase label. Never transmit a raw frame, seed, prefix, future state or partner hand.
    require(type(message) is dict and message["wire"]==WIRE,"unexpected protocol")
    old = dict(message,wire=twin.WIRE)
    if old["phase"]=="elite":
        old["phase"] = "climb"
    twin.header(old,seat,seq)


def deployment(inputs,ref,formula=None):
    identity,(lock,route,prep,policies),menu,experts,models,selected = inputs
    if formula is None:
        label,values,relative = "duo",study.heads("duo",models,selected),()
    else:
        label,values,relative = formula
        require(label in rel.ARMS[1:] and rel.SPLIT[label]==tuple(relative),"different formula")
    packet = dict(campaign=load(ROOT/"models/a10/index.json")["identity"],parent=lock["design"]["models"][PARENT],
                  stock=load(STOCK_FILE)["final"]["actor"],cards=card_state(),heads=policies["deck-E"]["heads"],
                  route=route,prep=prep,coeff=coefficients(menu),experts=experts,
                  duel=values,relative=list(relative))
    tag = dict(schema=WIRE,model=label,live=False,test=identity,source=ref,
               code=code_id(),weights=digest(packet))
    return tag,packet,lock


def binding(relative=False):
    if relative:
        import act_relative_eval as second
        config = second.design("test")
        doc = load(rel.OUT/"test.json")
        label = config[5]["winner"]
        group = second.validate(doc,config[0],config[5])[label]
        formula = (label,*second.policy(label,config[4],config[5]))
        tag,packet,lock = deployment(config[:6],doc["digest"],formula)
        return tag,packet,[r["team"] for r in group],lock
    inputs = study.design("test")
    doc = load(bank.OUT/"test.json")
    group = study.p.validate(doc,inputs[0],"test",inputs[-1])["duo"]
    tag,packet,lock = deployment(inputs,doc["digest"])
    return tag,packet,[r["team"] for r in group],lock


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
    from act_duel_model import freeze,features as duel_features
    from act_encounter import visible,CUES
    from tokens import FOE
    from visible import Kind
    runtime()
    verified0(live=False)
    p = load(a.packet)
    required = {"campaign","parent","stock","cards","heads","route","prep","coeff"}
    require(set(p)==required|{"experts","duel","relative"} and set(p["duel"])=={"Elite","Boss"} and
            type(p["relative"]) is list and tuple(p["relative"]) in rel.SPLIT.values() and
            set(p["heads"])==set(twin.PHASES[1:]) and {k:len(w) for k,w in p["coeff"].items()}==WIDTH and
            all(np.isfinite(w).all() for w in p["coeff"].values()) and not any(p["coeff"]["route"]),
            "duel policy packet")
    require(verify_ema(a.parent/"train"/PARENT,PARENT,p["campaign"])["model"]==p["parent"],"parent weights")
    pi = actor(a.parent,PARENT,p["campaign"],prior())
    potions = decode(p["stock"])
    cards = Delta.load(p["cards"]).requires_grad_(False)
    prep = Update.unpack(p["prep"])
    heads = {k:CombatDelta.unpack(m) for k,m in p["heads"].items()}
    require(set(p["experts"])==set(CUES),"incomplete specialist deployment")
    experts = {k:CombatDelta.unpack(v) for k,v in p["experts"].items()}
    room_heads = {k:freeze(v) for k,v in p["duel"].items()}
    if p["relative"]:
        from act_relative_model import SplitDelta
        for k in p["relative"]:
            room_heads[k] = SplitDelta(p["duel"][k]).eval().requires_grad_(False)
    send(dict(wire=WIRE,seat=a.seat,code=code_id(),weights=digest(p)))
    seq = 0
    with torch.no_grad():
        while True:
            raw = sys.stdin.buffer.readline(LIMIT+1)
            if not raw:
                break
            require(raw.endswith(b"\n") and len(raw)<=LIMIT,"wire frame")
            d = json.loads(raw)
            header(d,a.seat,seq)
            q = unpack(d["local"],a.seat)
            z = pi([q])[0]
            adj = features(q,*d["counts"])
            if adj is not None:
                z = z+potions([SimpleNamespace(factors=adj,view=q.view)])[0].numpy()
            offer = factors(q)
            if offer is not None:
                require(adj is None,"overlapping adjustments")
                z = z+cards(*(torch.from_numpy(x) for x in offer)).numpy()
            room = {"elite":"Elite","boss":"Boss"}.get(d["phase"])
            slot = "climb" if room=="Elite" else d["phase"]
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
                    ids = q.view.cats
                    head = experts.get(visible(slot,ids[ids[:,0]==FOE,3]),heads[slot])
                    z = head.scores(z,info)
                    if room is not None:
                        z = room_heads[room].scores(z,duel_features(q))
            require(z.shape==(q.view.n,) and np.isfinite(z).all() and pi.calls==seq+1,"one seat forward")
            j = int(z.argmax())
            if change:
                j = pick(j,changes(q,z,change),p["coeff"][change])
            send(dict(seat=a.seat,seq=seq,index=j))
            seq += 1


def replay(a,folder,tag,packet,rows,reference,split="test"):
    from shared_duo import S,T,G,Kind,LocalState,project,np
    from seat_worker import pack,LIMIT
    from stock_actor import own
    from twin_probe import Client
    from act_controller import Phase
    from act_duel_model import scope
    from act_prep_model import room_marker
    from venue import reconcile

    home = folder/("twin-duel-"+uuid.uuid4().hex[:10])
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
            self.hello = dict(wire=WIRE,seat=i,code=tag["code"],weights=tag["weights"])
            self.latency = []

        def decide(self,q):
            start = perf_counter_ns()
            require(q.seat==self.seat,"wrong seat")
            d = dict(wire=WIRE,seat=q.seat,seq=self.seq,local=pack(q),counts=q.counts,phase=q.phase)
            header(d,self.seat,self.seq)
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
            if scope(f,q,args[-1])=="Elite":
                require(slot=="climb","wrong elite dispatch")
                slot = "elite"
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
        c.generate(log,Remote(),rows[0]["index"],[g["seed"] for g in rows],split)
    proof = dict(binding=tag,games=[],clients=[channel.summary() for channel in channels],native=[])
    audit(home,tag,rows,reference,split,proof,True)


def audit(home,tag,rows,reference,split,proof,new):
    from venue import reconcile
    require(digest(load(home/"weights.json"))==tag["weights"],"local seat packet mismatch")
    log = home/"game"
    raw = read_rows(log/"games.jsonl.gz")
    native = reconcile(log/"native/host-0.log",raw,c.MODE)
    c.verify_native(log,raw,[native])
    records = []
    for x,y in zip(raw,rows,strict=True):
        require(c.game(x,y["index"],y["seed"],split)==y,"isolated duo score or full action trace disagrees")
        old = reference[x["index"]]
        require(all(old[k]==x[k] for k in ("initial","moves","starts","trace","confirmed_use","fights",
                                           "downs","result","highest_floor","highest_act")),
                "full two-process action or outcome mismatch")
        records.append(dict(index=y["index"],trace=y["trace"],seats=[sum(t[i] for t in x["actions"]) for i in (0,1)]))
    if new:
        proof.update(games=records,native=[native])
    require(proof["games"]==records and proof["native"]==[native],"changed isolated-seat trace")
    checked(proof,tag,rows)
    if new:
        atomic(home/"proof.json",proof)


def verify(doc,tag,rows,size):
    require(tag["live"] is False and tag["model"] in ("duo",*rel.ARMS[1:]) and size in SIZES and
            set(doc)=={"schema","size","panels"} and doc["schema"]==WIRE and doc["size"]==size and
            len(rows)==(PANEL if tag["model"]=="duo" else rel.N) and
            len(doc["panels"])==size//BATCH,"incomplete panel")
    counts = [0,0]
    for i,t,group in blocks(tag,rows,size):
        checked(doc["panels"][i],t,group)
        for seat,client in enumerate(doc["panels"][i]["clients"]):
            counts[seat] += client["calls"]
    require(sum(counts)==sum(x["steps"] for x in rows[:size]),"missing seat decisions")
    return counts


def smoke(a):
    from act_duel_run import smoke as temporary
    from checks import checksum
    from shared_duo import runtime
    from stock_spec import design
    runtime()
    home = a.out/bank.LOCAL
    headroom(home)
    if a.relative:
        reg,assets,menu,nets,_ = rel.training(qa=True)
        identity = reg["identity"]
        inputs = (identity,assets,menu,nets,{},None)
        folders = sorted((f for f in (home/rel.SUB).glob("qa-*") if (f/"trained/done-000.json").exists() and
                          load(f/"lock.json")==dict(id=identity)),key=lambda f:f.stat().st_mtime)
        require(folders and not a.until,"run relative-qa first")
        key = "trained"
        heads = {}
        from act_base import agreement
        for room in bank.ROOMS:
            root = folders[-1]/room
            mark = load(root/"done-000.json")
            state = load(agreement(root,mark)/"state.json")
            require(digest(state)==mark["after"] and state["ema"]["model"]==mark["updates"][-1]["ppo"]["ema"],
                    "different temporary weights")
            heads[room] = state["ema"]
        formula = (rel.BOTH,heads,bank.ROOMS)
        starts = load(bank.BANK)["entries"][:BATCH]
        n = max(next(i for i,v in enumerate(starts) if room in v["openings"]) for room in bank.ROOMS)+1
    else:
        inputs = temporary(home)
        identity = inputs[0]
        folders = sorted((f for f in home.glob("eval-qa-*") if (f/"duo/done-000.json").exists() and
                          load(f/"lock.json")==dict(id=identity)),key=lambda f:f.stat().st_mtime)
        require(folders and not a.until,"run duel-eval-qa first")
        key,n,formula = "duo",12,None
    with checksum(a.native):
        folder = folders[-1]
        old,rows,_,_ = c.block(folder/key,key,identity,0,bank.tokens("train")[:n],"train",None)
        tag,packet,lock = deployment(inputs,digest(rows),formula)
        require(digest(design(a.parent)[0])==lock["design"]["stock_digest"],"different runtime")
        welcome(a.out)
        replay(a,folder/"seats",dict(tag,scored=False,indices=list(range(n))),packet,rows,
               {r["index"]:r for r in old},"train")
    print("PASS two isolated processes on",n,"unscored training seeds")


def main(a):
    if a.action=="worker":
        return worker(a)
    if a.action=="qa":
        return smoke(a)
    tag,packet,rows,lock = binding(a.relative)
    size = a.until or len(rows)
    require(size in SIZES and size<=len(rows),"report a complete contiguous replay prefix")
    home = a.out/bank.LOCAL/(rel.SUB if a.relative else "")
    public = rel.OUT if a.relative else bank.OUT
    target = public/("seats.json" if size==len(rows) else f"seats-{size}.json")
    if a.action=="verify":
        calls = verify(load(target),tag,rows,size)
    else:
        from checks import checksum
        from shared_duo import runtime
        from stock_spec import design
        runtime()
        require(digest(design(a.parent)[0])==lock["design"]["stock_digest"],"different runtime")
        parts = []
        with checksum(a.native):
            for i,t,group in blocks(tag,rows,size):
                headroom(a.out/bank.LOCAL)
                headroom(home)
                headroom(a.out)
                folder = home/"seats"/f"block-{i:03}"
                found = list(folder.glob("twin-*/proof.json"))
                old,previous,_,_ = c.block(home/"test"/tag["model"],tag["model"],tag["test"],i*BATCH,
                                          [r["seed"] for r in group],"test",None)
                require(group==previous,"local canonical games differ")
                reference = {r["index"]:r for r in old}
                if not found and a.action=="run":
                    welcome(a.out)
                    replay(a,folder,t,packet,group,reference)
                proof = read_block(folder,t,group)
                if found:
                    audit(found[0].parent,t,group,reference,"test",proof,False)
                parts.append(proof)
                if a.action=="run" or (i+1)*BATCH==size:
                    print("Verified isolated seats",(i+1)*BATCH,"/",size,flush=True)
        doc = dict(schema=WIRE,size=size,panels=parts)
        calls = verify(doc,tag,rows,size)
        if a.action=="export":
            if not target.exists():
                atomic(target,doc)
            public = load(target)
            require(calls==verify(public,tag,rows,size) and
                    all(all(a[k]==b[k] for k in ("games","native","binding"))
                        for a,b in zip(doc["panels"],public["panels"],strict=True)),"conflicting replay record")
    print("PASS",size,"offline teams",calls,"decisions by seat")


if __name__=="__main__":
    parser = bank.parser(__doc__)
    parser.add_argument("action",choices=("verify","export","run","worker","qa"))
    parser.add_argument("--packet",type=Path)
    parser.add_argument("--seat",type=int,choices=(0,1))
    parser.add_argument("--relative",action="store_true")
    main(parser.parse_args())
