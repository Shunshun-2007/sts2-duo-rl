"""Replay published dev records or the one specified historical case with independent policy workers."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "training/sts2-duo/route"
sys.path.insert(0, str(BASE))
from campaign import digest, load, dump, normalized, sha, require, verify_ema, SCRIPT

WIRE = "local-seat-delta/1"
PARENT = "full-9101"
EXAMPLE = "within-9803"
CASE_LOCK = "16d9d4333a7063c34d30bf58cd1640649e08eae9d4fea3e73b1b05f6b5049e9a"
CASE_TRACE = "882413c08332b4cb4e10ed103bf73b1b4a5856722dfc82244d040b3e5b38bafd"
GROUP = {"team-9701":"stock", "convert-9701":"stock", "across-9801":"pick", "within-9801":"pick",
         EXAMPLE:"pick"}
ZERO = ("caps","aborts","abandoned","errors","debug","refused","order","choice_order",
        "unmapped","overflows","unknown")


def code_id(kind):
    mods = (*SCRIPT, "seat_worker.py", "twin_probe.py", "evaluate_duo.py",
            "stock_actor.py" if kind == "stock" else "pick_model.py",
            "stock_spec.py" if kind == "stock" else "pick_plan.py")
    return digest([normalized(Path(__file__)),{k:normalized(BASE/k) for k in mods}])


def scope(key):
    return "Standard A10 test case 27, historical replay" if key==EXAMPLE else "Standard A10 dev"


def published(key):
    """Only the coordinator accesses the score panel. Receipts must identify a released model."""
    kind = GROUP[key]
    split = "test" if key==EXAMPLE else "dev"
    folder = ROOT/"docs"/("results-"+kind+"-"+split)
    require(load(folder/"files.json")["evidence.json"] == sha(folder/"evidence.json"), "score file changed")
    doc = load(folder/"evidence.json")
    require(doc["split"] == split and doc["lock"]==(CASE_LOCK if key==EXAMPLE else None),
            "unrecognized published panel")
    campaign = load(ROOT/"models/a10/index.json")["identity"]
    basis = verify_ema(ROOT/"models/a10"/PARENT, PARENT, campaign)["model"]
    study = doc["identity"]
    if kind == "stock":
        from stock_spec import seeds
        from stock_bundle import verify
        design, hashes = verify()
        require(study==digest(design) and key in hashes, "wrong stock study")
        delta = load(ROOT/"models/stock"/(key+".json"))["final"]["actor"]
        model = digest(dict(parent=PARENT, study=study, model=delta["model"]))
        rows, panel = doc["scores"][key]["rows"], seeds()
    else:
        from pick_plan import partition
        final = doc["deltas"][key]
        require(final["key"] == key and final["identity"] == study, "wrong card study")
        delta = final["actor"]
        model = digest([study,key,delta])
        rows, panel = doc["scores"][key], partition()
    require(model == doc["models"][key] and doc["panel"] == panel["sha256"]
            and [r["seed"] for r in rows] == panel["partitions"][split]
            and len(rows) == (192 if key==EXAMPLE else 96), "unexpected model or seeds")
    if key == EXAMPLE:
        record = rows[27]
        require(record["seed"]=="T0WQ2N6HDQNP" and record["index"]==27 and record["trace"]==CASE_TRACE
                and record["floor"]==21 and record["steps"]==890, "historical case mismatch")
        rows = [record]
    message = dict(kind=kind, parent=basis, campaign=campaign, actor=delta)
    binding = dict(key=key, campaign=campaign, parent=basis, study=study, model=model,
                   panel=doc["panel"], weights=digest(message), code=code_id(kind))
    return binding, message, rows


def header(msg, kind, seat, seq):
    require(type(msg) is dict and set(msg)=={"wire","seat","seq","local","potions"}
            and msg["wire"]==WIRE and type(msg["seat"]) is type(msg["seq"]) is int
            and msg["seat"]==seat and msg["seq"]==seq, "stale or misrouted decision")
    extra = msg["potions"]
    if kind == "pick":
        require(extra is None, "extra observation for card policy")
    else:
        require(kind=="stock" and type(extra) is list and len(extra)==2 and
                all(type(i) is int and 0<=i<=4096 for i in extra), "invalid inventory counts")


def worker(a):
    from seat_worker import unpack, send, LIMIT, verified0
    from evaluate_duo import actor
    from shared_duo import prior, runtime, torch, np
    runtime()
    verified0(live=False)
    packet = load(a.packet)
    require(set(packet)=={"kind","parent","campaign","actor"} and packet["kind"] in ("pick","stock"),
            "unexpected actor input")
    kind, contract = packet["kind"], packet["campaign"]
    meta = verify_ema(a.parent/"train"/PARENT,PARENT,contract)
    require(meta["model"]==packet["parent"], "different parent")
    pi = actor(a.parent,PARENT,contract,prior())
    if kind == "stock":
        from stock_actor import features, decode
        net = decode(packet["actor"])
    else:
        from pick_model import factors, Delta
        net = Delta.load(packet["actor"]).requires_grad_(False)
    send(dict(wire=WIRE, seat=a.seat, weights=digest(packet), code=code_id(kind)))
    seq = 0
    with torch.no_grad():
        while True:
            line = sys.stdin.buffer.readline(LIMIT+1)
            if not line:
                break
            require(len(line)<=LIMIT and line.endswith(b"\n"), "packet bound")
            req = json.loads(line)
            header(req,kind,a.seat,seq)
            q = unpack(req["local"],a.seat)
            z = pi([q])[0]
            if kind=="stock":
                from types import SimpleNamespace
                features_now = features(q,*req["potions"])
                if features_now is not None:
                    z = z+net([SimpleNamespace(view=q.view,factors=features_now)])[0].numpy()
            else:
                info = factors(q)
                if info is not None:
                    z = z+net(*(torch.from_numpy(x) for x in info)).numpy()
            require(z.shape==(q.view.n,) and np.isfinite(z).all() and pi.calls==seq+1, "forward count")
            send(dict(seat=a.seat,seq=seq,index=int(z.argmax())))
            seq += 1


def subtotal(row):
    return [sum(pair[i] for pair in row["actions"]) for i in range(2)]


def check_proof(receipt):
    key = receipt["key"]
    binding, _, rows = published(key)
    require(receipt["binding"]==binding and receipt["schema"]==WIRE and
            receipt["scope"]==scope(key) and receipt["live"] is False and
            receipt["hosts"]==1 and receipt["checks"]==["seat","seq","extra","potions","local"],
            "wrong reference, scope or protocol")
    count = len(receipt["games"])
    require(1<=count<=len(rows) and len(receipt["clients"])==2, "case count")
    total, wins, by_seat = 0, 0, [0,0]
    for actual,ref in zip(receipt["games"],rows[:count],strict=True):
        require(all(actual[k]==ref[k] for k in ("index","priority","trace","win","floor","four","elite"))
                and actual["priority"]==actual["index"]%2 and actual["seed"]==ref["seed"], "trace mismatch")
        actions = actual["actions"]
        require(len(actions)==2 and all(len(t)==2 and all(type(i) is int and i>=0 for i in t)
                for t in actions) and actual["steps"]==sum(subtotal(actual))>0, "per-seat counts")
        if "steps" in ref:
            require(ref["steps"]==actual["steps"], "wrong steps")
        total += actual["steps"]
        wins += actual["win"]
        by_seat = [x+y for x,y in zip(by_seat,subtotal(actual),strict=True)]
    expected = dict.fromkeys(ZERO,0)
    expected.update(mode="Standard",teams=count,wins=wins,deaths=count-wins,decisions=total)
    require(receipt["native"]==[expected] and receipt["decisions"]==total, "native counters")
    for i,c in enumerate(receipt["clients"]):
        times = c["latency_ms_p50_p95_p99"]
        require(c["seat"]==i and c["calls"]==by_seat[i]>0 and c["projection_bytes"]>0
                and 0<=c["applicable"]<=by_seat[i] and len(times)==3 and times==sorted(times)
                and all(math.isfinite(t) and t>=0 for t in times), "seat totals")
    require(sum(c["applicable"] for c in receipt["clients"])>0, "no adjustment exercised")
    if count==len(rows) and GROUP[key]=="stock":
        ref = load(ROOT/"docs/results-stock-dev/evidence.json")["scores"][key]["teams"]
        require(total == ref["steps"], "different total step count")
    print("PASS",key,scope(key),count,"complete trajectories,",by_seat,"by seat,",total,"decisions.",flush=True)


def run(a):
    from dataclasses import dataclass, fields
    from time import perf_counter_ns
    from seat_worker import pack, unpack, LIMIT
    from twin_probe import Client
    from shared_duo import runtime, project, LocalState, np, S, T
    from venue import Arenas, RunJob
    from stock_scoring import verify_native
    from analyze import check
    from checks import checksum
    runtime()
    binding, packet, rows = published(a.model)
    require(1<=a.runs<=len(rows),"use --runs 1 for the single historical example")
    kind = packet["kind"]
    if kind=="stock":
        from stock_spec import design
        from stock_actor import own, features
    else:
        from pick_plan import design
        from pick_model import factors
    plan,_ = design(a.parent)
    require(digest(plan)==binding["study"], "different local build or study")
    dest = a.out/("seats-"+a.model+"-"+uuid.uuid4().hex[:10])
    dest.mkdir(parents=True)
    file = dest/"params.json"
    dump(file,packet)

    @dataclass(slots=True)
    class Input(LocalState):
        potions: object = None

    def project_seat(f,*args):
        q = project(f,*args)
        counts = None
        if kind=="stock":
            counts = [len(own(f,q.seat)),int(f.table(T.SEATS)[q.seat,S.POTION_SLOTS])]
        return Input(**{x.name:getattr(q,x.name) for x in fields(LocalState)},potions=counts)

    class Channel(Client):
        def __init__(self,seat):
            self.d,self.seat,self.seq = dest,seat,0
            self.cmd = [sys.executable,"-B","-u",str(Path(__file__).resolve()),"worker",
                        "--seat",str(seat),"--parent",str(a.parent),"--packet",str(file)]
            self.hello = dict(wire=WIRE,seat=seat,weights=binding["weights"],code=binding["code"])
            self.latency=[]
            self.bytes=self.applicable=0

        def decide(self,q):
            require(q.seat==self.seat, "seat mismatch")
            start = perf_counter_ns()
            local = pack(q)
            msg = dict(wire=WIRE,seat=self.seat,seq=self.seq,local=local,potions=q.potions)
            if not self.seq:
                for bad in (dict(msg,seat=1-q.seat),dict(msg,seq=1),dict(msg,seed=0),
                            dict(msg,potions=[0,1,2]),dict(msg,local=dict(local,seed=0))):
                    try:
                        header(bad,kind,self.seat,0)
                        unpack(bad["local"],self.seat)
                    except RuntimeError:
                        continue
                    raise RuntimeError("bad projection accepted")
            line = json.dumps(msg,allow_nan=False,separators=(",",":")).encode()+b"\n"
            require(len(line)<=LIMIT, "oversized projection")
            self.bytes += len(line)
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
            res = self.read(40)
            require(set(res)=={"seat","seq","index"} and all(type(v) is int for v in res.values())
                    and res["seq"]==self.seq and res["seat"]==self.seat and 0<=res["index"]<q.view.n,
                    "invalid response")
            self.latency.append((perf_counter_ns()-start)/1.e6)
            self.seq += 1
            used = features(q,*q.potions) if kind=="stock" else factors(q)
            self.applicable += int(used is not None)
            indicator = np.zeros(q.view.n,np.float32)
            indicator[res["index"]] = 1.
            return indicator

    split = "test" if a.model==EXAMPLE else "dev"
    jobs = [RunJob(r["seed"],r["index"],split,"greedy",0) for r in rows[:a.runs]]
    print("Offline only",dest,flush=True)
    with checksum(a.native), ExitStack() as stack:
        channels = [stack.enter_context(Channel(s)) for s in range(2)]
        with Arenas(dest/"native",1,project_seat,"Standard") as env:
            games,speed = env.collect(jobs,lambda qs:[channels[q.seat].decide(q) for q in qs])
    received = []
    verify_native(dest,[g.row for g in games],env.summaries)
    for g in games:
        r = g.row
        check(r)
        require(r["mode"]=="Standard" and r["ascension"]==10 and r["characters"]==["SILENT","SILENT"]
                and not r["retry"] and r["method"]=="greedy" and r["split"]==split and
                r["steps"]==len(r["moves"])==r["accepted"] and r["reason"] in ("WIN","DEATH"),"bad run")
        received.append(dict(index=r["index"],seed=r["seed"],priority=r["priority"],trace=r["trace"],
                             steps=r["steps"],actions=r["actions"],floor=r["highest_floor"],
                             four=int(r["fights_won"]>=4),elite=int(r["elites_won"]>=1),win=int(r["result"]=="win")))
    record = dict(schema=WIRE,key=a.model,binding=binding,scope=scope(a.model),live=False,
                  checks=["seat","seq","extra","potions","local"],games=received,hosts=1,
                  clients=[dict(**c.summary(),applicable=c.applicable) for c in channels],
                  decisions=speed["events"],native=env.summaries)
    check_proof(record)
    dump(dest/"proof.json",record)
    print("Saved",dest/"proof.json",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    worker_cli = commands.add_parser("worker",help=argparse.SUPPRESS)
    worker_cli.add_argument("--seat",type=int,choices=(0,1),required=True)
    worker_cli.add_argument("--parent",type=Path,required=True)
    worker_cli.add_argument("--packet",type=Path,required=True)
    start = commands.add_parser("run")
    start.add_argument("--model",choices=tuple(GROUP),required=True)
    start.add_argument("--runs",type=int,choices=range(1,97),default=4)
    start.add_argument("--out",type=Path,required=True)
    start.add_argument("--parent",type=Path,required=True)
    start.add_argument("--native",type=Path)
    verify = commands.add_parser("check")
    verify.add_argument("receipt",type=Path)
    a = cli.parse_args()
    if a.action=="worker":
        worker(a)
    elif a.action=="run":
        run(a)
    else:
        check_proof(load(a.receipt))
