"""A10 duo, phase 1. Lock the composition and gather *training* games from real resets."""
from functools import lru_cache
from time import perf_counter, sleep
import argparse
import os
import uuid

from mode_probe import (ROOT, ROUTE, BUNDLE, verify, require, Path, load, sha, digest, normalized,
                        PARENT, PLAN, QA_SEEDS, QA, label, p, EVID, HERE, make_panel, verify_panel, panel,
                        stock_panel, atomic, now, partition, rest_seeds, seeds as transfer_seeds,
                        read_rows, write_rows, check, agreement)

NAME = "a10-duo-acts-20261229-01"
SIZES = {"train":8192, "dev":256, "test":640}
BATCH = 32
TOOL = Path(__file__).resolve().parent
REG = ROOT/"docs/evidence/acts-panel-v2.json"
STOCK = "convert-9701"
PICK = "within-9801"
CARDS = ROOT/"docs/results-pick-test/evidence.json"
STOCK_FILE = BUNDLE/(STOCK+".json")
ARMS = ("base","potion","card","merged")
MODE = "Standard"


@lru_cache(None)
def seeds():
    d = verify_panel(make_panel(NAME, **SIZES))
    union = {s for part in d["partitions"].values() for s in part}
    require(len(union)==sum(SIZES.values()) and
            union.isdisjoint((*QA_SEEDS,*map(label,QA),"9CRED1T28A10",*rest_seeds(),*transfer_seeds())),
            "duplicate or reserved game")
    prev = load(p.OLD/"revisit/registration.json")["plan"]
    panels = [partition(),panel(),stock_panel(),p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),
              p.erase_panel(),p.panel(),make_panel(prev["fresh"],1,prev["fresh_n"],1),load(EVID/"panel.json"),
              make_panel("duo-a0-scoped-20261228-01",1,1,192),make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    panels.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require(all(union.isdisjoint(s for part in v["partitions"].values() for s in part) for v in panels),
            "historical overlap")
    return d


def token(split,index):
    values = QA_SEEDS if split=="qa" else seeds()["partitions"][split]
    require(0<=index<len(values),"index out of range")
    return values[index]


def card_state():
    return load(CARDS)["deltas"][PICK]["actor"]


def design():
    d, _ = verify(check_scores=True)
    return dict(schema="acts-bank/2", namespace=NAME, sizes=SIZES, batch=BATCH, seats=PLAN["seats"],
                supersedes=load(ROOT/"docs/evidence/acts-panel.json")["identity"],
                repair="Keep all seeds and actions eligible. Recollect from RESET with instance-sensitive "
                       "power tooltips. Preserve complete raw checks, including every variable and offset.",
                ascension=10,mode=MODE,scheduler=PLAN["scheduler"],panel=seeds()["sha256"],
                models={PARENT:d["parent"],STOCK:load(STOCK_FILE)["final"]["actor"]["model"],
                        PICK:card_state()["model"]}, stock_digest=digest(d),cards=sha(CARDS),stock=sha(STOCK_FILE),
                sources={f.name:normalized(f) for f in (Path(__file__),TOOL/"act_merged.py",
                         TOOL/"act_host.py",TOOL/"act_build.ps1",
                         TOOL/"mode_probe.py",TOOL/"stock_bundle.py",ROUTE/"pick_model.py",
                         ROUTE/"pick_plan.py",ROUTE/"venue.py",ROUTE/"shared_duo.py",ROUTE.parent/"full/episode.py")},
                collection="Training indices only, in contiguous blocks from zero. Two first-index residuals, "
                           "one parent forward, greedy@1. No state edits, search, rerolls or score selection.",
                evaluation="Freeze ablation arms and test budget before opening the test panel. "
                           "Primary: Act 2 entry from a fresh Standard A10 reset. Count one team per seed. "
                           "Report boss exposure, conditional win and first two Act 2 wins separately.")


def plan(write=False):
    d = design()
    if write and not REG.exists():
        atomic(REG,dict(utc=now(),design=d,identity=digest(d)))
    r = load(REG)
    require(r["design"]==d and r["identity"]==digest(d),"changed code, panel, parent or adapter")
    return r


def bind(out,lock):
    out.mkdir(parents=True,exist_ok=True)
    f = out/"lock.json"
    if not f.exists():
        atomic(f,lock)
    require(load(f)==lock,"out belongs to a different run")


def headroom(out):
    """Cooperative pause at block boundaries. Never replace a seed to bypass a failed game."""
    for i in range(901):
        require(not (out/"STOP").exists(),"STOP requested at clean boundary")
        if os.name!="nt":
            return
        import ctypes
        buf = (ctypes.c_uint64*8)()
        buf[0] = 64
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)),"RAM check")
        if buf[2]>=768*1024**2:
            return
        if not i%20:
            print(now(),"waiting for available physical RAM",buf[2]//1024**2,"MiB",flush=True)
        sleep(3)
    raise RuntimeError("low memory, restart from committed blocks")


def validate(r,split,i):
    check(r)
    require(r["index"]==i and r["seed"]==token(split,i) and r["priority"]==i%2 and
            r["split"]==split and r["method"]=="greedy" and r["mode"]==MODE and r["ascension"]==10
            and r["characters"]==PLAN["seats"] and r["result"] in ("win","loss") and r["worker"]==0
            and not any(r[k] for k in ("retry","replica","prefix_actions","age","lane","version"))
            and r["accepted"]==r["steps"]==len(r["moves"])==len(r["latency_us"])
            and len(r["starts"])==len(r["fights"]) and
            all(s["step"]==f["step"] and len(s["prefix"])==64 for s,f in zip(r["starts"],r["fights"])),
            "invalid fresh game")
    used = r["confirmed_use"]
    require(len({j for j,w in used})==len(used) and
            all(0<=j<r["steps"] and r["moves"][j][1:3]==[w,4] for j,w in used),"bad consumption receipt")


def run_block(block,pi,indices,split):
    from stock_train import Ledger
    from venue import RunJob
    from act_host import Arenas
    from stock_cli import files
    jobs = [RunJob(token(split,j),j,split,"greedy",0) for j in indices]
    ledger = Ledger()
    before = pi.calls
    start = perf_counter()
    with Arenas(block/"native",1,pi.perceive,MODE) as env:
        games, _ = env.collect(jobs,pi,keep=False,audit=ledger)
    elapsed = perf_counter()-start
    ledger.attach(games)
    rows = [g.row for g in games]
    require([r["index"] for r in rows]==list(indices),"seed order")
    require(pi.calls-before==sum(r["steps"] for r in rows),"parent call count")
    write_rows(block/"games.jsonl.gz",rows)
    return dict(dir=block.name,calls=pi.calls-before,seconds=elapsed,files=files(block))


def read_block(folder,mark,indices,split):
    from venue import reconcile
    block = agreement(folder,mark)
    rows = read_rows(block/"games.jsonl.gz")
    for i,r in zip(indices,rows,strict=True):
        validate(r,split,i)
    native = reconcile(block/"native/host-0.log",rows,MODE)
    require(load(block/"native/counters.json")==[native] and native["decisions"]==mark["calls"]
            and mark["seconds"]>0,"bad native totals")
    return rows,native


def batch(folder,j,lock,pi=None,split="train",size=BATCH):
    path = folder/f"done-{j:03}.json"
    idx = range(j*size,(j+1)*size)
    tag = dict(identity=lock["identity"],offset=idx.start,split=split,arm="merged")
    fresh = not path.exists()
    if fresh:
        require(pi is not None,"missing training batch")
        block = folder/f"batch-{j:03}-{uuid.uuid4().hex[:10]}"
        block.mkdir(parents=True)
        mark = dict(**run_block(block,pi,idx,split),**tag)
    else:
        mark = load(path)
    require(all(mark[k]==v for k,v in tag.items()),"wrong training batch")
    rows,native = read_block(folder,mark,idx,split)
    if fresh:
        pi.fixed()
        atomic(path,mark)
    return rows,native,mark


def gather(parent,out,n,native,qa=False):
    lock = plan()
    require(0<n<=SIZES["train"] and n%BATCH==0,"whole batches only")
    bind(out,lock)
    headroom(out)
    from act_merged import Fused
    from checks import checksum
    pi = Fused(parent,lock)
    split = "qa" if qa else "train"
    folder = out/("smoke" if qa else "bank")
    reached = passed = second = count = steps = 0
    elapsed = 0.
    with checksum(native):
        for j in range(1 if qa else n//BATCH):
            headroom(out)
            rows,c,m = batch(folder,j,lock,pi,split,2 if qa else BATCH)
            count += len(rows)
            reached += sum(any(f["room"]=="Boss" and f["act"]==1 for f in r["fights"]) for r in rows)
            passed += sum(r["highest_act"]>=2 for r in rows)
            second += sum(any(f["act"]==2 for f in r["fights"]) for r in rows)
            steps += c["decisions"]
            elapsed += m["seconds"]
            print(now()[11:19],split,count,"boss",reached,"enter",passed,"fight-a2",second,
                  "steps",steps,"/s",round(steps/elapsed,1),flush=True)
    pi.fixed()


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action",choices=("reserve","verify","smoke","bank"))
    a.add_argument("--parent",type=Path)
    a.add_argument("--out",type=Path)
    a.add_argument("--native",type=Path)
    a.add_argument("--count",type=int,default=1024)
    args = a.parse_args()
    if args.action in ("reserve","verify"):
        print(plan(args.action=="reserve")["identity"])
    else:
        gather(args.parent,args.out,args.count,args.native,args.action=="smoke")
