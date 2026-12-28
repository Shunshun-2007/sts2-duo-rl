"""Immutable paired training design. No torch needed to inspect the panels."""
from common0 import *
from baseline import blocks,receipts
CFG=load(HOME0/"schedule.json")
R=CFG["replicas"]
ARMS=CFG["arms"]
N=CFG["teams"]
EP=CFG["epochs"]
GROUP=CFG["chunk"]
COUNT=N*EP
LOCK=("schedule.json","registry.py","visible.py","agent0.py","objectives.py","learner0.py",
      "pilot.py","fit0.py","qa0.py")
OUT0=EVID/"main"
PROOF=HOME0/"qa-v1"


def params(arm):
    return dict(CFG["params"],**ARMS[arm])


def combos():
    return [(arm,rep) for rep in R for arm in ARMS]


def train_range(rep,epoch):
    require(rep in R and 0<=epoch<EP,"epoch index")
    start=R.index(rep)*COUNT+N*epoch
    return range(start,start+N)


def signature(out=EVID,proof=PROOF,live=False):
    base,panels=checked(out,live)
    require(len(panels["train"])>=COUNT*len(R) and len(panels["dev"])==192 and
            len(panels["test"])==256 and EP%GROUP==0,"invalid budget")
    qa=load(proof/"summary.json")
    require(qa["config"]==CFG["params"] and qa["transfer_exact"]>=4 and qa["resume"] and
            all(qa["updated_layers"].values()) and qa["after"]["privacy"]>0 and
            max(qa["after"]["power_controls"])>0 and not max(qa["masked"]["power_controls"])
            and len(qa["gradient"])==4 and qa["actors"]["total"]>=1000000,"QA mismatch")
    return dict(base=base["interface"],design=CFG,proof=sha(proof/"summary.json"),
                locked={name:sha(HOME0/name) for name in LOCK},
                inherited={f.name:sha(f) for f in (HERE/"resources.py",p.TWO/"qa_two.py",
                            p.CREDIT/"experiment.py",p.HOME/"runner.py")})


def register0(root=OUT0,out=EVID,proof=PROOF):
    spec=signature(out,proof,True)
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"registration.json",dict(utc=now(),interface=digest(spec),identity=spec))
    print("REGISTER",digest(spec),"primary",CFG["primary"],"teams",COUNT*len(combos()),flush=True)


def verified0(root=OUT0,out=EVID,proof=PROOF,live=False):
    doc=load(root/"registration.json")
    require(doc["identity"]==signature(out,proof,live) and doc["interface"]==digest(doc["identity"]),
            "training identity mismatch")
    return doc["interface"],load(out/"panel.json")["partitions"]


def key(arm,rep):
    require(arm in ARMS and rep in R,"unknown arm")
    return f"{arm}-{rep}"


def epochs(i):
    return range(i,i+GROUP)


def groups():
    return range(0,EP,GROUP)


def old_rows(split,out=EVID):
    d=load(out/"registration.json")
    parts=load(out/"panel.json")["partitions"]
    pi=digest(d["identity"]["init"])
    return [r for name,jobs in blocks(parts[split],split) for r in receipts(
                    out/"baseline"/split/name,jobs,d["interface"],pi)]


def host_counts(folder,rows):
    data=load(folder/"counters.json")
    counts=Counter()
    require(sum(x["teams"] for x in data)==len(rows),"host team total")
    for i,q in enumerate(data):
        cases=[r for r in rows if r["worker"]==i]
        h=native(folder/f"host-{i}.log",cases)
        require(h==q and not h["caps"] and not h["aborts"],"host counters or incomplete games")
        counts.update(h)
    require(counts["decisions"]==sum(r["steps"] for r in rows),"actions missing")
    return dict(counts)


def read_chunk(folder,signature_id):
    d=load(folder/"done.json")
    require(d["interface"]==signature_id and all(sha(folder/k)==v for k,v in d["files"].items()),
            "block integrity")
    return d
