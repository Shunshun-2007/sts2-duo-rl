"""An independent post-hoc study of potion decisions. Do not reuse campaign test seeds."""
from campaign import (BASE,PLAN,QA_SEEDS,MODES,Path,normalized,load,dump,panel,make_panel,verify_panel,require,
                      sha,digest,p,QA,label,EVID,HERE,now,verify_ema,contract,Counter)
from functools import lru_cache

HERE_S=Path(__file__).resolve().parent
PARENT="full-9101"
RUNS=(9701,9702,9703)
ARMS_S=("team","convert")
SCRIPTS=("stock_spec.py","stock_actor.py","stock_train.py","stock_cli.py","stock_scoring.py","stock_exchange.py")
SPEC=dict(name="a10-silent-consumables-20261228-v1",ascension=10,mode="Standard",seats=PLAN["seats"],
          parent=PARENT,scheduler=PLAN["scheduler"],replicas=list(RUNS),arms=list(ARMS_S),
          epochs=16,teams=24,block=4,root=1068074,dev=96,test=192,passes=4,batch=192,
          lr=.034,clip=.20,kl=.028,entropy=.002,grad=.5,ema=.65,cap=6.,bonus=.65,
          main="Natural team wins at greedy@1. Secondary mean floor, four wins, elite, entering Act 2, "
               "successful use by the next encounter, discards outside battle and combat potion uses.",
          comparison="Team return alone vs the same return with a future own-seat conversion indicator. "
                     "Same streams and parent, equal planned main games; no retries. No promotion or selection by dev.",
          scope="Independent additional experiment. Three training streams with matched game seeds per arm. "
                "Final EMA on all streams, 96 dev seeds for first stream only; lock all before 192 test seeds. "
                "A single parent run remains a source of uncertainty. No fine tuning on reserved test scores.")
KEYS=(PARENT,)+tuple(f"{arm}-{rep}" for rep in RUNS for arm in ARMS_S)


@lru_cache(None)
def seeds():
    n=SPEC["epochs"]*SPEC["teams"]*len(RUNS)
    fresh=verify_panel(make_panel(SPEC["name"],n,SPEC["dev"],SPEC["test"]))
    z={x for ps in fresh["partitions"].values() for x in ps}
    require(len(z)==n+SPEC["dev"]+SPEC["test"] and z.isdisjoint(QA_SEEDS+tuple(map(label,QA))+("9CRED1T28A10",)),
            "QA overlap")
    old=load(p.OLD/"revisit/registration.json")["plan"]
    archived=[panel(),p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),p.erase_panel(),p.panel(),
            make_panel(old["fresh"],1,old["fresh_n"],1),load(EVID/"panel.json"),
            make_panel("duo-a0-scoped-20261228-01",1,1,192),make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    archived.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require(all(z.isdisjoint(x for ps in a["partitions"].values() for x in ps) for a in archived),
            "old seeds reused")
    return fresh


def assignments(rep,epoch):
    require(rep in RUNS and 0<=epoch<SPEC["epochs"],"training slice")
    t=SPEC["teams"]
    start=(RUNS.index(rep)*SPEC["epochs"]+epoch)*t
    return list(range(start,start+t))


def pick(split):
    require(split in ("dev","test"),"evaluation split")
    return KEYS if split=="test" else KEYS[:3]


def design(parent):
    campaign,code,build=contract()
    weight=verify_ema(parent/"train"/PARENT,PARENT,campaign)
    d=dict(schema="duo-conversion/1",spec=SPEC,campaign=campaign,parent=weight["model"],sources={
        k:normalized(HERE_S/k) for k in SCRIPTS},scoring={k:normalized(BASE/k) for k in
        ("audit_play.py","merge_duo.py","compare_scores.py")},panel=seeds()["sha256"],host=digest(build["contract"]))
    return d,build


def register(out,d):
    out.mkdir(parents=True,exist_ok=True)
    file=out/"study.json"
    if not file.exists():
        dump(file,dict(utc=now(),design=d,identity=digest(d)))
    record=load(file)
    require(record["identity"]==digest(d) and record["design"]==d,"unregistered study or different sources")
    return record["identity"]


def atomic(path,data):
    tmp=path.with_suffix(path.suffix+".writing")
    dump(tmp,data)
    tmp.replace(path)
