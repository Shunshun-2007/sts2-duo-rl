"""A fixed-budget training-data ablation, separate from both first-act evaluation panels."""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from math import isfinite
import act_base as b
import act_duel as u
import act_duel_bank as d
import act_duel_eval as ev
import act_duel_protocol as p
import act_relative as rel
import act_relative_eval as second
import act_selected as chosen
from act_base import require,ROOT,TOOL,BATCH,load,digest,normalized
from act_proof import valid_hash

SUB = "practice"
REG = ROOT/"docs/evidence/acts-practice-train.json"
TEST = ROOT/"docs/evidence/acts-practice-test.json"
SEEDS = ROOT/"docs/evidence/acts-practice-seeds.json"
PUBLIC = d.PUBLIC/SUB
OUT = ROOT/"docs/results-acts-practice"
NAME = "a10-duo-lowest-training-groups-20270101-01"
N,UPDATES,TAIL = 1024,128,2
UNIFORM,HARD = "uniform","hard"
KINDS = (UNIFORM,HARD)
W,G,E,B,H = "selected","uniform","hard-elite","hard-boss","hard"
ARMS = (W,G,E,B,H)
PARTS = {G:(G,G),E:(H,G),B:(G,H),H:(H,H)}
SQUARE = ((G,E,"Elite"),(B,H,"Elite"),(G,B,"Boss"),(E,H,"Boss"))
EDGES = (*SQUARE,(W,G,None),(W,H,None),(G,H,None))
TRIALS = ((W,H,"entry"),(W,G,"entry"),(G,H,"entry"),(G,E,"survival"),(G,B,"fast"))


@lru_cache(None)
def panel():
    new = b.make_panel(NAME,1,1,N)["partitions"]["test"]
    old = load(b.p.OLD/"revisit/registration.json")["plan"]
    panels = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
        b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),b.make_panel(old["fresh"],1,old["fresh_n"],1),
        load(b.EVID/"panel.json"),b.make_panel("duo-a0-scoped-20261228-01",1,1,192),
        b.make_panel("a0-silent-duo-guard-20261228-r1",1,1,192),b.make_panel(d.c.NAME,1,1,d.c.N),
        dict(partitions=d.m.partitions()),b.make_panel(d.e.NAME,1,1,d.e.N),b.make_panel(d.f.NAME,1,1,d.f.N),d.seeds()]
    panels.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    other = (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds(),
             "000DU0LAB001","000DU0LAB002","001E11TEA100",*rel.panel())
    require(len(set(new))==len(new)==N and N%BATCH==0 and set(new).isdisjoint(other) and
            all(set(new).isdisjoint(s for v in a["partitions"].values() for s in v) for a in panels),
            "practice test overlap")
    return new


def enemy(foes):
    return "+".join(sorted(foes))


def curriculum(bank,room):
    """Group by starting species with multiplicity. Include both won and lost starts in each group."""
    all_rows = {r["index"]:r["openings"][room] for r in bank["entries"] if room in r["openings"]}
    by = defaultdict(Counter)
    for row in all_rows.values():
        by[enemy(row["foes"])][row["won"]]+=1
    order = sorted(by,key=lambda k:(Fraction(by[k][1],by[k].total()),k))
    require(len(order)>TAIL and all(by[k].total()>=100 for k in order),"training data too sparse")
    hard = {i:r for i,r in all_rows.items() if enemy(r["foes"]) in order[:TAIL]}
    require(len(hard)>=u.GROUP and set(r["won"] for r in hard.values())=={0,1},"no target outcomes")
    spec = dict(ranking=[[k,by[k][1],by[k].total()] for k in order],targets=order[:TAIL],
                uniform=digest(sorted(all_rows)),hard=digest(sorted(hard)))
    return spec,{UNIFORM:all_rows,HARD:hard}


def file(kind,room):
    require(room in d.ROOMS and kind in KINDS,"unknown practice deployment")
    return PUBLIC/(kind+"-"+room.lower()+".json")


def contract(write=False):
    base,_,(_,assets,menu,nets,models,choice,_) = chosen.freeze()
    weights,split = chosen.policy(chosen.W,models,choice)
    require(tuple(split)==("Boss",),"unexpected starting policy")
    bank = load(d.BANK)
    d.validate(bank,load(u.REG)["design"]["parent"])
    env = {k:curriculum(bank,k) for k in d.ROOMS}
    d.m.written(SEEDS,dict(name=NAME,seeds=panel()),write)
    scripts = ("act_practice","act_practice_run","act_practice_stats","act_duel_train","act_relative_model",
               "act_duel_opt","act_duel_credit","act_duel_run","act_duel_protocol","act_duel_stats",
               "act_duel_eval","act_relative_eval")
    plan = dict(schema="a10-practice/1",base=base,actors={k:u.model_id(v) for k,v in weights.items()},
                bank=bank["bank"],selection={k:v[0] for k,v in env.items()},updates=UPDATES,
                groups=u.GROUP,independent_samples=u.LANES,ppo=u.PPO,credit=u.CREDIT,scoring=list(split),
                eval=digest(panel()),names=list(ARMS),parts={k:list(v) for k,v in PARTS.items()},
                edges=[list(v) for v in EDGES],tests=[list(v) for v in TRIALS],
                files={s:normalized(TOOL/(s+".py")) for s in scripts},
                training="Equal updates from the preselected EMA. Reset Adam, critic and schedule for each room. "
                    "Only training-pool membership changes. Use all outcomes from the two lowest win-rate "
                    "enemy groups in each training room versus uniform sampling over the entire room pool. "
                    "Repeat existing training starts as needed. Compare final EMA only. No early selection.",
                evaluation="New paired natural runs. One two-sided exact McNemar Holm family of five. "
                    "Local survival and 12-round wins only on matched first starts from the two targeted "
                    "enemy groups. All deployments apply to every occurrence of the room in Act 1. "
                    "No encounter-specific switching. Exploratory follow-up after seeing the first test.")
    return ev.register(REG,plan,write),plan,assets,menu,nets,weights,bank,env


def check_training(doc,config,kind,room):
    identity,plan,*_,env = config
    pool = env[room][1][kind]
    require(set(doc)=={"identity","kind","room","blocks","final","digest"} and
            (doc["identity"],doc["kind"],doc["room"])==(identity,kind,room) and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}) and
            len(doc["blocks"])*u.BLOCK==UPDATES,"invalid practice ledger")
    start = first = plan["actors"][room]
    seen = Counter()
    for j,block in enumerate(doc["blocks"]):
        require(set(block)=={"before","after","updates","seconds","native"} and
                valid_hash(block["before"]) and valid_hash(block["after"]) and block["before"]!=block["after"]
                and (not j or doc["blocks"][j-1]["after"]==block["before"]) and len(block["updates"])==u.BLOCK
                and 0<block["seconds"]<1.e7,"broken optimizer chain")
        rows = []
        for t,step in enumerate(block["updates"],j*u.BLOCK):
            require(set(step)=={"games","ppo"},"bad update")
            counts = [0,0]
            for job,v in zip(u.schedule(room,pool,t),step["games"],strict=True):
                i,l,trace,n,prefix,a,z,won,enter,two,win,missing,turns,hp,down,escaped = v
                require(len(v)==len(u.FIELDS) and all(type(q) is int and q>=0 for q in (*v[:2],*v[3:])) and
                        (i,l)==job and valid_hash(trace) and 0<pool[i]["step"]==prefix<n and
                        a+z<=n-prefix and turns>0 and missing<=n-prefix and win<=enter<=won+escaped<=1 and
                        two<=enter and down<=1 and (not (room=="Boss" and escaped)),"bad practice outcome")
                seen[i]+=1
                rows.append(dict(steps=n,win=win))
                counts[0]+=a
                counts[1]+=z
            require(min(counts)>0,"missing decisions from a seat")
            first = u.metric(step["ppo"],t,first,sum(counts))
        require(block["native"]==d.c.clean(rows),"inconsistent native proof")
    require(len(seen)==min(len(pool),u.GROUP*UPDATES) and sum(seen.values())==UPDATES*u.GROUP*u.LANES
            and step["ppo"]["ema"]==u.model_id(doc["final"])!=start,"coverage or actor changed")
    return doc["final"]


def policies(initial,trained):
    result = {W:initial}
    for k,modes in PARTS.items():
        result[k] = {room:trained[m][room] for room,m in zip(d.ROOMS,modes,strict=True)}
    return result


def trained(config):
    docs = {k:{r:load(file(k,r)) for r in d.ROOMS} for k in KINDS}
    trained = {k:{r:check_training(docs[k][r],config,k,r) for r in d.ROOMS} for k in KINDS}
    for r in d.ROOMS:
        require(docs[HARD][r]["blocks"][0]["before"]==docs[UNIFORM][r]["blocks"][0]["before"] and
                trained[HARD][r]["model"]!=trained[UNIFORM][r]["model"],"different start or identical outcome")
    return docs,policies(config[5],trained)


def test_design(config,write=False):
    _,values = trained(config)
    actors = {k:{r:u.model_id(v) for r,v in group.items()} for k,group in values.items()}
    plan = dict(parent=config[0],actors=actors,test=digest(panel()),seed_count=N)
    return ev.register(TEST,plan,write),actors,values


def validate(doc,identity,actors):
    require(set(doc)=={"id","split","selected","groups","edges","digest"} and
            doc["split"]=="test" and doc["selected"]==actors and doc["id"]==identity and
            set(doc["groups"])==set(ARMS) and set(doc["edges"])=={x+"|"+y for x,y,_ in EDGES} and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}),"wrong practice evaluation")
    groups = {}
    for k in ARMS:
        g = doc["groups"][k]
        require(set(g)=={"rows","batches"} and len(g["rows"])==N==len(g["batches"])*BATCH,"missing panel")
        groups[k] = g["rows"]
        for i,(item,seed) in enumerate(zip(g["rows"],panel(),strict=True)):
            p.shape(item,i,seed)
        for j,(proof,time) in enumerate(g["batches"]):
            require(proof==d.c.clean([r["team"] for r in g["rows"][j*BATCH:(j+1)*BATCH]]) and
                    type(time) in (float,int) and isfinite(time) and time>0,"wrong host counters")
    for x,y,room in EDGES:
        for left,right,delta in zip(groups[x],groups[y],doc["edges"][x+"|"+y],strict=True):
            second.check_difference(left,right,delta,room)
    p.check_square([doc["edges"][a+"|"+z] for a,z,r in SQUARE])
    return groups


if __name__=="__main__":
    cli = d.parser(__doc__)
    cli.add_argument("action",choices=("register","train","verify","register-test","test","verify-test"))
    args = cli.parse_args()
    state = contract(args.action=="register")
    if args.action=="register":
        print("Registered two additional training methods",state[0])
    elif args.action=="verify":
        trained(state)
        print("PASS equal-budget practice training")
    elif args.action=="register-test":
        print("Registered fresh comparison",test_design(state,True)[0])
    elif args.action=="verify-test":
        validate(load(OUT/"test.json"),*test_design(state)[:2])
        print("PASS five deployments on",N,"independent restarts")
    else:
        import act_practice_run
        (act_practice_run.train if args.action=="train" else act_practice_run.test)(args,state)
