"""Numeric training contract and portable (no PyTorch) evidence checks for the two room heads."""
import hashlib
from functools import lru_cache
from math import isfinite,prod
import struct

import act_duel_bank as d
from act_base import TOOL,ROOT,atomic,load,digest,normalized,require,now
from act_proof import valid_hash

REG = ROOT/"docs/evidence/acts-duel-train.json"
EPOCHS,BLOCK,GROUP,LANES = 384,4,4,3
MID = EPOCHS//2
SALT,REP = 71273919,12601
PPO = dict(temperature=1.25,cap=6.,passes=5,lr=.010,card=.064,foe=.055,role=.028,
           projection=.003,readout=.011,beta1=.9,beta2=.999,eps=1.e-5,grad=.7,
           clip=.20,high=.24,entropy=.001,kl=.022,ema=.86)
CREDIT = dict(Elite=[.41,.23,.07,.29],Boss=[.45,.20,.04,.31])
# Displayed monster IDs are in [0,124) for this vocabulary. 0 denotes no enemy target.
MONSTERS,HIDDEN,WIDTH = 128,24,134
CONTEXT = ("attack","block_tag","damage","poison","weak","draw","power","attack_exposed",
           "skill_exposed","block_coverage","attack_low_hp","attack_fast")
DIMS = dict(card=[1024],foe=[MONSTERS],linear=[WIDTH],role=[MONSTERS,len(CONTEXT)],
            projection=[WIDTH,HIDDEN],readout=[HIDDEN])
KEYS = set("first last ema grad kl actions updates clip epoch max_error saturation quality sd active entropy".split())
FIELDS = "index lane trace steps prefix p0 p1 won enter two win missing turns hp down escaped".split()


def model_path(room):
    require(room in d.ROOMS,"not a duel room")
    return d.PUBLIC/(room.lower()+".json")


def same_run(a,b):
    """An independent replay has its own elapsed time. Compare everything else after validation."""
    def semantic(x):
        if "batches" in x:
            return x["bank"],x["entries"],[pair[0] for pair in x["batches"]]
        return x["identity"],x["room"],x["models"],[
            {k:v for k,v in part.items() if k!="seconds"} for part in x["blocks"]]
    require(semantic(a)==semantic(b),"different trajectories, parameters or optimizer history")


def compare_bank(a):
    from checks import checksum
    require(a.audit and not a.until,"only audit the full training bank")
    identity,assets,_,_ = d.register()
    local = a.out/d.LOCAL
    d.b.bind(a.out,assets[0])
    d.b.bind(local,dict(bank=identity))
    with checksum(a.native):
        doc = d.work(local,identity,d.SIZES["train"],None)
    d.m.written(local/"bank.json",doc,False)
    original = load(d.BANK)
    d.validate(original,identity)
    same_run(original,doc)
    print("PASS matched public bank including all trajectories, excluding elapsed seconds")


def model_id(weights):
    """Verify exact little-endian float32 values. Refuse broadcasting, NaNs and lossy JSON."""
    require(set(weights)==set(DIMS)|{"model"} and weights["card"][:2]==[0.,0.] and
            weights["foe"][0]==0. and not any(weights["role"][0]),"invalid actor fields")
    h = hashlib.sha256()
    for k,shape in sorted(DIMS.items()):
        w = weights[k]
        require(type(w) is list and len(w)==shape[0],"bad parameter size")
        if len(shape)==2:
            require(all(type(r) is list and len(r)==shape[1] for r in w),"bad matrix")
            w = [v for row in w for v in row]
        require(all(type(v) in (int,float) and isfinite(v) and abs(v)<100 for v in w),"bad weights")
        raw = struct.pack(f"<{prod(shape)}f",*w)
        require(list(struct.unpack(f"<{prod(shape)}f",raw))==w,"lossy weights")
        h.update(k.encode())
        h.update(raw)
    value = h.hexdigest()
    require(value==weights["model"],"model checksum")
    return value


def initial():
    # Exactly representable deterministic signs. All output paths, including readout, start at zero.
    def row(k,i,n):
        if k=="projection":
            signs = hashlib.sha256(f"duel-v1/{i}".encode()).digest()
            return [1./16 if x&1 else -1./16 for x in signs[:n]]
        return [0.]*n
    actor = {}
    h = hashlib.sha256()
    for k,shape in sorted(DIMS.items()):
        actor[k] = [row(k,i,shape[1]) for i in range(shape[0])] if len(shape)>1 else row(k,0,shape[0])
        vv = [x for r in actor[k] for x in r] if len(shape)>1 else actor[k]
        h.update(k.encode())
        h.update(struct.pack(f"<{prod(shape)}f",*vv))
    actor["model"] = h.hexdigest()
    model_id(actor)
    return actor


@lru_cache(16)
def permutation(room,indices,cycle):
    return tuple(sorted(indices,key=lambda i:digest([SALT,room,cycle,i])))


def schedule(room,indices,t):
    keys = tuple(sorted(indices))
    require(room in d.ROOMS and len(keys)==len(set(keys))>=GROUP and 0<=t<EPOCHS,"bad schedule")
    cycle,offset = divmod(GROUP*t,len(keys))
    batch = list(permutation(room,keys,cycle)[offset:offset+GROUP])
    if len(batch)<GROUP:
        for i in permutation(room,keys,cycle+1):
            if i not in batch:
                batch.append(i)
                if len(batch)==GROUP:
                    break
    require(len(set(batch))==GROUP,"intra-batch duplicate opening")
    return [(i,l) for i in sorted(batch) for l in range(LANES)]


def sources():
    files = ("act_duel","act_duel_model","act_duel_train","act_duel_credit","act_duel_opt",
             "act_model","act_roll","act_credit","act_ppo","act_controller","act_train","act_duel_bank")
    return {k:normalized(TOOL/(k+".py")) for k in files}


def study(write=False,qa=False):
    identity,assets,menu,nets = d.register()
    bank = load(d.BANK) if not qa else None
    if bank:
        d.validate(bank,identity)
    plan = dict(schema="duo-a10-elite-boss-ppo/1",parent=identity,
        bank=bank["digest"] if bank else "QA",heads=list(d.ROOMS),
        block=BLOCK,epochs=EPOCHS,checkpoints=[MID,EPOCHS],groups=GROUP,lanes=LANES,replica=REP,salt=SALT,
        initial=model_id(initial()),ppo=PPO,dims=DIMS,context=list(CONTEXT),credit=CREDIT,files=sources(),
        fit="Train one actor shared by both seats per room on first natural train encounters. Replay identical "
            "prefix to each target, sample only at eligible prompts in it, greedy parent everywhere else. "
            "Three full natural outcomes per start. Public ridge critic, paired leave-one-out credit. "
            "No initialization from an evaluation panel. Deploy at all Act 1 occurrences of the named room.",
        select="On dev compare the parent to each isolated head at 192 and 384 updates. Elite rank score is "
            "4*first wins + 1*no down victories + sum of retained HP fractions on victories + entries. "
            "Boss score is 4*wins + wins within 12 rounds + sum of (16-min(turns,16))/8 on victories. "
            "Tie goes to the later EMA. Evaluate both selected snapshots together once more on dev. "
            "No development data enter the gradient. Publish exactly one pre-test pair, even for null results.")
    doc = dict(design=plan,identity=digest(plan))
    if not qa:
        if write and not REG.exists():
            atomic(REG,dict(**doc,utc=now()))
        actual = load(REG)
        require(all(actual[k]==v for k,v in doc.items()),"training inputs or code changed")
    return doc,assets,menu,nets,bank


def metric(p,t,first,count):
    require(set(p)==KEYS and all(valid_hash(p[k]) for k in ("first","last","ema")) and
            p["first"]==first!=p["last"] and p["epoch"]==t+1 and type(p["updates"]) is int and
            1<=p["updates"]<=PPO["passes"] and p["actions"]==count>0 and
            all(type(p[k]) in (int,float) and isfinite(p[k]) for k in KEYS-{"first","last","ema"}) and
            0<p["grad"] and 0<=p["max_error"]<5.e-5 and -.00001<=p["kl"] and
            0<=p["clip"]<=1 and 0<=p["saturation"]<=1 and 0<=p["active"]<=GROUP*LANES and
            p["sd"]>=0 and p["entropy"]>=0,"invalid PPO update")
    return p["last"]


def validate(report,study,bank,room):
    require(set(report)=={"identity","room","models","blocks","digest"} and
            report["identity"]==study["identity"] and report["room"]==room and
            report["digest"]==digest({k:v for k,v in report.items() if k!="digest"}) and
            len(report["blocks"])==EPOCHS//BLOCK and set(report["models"])=={str(MID),str(EPOCHS)},
            "invalid training evidence")
    source = {r["index"]:r["openings"][room] for r in bank["entries"] if room in r["openings"]}
    seen = set()
    first = study["design"]["initial"]
    last = None
    for b,block in enumerate(report["blocks"]):
        require(set(block)=={"before","after","updates","seconds","native"} and
                valid_hash(block["before"]) and valid_hash(block["after"]) and block["before"]!=block["after"]
                and (not b or last==block["before"]) and len(block["updates"])==BLOCK and
                0<block["seconds"]<1.e7,"bad optimizer chain")
        last = block["after"]
        rows = []
        for t,update in enumerate(block["updates"],b*BLOCK):
            queue = schedule(room,source,t)
            require(set(update)=={"games","ppo"} and len(update["games"])==len(queue),"missing samples")
            seats = [0,0]
            for (index,lane),v in zip(queue,update["games"],strict=True):
                i,l,trace,n,prefix,a,z,won,enter,two,win,missing,turns,hp,down,escaped = v
                require(len(v)==len(FIELDS) and all(type(q) is int and q>=0 for q in (*v[:2],*v[3:])) and
                        (index,lane)==(i,l) and valid_hash(trace) and 0<source[i]["step"]==prefix<n
                        and a+z<=n-prefix and turns>0 and missing<=n-prefix and
                        win<=enter<=won+escaped<=1 and two<=enter and down<=1 and
                        (not (room=="Boss" and escaped)),"invalid sampled trajectory")
                seen.add(i)
                rows.append(dict(steps=n,win=win))
                seats[0]+=a
                seats[1]+=z
            require(min(seats)>0,"missing seat")
            first = metric(update["ppo"],t,first,sum(seats))
            if t+1 in (MID,EPOCHS):
                require(update["ppo"]["ema"]==model_id(report["models"][str(t+1)])!=study["design"]["initial"],
                        "wrong EMA checkpoint")
        require(d.c.clean(rows)==block["native"],"host totals disagree")
    require(len(seen)==min(EPOCHS*GROUP,len(source)),"incomplete sampling coverage")
    return report["models"]


def trained():
    reg,assets,menu,nets,bank = study()
    pair = {}
    for room in d.ROOMS:
        pair[room] = validate(load(model_path(room)),reg,bank,room)
    return reg,assets,menu,nets,pair


if __name__=="__main__":
    parser = d.parser(__doc__)
    parser.add_argument("action",choices=("register","qa","train","verify","compare-bank"))
    a = parser.parse_args()
    if a.action=="compare-bank":
        compare_bank(a)
    elif a.action=="verify":
        reg,_,_,_,pair = trained()
        print("PASS training",reg["identity"],{k:{t:w["model"] for t,w in v.items()} for k,v in pair.items()})
    else:
        args = study(a.action=="register",a.action=="qa")
        if a.action=="register":
            print("Registered",args[0]["identity"])
        else:
            from act_duel_train import run
            run(a,*args)
