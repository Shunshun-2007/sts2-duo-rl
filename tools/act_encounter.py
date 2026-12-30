"""Preregister and verify encounter-specific PPO and a fresh test after the menu experiment."""
import argparse
from collections import Counter
from functools import lru_cache
from math import isfinite
from pathlib import Path

import act_base as b
import act_confirm as c
import act_choice as m
from act_base import (ROOT,TOOL,BATCH,MODE,digest,load,atomic,require,normalized,now,headroom)
from act_proof import verify_delta,valid_hash
from act_scores import score,clean,aligned

# Only IDs of currently visible monster tokens, pinned to the checked game vocabulary.
CUES = {"PHROG_PARASITE":("climb",77),"PHANTASMAL_GARDENER":("climb",76),
        "KIN_PRIEST":("boss",54),"LAGAVULIN_MATRIARCH":("boss",56),"TUNNELER":("early",113)}
TIERS = ("deck-E","joint","vs-elite","vs-boss","vs-early")
SCOPES = {key:tuple(CUES)[:n] for key,n in zip(TIERS,(0,0,2,4,5),strict=True)}
PAIRS = (("deck-E","vs-early","total","enter"),("joint","vs-elite","climb","enter"),
         ("vs-elite","vs-boss","boss","enter"),("vs-boss","vs-early","early","both2"))
NAME = "a10-silent-public-encounters-20261230-01"
N,EPOCHS,BLOCK,GROUP,LANES = 1536,128,4,4,3
RNG,REP = 38094413,12501
ROOTDIR = "encounter-v1"
REG = ROOT/"docs/evidence/acts-encounter-plan.json"
PANEL = ROOT/"docs/evidence/acts-encounter-seeds.json"
TEST = ROOT/"docs/evidence/acts-encounter-test.json"
PUBLIC = ROOT/"models/acts-v2/encounters"
TARGET = ROOT/"docs/results-acts-encounter"


def visible(slot,foes):
    """The policy sees only a public phase and the model IDs of currently displayed opponents."""
    ids = set(foes)
    matches = [k for k,(phase,token) in CUES.items() if phase==slot and token in ids]
    require(len(matches)<=1,"ambiguous visible encounter")
    return matches[0] if matches else None


def exposed(r,allow):
    seen = set()
    early = 0
    for i,f in enumerate(r["fights"]):
        early += int(f["act"]==2)
        phase = (("boss" if f["room"]=="Boss" else "climb") if f["act"]==1 else
                 ("early" if f["act"]==2 and early<=2 else None))
        found = [k for k in allow if phase==CUES[k][0] and k in f["enemies"]]
        require(len(found)<=1,"multiple selected opponents")
        if found and found[0] not in seen:
            seen.add(found[0])
            yield found[0],i,f


def contrast_start(a,z,phase):
    # Before the first matching battle, observations, accepted actions and legal opening must agree.
    require(all(a[k]==z[k] for k in ("initial","index","seed","priority","ascension","mode","characters")),
            "different initial team")
    names = [k for k,v in CUES.items() if v[0]==phase]
    def anchor(r):
        for k,i,f in exposed(r,names):
            number = sum(x["act"]==2 for x in r["fights"][:i+1])
            return [k,f["step"],digest(r["starts"][i]),number],[
                int(f["status"]=="won"),sum(max(0,h) for h in f["end_hp"]),f["rounds"]]
        return None,None
    left,x = anchor(a)
    right,y = anchor(z)
    require(left==right,"different battle opening")
    opening = left+[x,y] if left else None
    change = next((i for i,(u,v) in enumerate(zip(a["moves"],z["moves"])) if u!=v),None)
    if change is None:
        require(a["moves"]==z["moves"] and a["trace"]==z["trace"] and score(a)==score(z),"changed trajectory")
        return [opening,None]
    require(opening and change>=opening[1],"change before encounter")
    # Repeated sightings of the same type can also activate the same specialist.
    def battle(r):
        for j,f in enumerate(r["fights"]):
            if f["step"]<=change<f["end"]:
                early = sum(v["act"]==2 for v in r["fights"][:j+1])
                require((phase=="climb" and f["act"]==1 and f["room"]!="Boss") or
                        (phase=="boss" and f["act"]==1 and f["room"]=="Boss") or
                        (phase=="early" and f["act"]==2 and early<=2),"different phase")
                hits = [k for k in names if k in f["enemies"]]
                require(len(hits)==1,"different opponent")
                return hits[0],digest(r["starts"][j])
        raise RuntimeError("change outside combat")
    u,v = a["moves"][change],z["moves"][change]
    match = battle(a)
    require(match==battle(z) and u[0]!=v[0] and u[1]==v[1] and u[3:]==v[3:] and u[-1]>=2 and
            3 in (u[2],v[2]),"invalid score change")
    return [opening,[change,u[1],match[0]]]


@lru_cache(None)
def fresh():
    curr = b.make_panel(NAME,1,1,N)["partitions"]
    union = {s for g in curr.values() for s in g}
    old = load(b.p.OLD/"revisit/registration.json")["plan"]
    panels = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
        b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),b.make_panel(old["fresh"],1,old["fresh_n"],1),
        load(b.EVID/"panel.json"),b.make_panel("duo-a0-scoped-20261228-01",1,1,192),
        b.make_panel("a0-silent-duo-guard-20261228-r1",1,1,192),b.make_panel(c.NAME,1,1,c.N),
        dict(partitions=m.partitions())]
    panels.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    require(len(union)==N+2 and N%BATCH==EPOCHS%BLOCK==0 and union.isdisjoint(
            (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds())) and
            all(union.isdisjoint(s for g in p["partitions"].values() for s in g) for p in panels),
            "encounter study overlap")
    return tuple(curr["test"])


def design():
    identity,assets = m.study()
    prior = load(c.TARGET/"effects.json")
    files = (Path(__file__),*(TOOL/(name+".py") for name in (
        "act_encounter_train","act_encounter_actor","act_ppo","act_proof","act_credit","act_roll","act_train")))
    d = dict(schema="public-encounter-study/1",source=identity,feedback=digest(prior),train_arm=m.CONTROL,
             training_seeds=digest(m.partitions()["train"]),namespace=NAME,batch=BATCH,n=N,seeds=digest(list(fresh())),
             stages={k:list(v) for k,v in SCOPES.items()},triggers={k:list(v) for k,v in CUES.items()},
             epochs=EPOCHS,block=BLOCK,groups=GROUP,lanes=LANES,salt=RNG,replica=REP,
             credit=dict(short=.46,fight=.21,onward=.05,leave_one_out=.28),
             seats=b.PLAN["seats"],ascension=10,mode=MODE,code={f.name:normalized(f) for f in files},
             initialization={k:verify_delta(assets[3]["deck-E"]["heads"][s]) for k,(s,_) in CUES.items()},
             endpoints=[list(t) for t in PAIRS],
             selection="After inspecting the separate 2048-seed combat replication, target its two most common "
             "pre-boss elite losses, two weakest first bosses by conditional win rate and most common early loss. "
             "No training on those trajectories. Use the joined reference in the new training split, never its test data.",
             fit="Separate shared PPO per public cue. Replay actual accepted prefix to its first eligible opening. "
             "Four starts per update and three sampled lanes per start. Only sample during this fight when the cue "
             "is visible. Keep all resets to terminal outcome. No selection of checkpoints. Use final EMA only.",
             analysis="New 1536 starts per arm. Lock joint before examining menu test outcomes. "
             "Holm across four exact two-sided McNemar tests. Positive paired effect and adjusted p below .05 "
             "required. Wilson 95% rates and 5000 paired-bootstrap marginal 95% intervals, RNG 117923. "
             "The total comparison includes preparation and combat. Stage comparisons change one deployment slice. "
             "For each added slice report its first eligible encounter and aligned battle outcomes descriptively.")
    return d,assets


def study(write=False):
    d,assets = design()
    m.written(PANEL,list(fresh()),write)
    if write and not REG.exists():
        atomic(REG,dict(design=d,identity=digest(d),utc=now()))
    reg = load(REG)
    require(reg["design"]==d and reg["identity"]==digest(d),"encounter registration drift")
    return reg,assets


@lru_cache(None)
def order(name,indices,cycle):
    return tuple(sorted(indices,key=lambda i:digest([RNG,name,cycle,i])))


def schedule(name,indices,t):
    require(name in CUES and len(indices)>=GROUP and 0<=t<EPOCHS,"too few distinct training starts")
    cycle,j = divmod(t,(len(indices)+GROUP-1)//GROUP)
    ids = order(name,tuple(sorted(indices)),cycle)
    group = sorted(ids[(j*GROUP+q)%len(ids)] for q in range(GROUP))
    require(len(set(group))==GROUP,"duplicate training group")
    return [(i,lane) for i in group for lane in range(LANES)]


def prefix_record(r,j,slot):
    f = r["fights"][j]
    start = r["starts"][j]
    require(f["step"]==start["step"] and f["step"]>0,"missing start")
    return dict(index=r["index"],step=f["step"],phase=slot,source=r["trace"],opening=digest(start),prefix=start["prefix"],
                number=sum(s["act"]==2 for s in r["fights"][:j+1]))


def check_bank(bank,group,key):
    require(len(bank)>=GROUP and [x["index"] for x in bank]==sorted({x["index"] for x in bank}),"incomplete bank")
    for e in bank:
        require(set(e)=={"index","step","phase","source","opening","prefix","number"} and
                type(e["index"]) is int and 0<=e["index"]<len(group),"wrong training index")
        r = group[e["index"]]
        require(e["source"]==r["trace"] and type(e["number"]) is int and e["phase"]==CUES[key][0] and valid_hash(e["prefix"]) and
                valid_hash(e["opening"]) and type(e["step"]) is int and 0<e["step"]<r["steps"],"unbound encounter")
        require(e["number"] in ((1,2) if e["phase"]=="early" else (0,)),"outside eligible fights")
        if e["phase"]=="boss":
            require(key in r["boss_enemy"].split("+") and e["opening"]==r["boss_prefix"],"different boss")
        elif e["phase"]=="early":
            require(r["fight2"] and (e["number"]==2 or
                    key in r["a2_enemy"].split("+") and e["opening"]==r["a2_prefix"]),"unobserved early battle")
    if CUES[key][0]=="boss":
        require(len(bank)==sum(key in r["boss_enemy"].split("+") for r in group),"missing boss starts")
    return {x["index"]:x for x in bank}


def validate_run(p,reg,group,name):
    require(set(p)=={"study","cue","bank","initial","actor","blocks","digest"} and p["study"]==reg["identity"]
            and p["cue"]==name and p["digest"]==digest({k:v for k,v in p.items() if k!="digest"}) and
            p["initial"]==reg["design"]["initialization"][name] and len(p["blocks"])==EPOCHS//BLOCK,
            "unrecognized training record")
    src = check_bank(p["bank"],group,name)
    previous = p["initial"]
    last_state = None
    seen = Counter()
    for j,part in enumerate(p["blocks"]):
        require(set(part)=={"before","after","updates","native","seconds"} and
                all(valid_hash(part[k]) for k in ("before","after")) and
                part["before"]!=part["after"] and (not j or part["before"]==last_state) and len(part["updates"])==BLOCK and
                isfinite(part["seconds"]) and part["seconds"]>0,"training block order")
        last_state = part["after"]
        slim = []
        for t,epoch in enumerate(part["updates"],j*BLOCK):
            expected = schedule(name,src,t)
            fields = {"first","last","ema","grad","kl","actions","updates","clip","epoch","max_error"}
            ppo = epoch["ppo"]
            require(set(epoch)=={"ppo","games"} and set(ppo)==fields and ppo["epoch"]==t+1 and
                    ppo["first"]==previous!=ppo["last"] and valid_hash(ppo["last"]) and valid_hash(ppo["ema"]) and
                    all(type(ppo[k]) in (int,float) and isfinite(ppo[k]) for k in fields-{"first","last","ema"}) and
                    all(type(ppo[k]) is int for k in ("epoch","actions","updates")) and
                    ppo["grad"]>0 and 0<=ppo["max_error"]<5e-5 and 0<ppo["updates"]<=5 and 0<=ppo["clip"]<=1,
                    "missing gradient or incorrect PPO state")
            previous = ppo["last"]
            n = 0
            for (idx,lane),line in zip(expected,epoch["games"],strict=True):
                i,l,trace,steps,prefix,seat0,seat1,won,entered,early,win,missing = line
                require((i,l)==(idx,lane) and valid_hash(trace) and
                        all(type(v) is int and v>=0 for v in [i,l,steps,prefix,seat0,seat1,won,entered,early,win,missing])
                        and prefix==src[i]["step"] and prefix<steps and
                        seat0+seat1<=steps-prefix and missing<=steps-prefix and
                        early<=entered<=1 and win<=entered and won<=1,"unexpected training trial")
                n += seat0+seat1
                seen[i] += 1
                slim.append(dict(win=win,steps=steps))
            require(n==ppo["actions"]>0,"missing sampled action")
        require(part["native"]==clean(slim),"different native training totals")
    require(len(seen)==min(len(src),EPOCHS*GROUP) and ppo["ema"]==verify_delta(p["actor"]) and ppo["ema"]!=p["initial"],
            "incomplete coverage or missing EMA")
    return p["actor"]


def deploy(reg,export=None):
    parent,menus = m.deploy(reg["design"]["source"])
    group = load(m.file("train"))["groups"][m.CONTROL]["rows"]
    nets,proof = {},{}
    for cue in CUES:
        name = cue+".json"
        doc = load((export if export else PUBLIC)/name)
        nets[cue] = validate_run(doc,reg,group,cue)
        if export:
            m.written(PUBLIC/name,doc,True)
        proof[cue] = doc["digest"]
    d = dict(training=reg["identity"],menu=parent,proof=proof,
             weights={k:{q:nets[q]["model"] for q in keys} for k,keys in SCOPES.items()})
    if export and not TEST.exists():
        atomic(TEST,dict(design=d,identity=digest(d),utc=now()))
    q = load(TEST)
    require(q["design"]==d and q["identity"]==digest(d),"different specialist deployment")
    return q["identity"],menus,nets



def validate(doc,identity):
    require(set(doc)=={"id","groups","matches","digest"} and doc["id"]==identity and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}) and
            set(doc["groups"])==set(TIERS) and set(doc["matches"])=={"climb","boss","early"},"wrong encounter test")
    rows = {}
    for key,d in doc["groups"].items():
        require(set(d)=={"rows","seconds","native"} and len(d["rows"])==N and
                len(d["seconds"])==len(d["native"])==N//BATCH,"wrong panel size")
        rows[key] = d["rows"]
        for i,(r,s) in enumerate(zip(rows[key],fresh(),strict=True)):
            c.shape(r,i,s)
        for j,(native,seconds) in enumerate(zip(d["native"],d["seconds"],strict=True)):
            require(native==clean(rows[key][j*BATCH:j*BATCH+BATCH]) and isfinite(seconds) and seconds>0,
                    "host disagreement")
    for x,y,stage,_ in PAIRS[1:]:
        if stage in ("early","boss"):
            aligned(rows[x],rows[y],stage)
        for a,z,(opening,change) in zip(rows[x],rows[y],doc["matches"][stage],strict=True):
            if opening:
                who,step,prefix,number,local_a,local_z = opening
                require(CUES[who][0]==stage and type(step) is int and 0<step<min(a["steps"],z["steps"]) and
                        valid_hash(prefix) and type(number) is int and
                        number in ((1,2) if stage=="early" else (0,)),"invalid registered encounter")
                for row,local in ((a,local_a),(z,local_z)):
                    won,hp,rounds = local
                    require(won in (0,1) and all(type(v) is int and v>=0 for v in local) and
                            rounds<=row["steps"],"bad local outcome")
                    if stage=="boss":
                        require((won,rounds)==(row["boss_win"],row["boss_turns"]),"boss result")
                    if stage=="early":
                        require((number==1 and won==row["first2"]) or
                                (number==2 and (won and row["first2"])==row["both2"]),"early result")
                if stage=="boss":
                    require(who in a["boss_enemy"].split("+") and prefix==a["boss_prefix"],"boss prefix")
                if stage=="early":
                    require(a["fight2"] and ((number==1)==(prefix==a["a2_prefix"])),"early battle mismatch")
            if stage=="boss":
                require(bool(opening)==any(k in a["boss_enemy"].split("+") for k,v in CUES.items()
                                           if v[0]=="boss"),"unreported boss")
            if stage=="early" and "TUNNELER" in a["a2_enemy"].split("+"):
                require(opening and opening[2]==a["a2_prefix"],"unreported first encounter")
            if change:
                t,seat,k = change
                require(opening and type(t) is int and opening[1]<=t<min(a["steps"],z["steps"]) and
                        type(seat) is int and seat in (0,1) and CUES[k][0]==stage and a["trace"]!=z["trace"],
                        "invalid first change")
            else:
                require(change is None and a==z and (not opening or local_a==local_z),"off-scope change")
    return rows


def run_test(a,reg,assets):
    from checks import checksum
    from act_merged import Fused
    from act_encounter_actor import policy
    identity,menus,nets = deploy(reg)
    root = a.out/ROOTDIR/"test"
    b.bind(a.out,assets[0])
    b.bind(root,dict(study=identity))
    n = a.until or N
    require(0<n<=N and n%BATCH==0,"whole test batches")
    enabled = not a.audit
    base = Fused(a.parent,assets[0]) if enabled else None
    doc = dict(id=identity,groups={k:dict(rows=[],seconds=[],native=[]) for k in TIERS},
               matches={s:[] for s in ("climb","boss","early")})
    with checksum(a.native):
        for offset in range(0,n,BATCH):
            pack = {}
            for k in TIERS:
                headroom(a.out)
                headroom(root)
                pi = policy(base,assets,a.out,k,menus,nets) if enabled else None
                r,v,proof,sec = c.block(root/k,k,identity,offset,fresh()[offset:offset+BATCH],"test",pi)
                pack[k] = r
                d = doc["groups"][k]
                d["rows"].extend(v)
                d["native"].append(proof)
                d["seconds"].append(sec)
            for x,y,stage,_ in PAIRS[1:]:
                doc["matches"][stage].extend(contrast_start(i,j,stage) for i,j in zip(pack[x],pack[y],strict=True))
            del pack,r
            print(now()[11:19],"matched",offset+BATCH,"/",n,"enter",
                  [sum(t["enter"] for t in k["rows"]) for k in doc["groups"].values()],flush=True)
    if base:
        from act_model import torch
        base.fixed()
        require(not torch.cuda.is_initialized(),"unexpected GPU load")
    if n==N:
        doc["digest"] = digest(doc)
        validate(doc,identity)
        m.written(root/"verified.json",doc,True)
    print("PASS natural encounter comparisons",n,"x",len(TIERS))


def main(a):
    if a.action=="qa":
        d,assets = design()
        reg = dict(identity="qa-"+digest(d),design=d)
    else:
        reg,assets = study(a.action=="register")
        print("Registered specialist plan",reg["identity"],flush=True)
    if a.action in ("register","verify"):
        return
    if a.action in ("qa","train"):
        from act_encounter_train import run
        run(a,reg,assets)
    elif a.action in ("model","export"):
        root = a.out/ROOTDIR/"learn" if a.action=="export" else None
        print("Sealed cue weights",deploy(reg,root)[0])
    elif a.action=="test":
        run_test(a,reg,assets)
    else:
        identity,_,_ = deploy(reg)
        src = TARGET/"test.json" if a.action=="check" else a.out/ROOTDIR/"test/verified.json"
        doc = load(src)
        validate(doc,identity)
        m.written(TARGET/"test.json",doc,a.action=="scores")
        print("PASS",N,"matched starts",doc["digest"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","verify","qa","train","export","model","test","scores","check"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--audit",action="store_true")
    main(p.parse_args())
