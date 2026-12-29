"""Continue the offer branch. A fixed greedy reference and three sampled trajectories per seed."""
from collections import Counter
from time import perf_counter
from act_base import (token,MODE,PLAN,agreement,check as episode,require,digest,atomic,load,
                      read_rows,write_rows,headroom,now)
from act_batch import in_queue_order
from act_train import persist,block_at
from act_host import Arenas
from act_focus import (N,REP,RNG,PER,LANES,REF,indices,parent_id,check,validate_line,unchanged)
from act_prep_model import Update,project,SCOPES,revise,np
from act_prep_train import Recorder,Learner,only
from stock_cli import files
from venue import RunJob,reconcile


def jobs(t,qa=False):
    split,ids = ("qa",[0,1]) if qa else ("train",indices(t))
    return [RunJob(token(split,i),i,split,"sample",RNG+t,REP,k,t) for i in ids for k in range(LANES)]


class DeckOnly(Recorder):
    def __init__(self,core,net,queue,frozen):
        super().__init__(core,net,queue)
        self.frozen = frozen

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"wrong seat or prompt")
        z = self.core(qs)[0]
        f = project(qs[0],z,self.room,SCOPES[REF])
        self.f = None
        if not self.key[1]:
            z = revise(z,f,self.frozen)
        if f is None or not self.key[1]:
            return [only(z,int(z.argmax()))]
        require(f.group=="offer" and len(f.indices)==len(z) and np.all(f.bins<2),"wrong focus family")
        self.f = f
        out = np.full_like(z,-1.e9)
        out[f.indices] = self.net.scores(f)
        return [out]


def warm(initial):
    learner = Learner()
    weights = Update.unpack(initial).state_dict()
    for m in (learner.net,learner.ema):
        m.load_state_dict(weights)
        require(m.pack()==initial,"different initial EMA")
    require(learner.opt.steps==0 and learner.t==0,"stale optimizer")
    return learner


def audit(rows,t,qa=False):
    c = Counter(dict.fromkeys(("steps","offer","resources","seat0","seat1","control_boss","control_enter",
                               "sample_boss","sample_enter","mixed","sample","control","teams"),0))
    for r,j in zip(rows,jobs(t,qa),strict=True):
        episode(r)
        require((r["seed"],r["index"],r["split"],r["lane"])==(j.seed,j.index,j.split,j.lane)
                and r["method"]=="sample" and r["priority"]==j.index%2 and r["replica"]==REP and r["version"]==t
                and r["characters"]==PLAN["seats"] and r["ascension"]==10 and r["mode"]==MODE
                and r["result"] in ("win","loss") and not r["retry"] and not r["age"] and r["worker"]==0
                and r["steps"]==r["accepted"]==len(r["moves"])==len(r["latency_us"]) and not r["prefix_actions"]
                and len(r["boss_meter"])==2 and all(type(x) is int and x>=0 for x in r["boss_meter"]),
                "focused trial identity")
        label = "sample" if j.lane else "control"
        c[label] += 1
        c["teams"] += 1
        c["steps"] += r["steps"]
        boss = next((f for f in r["fights"] if f["act"]==1 and f["room"]=="Boss"),None)
        c[label+"_boss"] += int(bool(boss))
        c[label+"_enter"] += int(r["highest_act"]>=2)
        menus = {m["step"]:m for m in r["menu"]}
        prev = -1
        for step,group in r["prep"]:
            m = menus[step]
            require(j.lane>0 and prev<step and group=="offer" and m["act"]==1 and m["family"]==1
                    and m["kind"]=="CARD_REWARD" and m["n"]>1 and (not boss or step<boss["step"])
                    and m["move"].startswith(("PICK_OFFER_CARD/","CHOOSE_OPTION/"))
                    and m["seat"]==r["moves"][step][1] and r["moves"][step][2] in (11,12),
                    "action outside the scoped menu")
            prev = step
            c["offer"] += 1
            c["seat"+str(m["seat"])] += 1
    for j in range(0,len(rows),LANES):
        part = rows[j:j+LANES]
        require(len({r["initial"] for r in part})==1 and [r["lane"] for r in part]==list(range(LANES)),
                "different RESET or lane")
        for r in part[1:]:
            stop = r["prep"][0][0] if r["prep"] else len(r["moves"])
            require(r["moves"][:stop]==part[0]["moves"][:stop] and
                    (r["prep"] or r["trace"]==part[0]["trace"]),"changed before the first offer")
        c["mixed"] += int(len({r["highest_act"]>=2 for r in part})>1)
    return dict(c)


def collect(block,t,core,learner,frozen,qa=False):
    queue = jobs(t,qa)
    rec = DeckOnly(core,learner.net,queue,frozen)
    before = core.calls
    with Arenas(block/"native",1,rec.perceive,MODE) as env:
        raw,stats = env.collect(queue,rec,keep=False,audit=rec.audit)
    rows,samples = rec.finish(in_queue_order(raw,queue))
    require(core.calls-before==rec.accepted==stats["events"],"missing base decisions")
    core.fixed()
    return rows,samples


def generate(folder,tag,core,learner,frozen):
    before = perf_counter()
    t = tag["epoch"]
    block = block_at(folder,t)
    rows,samples = collect(block,t,core,learner,frozen)
    games = audit(rows,t)
    info = learner.learn(rows,samples)
    state = learner.pack()
    write_rows(block/"games.jsonl.gz",rows)
    atomic(block/"state.json",state)
    line = dict(epoch=t,indices=indices(t),games=games,ppo=info)
    return dict(**tag,line=line,after=digest(state),dir=block.name,seconds=perf_counter()-before,files=files(block))


def train(out,study,w,initial,core,until):
    require(0<=until<=N,"training length")
    folder = out/"focus/learn"
    folder.mkdir(parents=True,exist_ok=True)
    persist(folder/"study.json",study)
    learner,frozen = warm(initial),Update.unpack(initial)
    curve,proof,totals,elapsed = [],[],Counter(),0.
    for t in range(until or N):
        headroom(out)
        headroom(out/"focus")
        prev = learner.pack()
        tag = dict(study=study["identity"],parent=parent_id(w),epoch=t,before=digest(prev))
        path = folder/f"done-{t:03}.json"
        fresh = not path.exists()
        if fresh:
            require(core is not None,"missing focus training block")
            mark = generate(folder,tag,core,learner,frozen)
        else:
            mark = load(path)
        require(all(mark[k]==v for k,v in tag.items()) and mark["seconds"]>0,"altered focus manifest")
        block = agreement(folder,mark)
        rows = read_rows(block/"games.jsonl.gz")
        counts = audit(rows,t)
        native = reconcile(block/"native/host-0.log",rows,MODE)
        state = load(block/"state.json")
        line = mark["line"]
        p = line["ppo"]
        validate_line(t,counts,p,prev["net"]["model"])
        require(line["epoch"]==t and line["indices"]==indices(t) and counts==line["games"]
                and load(block/"native/counters.json")==[native] and native["teams"]==PER*LANES
                and native["decisions"]==counts["steps"] and digest(state)==mark["after"]
                and state["epoch"]==t+1 and p["after"]==state["net"]["model"] and p["ema"]==state["ema"]["model"]
                and frozen.pack()==initial,"focus block disagrees with its receipts")
        for name in ("net","ema"):
            unchanged(initial,state[name])
        learner.restore(state)
        if fresh:
            atomic(path,mark)
        curve.append(line)
        proof.append([digest([r["trace"] for r in rows]),native,mark["after"]])
        totals.update(counts)
        elapsed += mark["seconds"]
        print(now()[11:19],"focus",t+1,"/",N,"frozen",totals["control_enter"],"/",totals["control"],
              "sample",totals["sample_enter"],"/",totals["sample"],"offers",totals["offer"],
              "sps",round(totals["steps"]/elapsed,1),flush=True)
    if len(curve)==N:
        data = dict(study=study["identity"],parent=parent_id(w),curve=curve,proof=proof,totals=dict(totals),
                    seconds=elapsed,actor=learner.ema.pack())
        check(data,study,w,initial)
        persist(folder/"final.json",data)
        print("PASS offer-only training")
