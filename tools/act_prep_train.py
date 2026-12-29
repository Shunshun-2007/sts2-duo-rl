"""Grouped on-policy training of pre-boss decisions under a frozen combat policy."""
from collections import Counter,defaultdict
from copy import deepcopy
from time import perf_counter

from act_base import (require,token,atomic,load,digest,agreement,read_rows,write_rows,
                      headroom,check as episode_check,MODE,now,PLAN)
from act_prep_spec import (indices,REP,ROOT_RNG,N,PER,LANES,WIDTH,SCOPES,
                           initial,parent_id,check)
from act_prep_model import Update,room_marker,project,np,torch,G
from act_roll import only
from act_ppo import Adam,PARAM,F
from act_train import block_at,persist
from act_host import Arenas
from venue import RunJob,reconcile
from stock_cli import files
from tokens import FOE


def jobs(t):
    return [RunJob(token("train",i),i,"train","sample",ROOT_RNG+t,REP,k,t)
            for i in indices(t) for k in range(LANES)]


def payoff(r):
    fights = r["fights"]
    phase = next((f for f in fights if f["act"]==1 and f["room"]=="Boss"),None)
    second = sum(f["status"]=="won" and f["act"]==2 for f in fights)
    first,last = r["boss_meter"]
    progress = 0.
    if phase:
        if phase["status"]=="won":
            progress = 1.
        elif first>0 and last>=0:
            progress = min(1.,max(0.,(first-last)/first))
    return (.5*min(1.,r["highest_floor"]/16)+int(phase is not None)+.8*progress
            +2.5*(r["highest_act"]>=2)+.25*min(2,second)+(r["highest_act"]>=3)+2*(r["result"]=="win"))


def checked_rows(rows,t,qa=None):
    g = Counter(dict.fromkeys(("steps","offer","resources","seat0","seat1","control_boss","control_enter",
                              "sample_boss","sample_enter","mixed","sample","control","teams"),0))
    for r,j in zip(rows,jobs(t) if qa is None else qa,strict=True):
        episode_check(r)
        require(r["index"]==j.index and r["seed"]==j.seed and r["split"]==("train" if qa is None else "qa") and
                r["method"]=="sample" and
                r["mode"]==MODE and r["characters"]==PLAN["seats"] and r["ascension"]==10 and
                r["lane"]==j.lane and r["version"]==t and r["replica"]==REP and r["priority"]==j.index%2 and
                r["steps"]==r["accepted"]==len(r["moves"])==len(r["latency_us"]) and
                r["result"] in ("win","loss") and not r["retry"] and not r["prefix_actions"] and
                not r["worker"] and not r["age"] and len(r["boss_meter"])==2 and
                all(type(x) is int and x>=0 for x in r["boss_meter"]),"preparation job mismatch")
        label = "sample" if j.lane else "control"
        g[label] += 1
        g["teams"] += 1
        g["steps"] += r["steps"]
        boss = next((f for f in r["fights"] if f["act"]==1 and f["room"]=="Boss"),None)
        g[label+"_boss"] += int(bool(boss))
        g[label+"_enter"] += int(r["highest_act"]>=2)
        menu = {m["step"]:m for m in r["menu"]}
        require(j.lane or not r["prep"],"intervention in frozen control")
        last = -1
        for step,scope in r["prep"]:
            m = menu[step]
            kinds = ("CARD_REWARD",) if scope=="offer" else ("REST","SHOP","CARD_SELECT")
            require(last<step and (boss is None or step<boss["step"]) and m["act"]==1 and
                    m["kind"] in kinds and m["n"]>=2 and scope in SCOPES["ready-both"] and
                    not m["move"].startswith(("USE_POTION","DISCARD_POTION")),"wrong sampled menu")
            last = step
            g[scope] += 1
            g["seat"+str(m["seat"])] += 1
    for j in range(0,len(rows),LANES):
        part = rows[j:j+LANES]
        require([r["lane"] for r in part]==list(range(LANES)) and len({r["initial"] for r in part})==1,
                "unpaired resets")
        for r in part[1:]:
            stop = r["prep"][0][0] if r["prep"] else len(r["moves"])
            require(r["moves"][:stop]==part[0]["moves"][:stop] and (r["prep"] or r["trace"]==part[0]["trace"]),
                    "movement before intervention")
        g["mixed"] += int(len({r["highest_act"]>=2 for r in part})>1)
    return dict(g)


class Recorder:
    def __init__(self,core,net,queue):
        self.core,self.net = core,net
        self.queue = iter(queue)
        self.samples = defaultdict(list)
        self.meters = {}
        self.pending = None
        self.accepted = 0

    def perceive(self,f,q,b,choices,voc):
        require(self.pending is None,"pending decision")
        if f.step_id==0:
            job = next(self.queue)
            self.key = job.index,job.lane
            self.meters[self.key] = [0,0]
        if not q.stage and f.gvals[G.ACT_INDEX]==0 and f.gvals[G.ROOM_TYPE]==voc.id("enum:RoomType","Boss"):
            x = q.view.nums[q.view.cats[:,0]==FOE,8]
            if len(x) and np.all(x>=0):
                hp = int(round(float(x.sum())*60.))
                meter = self.meters[self.key]
                meter[0],meter[1] = meter[0] or hp,hp
        self.room = room_marker(f,q,voc)
        self.pending = self.core.perceive(f,q,b,choices,voc)
        return self.pending

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"request order")
        z = self.core(qs)[0]
        f = project(qs[0],z,self.room,SCOPES["ready-both"]) if self.key[1] else None
        self.f = f
        if f is None:
            return [only(z,int(z.argmax()))]
        out = np.full_like(z,-1.e9)
        out[f.indices] = self.net.scores(f)
        return [out]

    def audit(self,t,f,g,q,b,j,z,choices,h,vocab):
        require(q is self.pending and g.step_id==f.step_id+1 and self.key==(t.index,t.lane),"wrong menu receipt")
        self.pending = None
        self.accepted += 1
        if self.f is None:
            require(j==int(z.argmax()),"stochastic decision outside menu")
            return
        ix = self.f.indices
        pos = np.flatnonzero(ix==j)
        require(len(pos)==1,"action outside the modelled family")
        self.samples[self.key].append((int(f.step_id),self.f,int(pos[0]),z[ix].copy()))

    def finish(self,trials):
        require(self.pending is None and next(self.queue,None) is None,"missing games")
        rows,examples = [],[]
        for trial in trials:
            r = trial.row
            k = r["index"],r["lane"]
            samples = self.samples.pop(k,[])
            r.update(prep=[[i,f.group] for i,f,j,z in samples],boss_meter=self.meters.pop(k))
            rows.append(r)
            examples.append(samples)
        require(not self.meters and not self.samples and self.accepted==sum(r["steps"] for r in rows),"missing receipt")
        return rows,examples


def inputs(rows,samples):
    dataset = []
    for start in range(0,len(rows),LANES):
        values = [payoff(x) for x in rows[start:start+LANES]]
        for j,value in enumerate(values[1:],1):
            adv = value-(sum(values)-value)/(LANES-1)
            for step,f,i,z in samples[start+j]:
                dataset.append((f,i,z,adv))
    require(dataset,"no sampled menu")
    m,b = len(dataset),max(len(f.indices) for f,_,_,_ in dataset)
    bins = np.zeros((m,b),np.int64)
    items = np.zeros_like(bins)
    ref = np.zeros((m,b),np.float32)
    x = np.zeros((m,b,WIDTH),np.float32)
    mask = np.zeros((m,b),bool)
    old = np.full((m,b),-1.e9,np.float32)
    chosen = np.zeros((m,1),np.int64)
    adv = np.zeros(m,np.float32)
    for k,(f,j,z,advantage) in enumerate(dataset):
        n = len(f.indices)
        bins[k,:n],items[k,:n],ref[k,:n],x[k,:n] = f.bins,f.item,f.reference,f.values
        mask[k,:n],old[k,:n],chosen[k,0],adv[k] = True,z,j,advantage
    scale = float(adv.std())
    adv = np.clip((adv-adv.mean())/max(.05,scale),-3.,3.)
    return scale,tuple(torch.from_numpy(z) for z in (bins,items,x,ref,mask,old,chosen,adv))


class Learner:
    def __init__(self):
        self.net = Update().train()
        require(self.net.pack()["model"]==initial(),"nonzero preparation parameters")
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.opt = Adam(self.net)
        self.t = 0

    def pack(self):
        return dict(epoch=self.t,net=self.net.pack(),ema=self.ema.pack(),optimizer=self.opt.pack())

    def restore(self,d):
        self.t = d["epoch"]
        for k,m in (("net",self.net),("ema",self.ema)):
            m.load_state_dict(Update.unpack(d[k]).state_dict())
        self.opt.restore(d["optimizer"])
        require(self.pack()==d,"changed preparation checkpoint")

    def learn(self,rows,samples):
        start = self.net.pack()["model"]
        spread,(bins,item,x,ref,mask,old,selected,adv) = inputs(rows,samples)
        def logits():
            return self.net(bins,item,x,ref).masked_fill(~mask,-1.e9)
        prior = F.log_softmax(old,dim=1)
        chosen = prior.gather(1,selected).flatten()
        with torch.no_grad():
            error = float((logits()-old).abs().max())
            require(error<5.e-5,"prep behavior drift")
        def kl():
            with torch.no_grad():
                return float((prior.exp()*(prior-F.log_softmax(logits(),dim=1))).sum(-1).mean())
        grads = []
        for _ in range(PARAM["passes"]):
            if kl()>PARAM["kl"]:
                break
            probs = F.log_softmax(logits(),dim=1)
            ratio = (probs.gather(1,selected).flatten()-chosen).clamp(-10,10).exp()
            clipped = ratio.clamp(1.-PARAM["clip"],1.+PARAM["high"])
            loss = -torch.minimum(ratio*adv,clipped*adv).mean()
            loss += PARAM["entropy"]*(probs.exp()*probs).sum(-1).mean()
            self.net.zero_grad(set_to_none=True)
            loss.backward()
            grads.append(self.opt.step())
        with torch.no_grad():
            for new,avg in zip(self.net.parameters(),self.ema.parameters(),strict=True):
                avg.lerp_(new,1.-PARAM["ema"])
        self.t += 1
        end = self.net.pack()["model"]
        require(grads and max(grads)>0 and start!=end and not torch.cuda.is_initialized(),"no PPO update")
        return dict(before=start,after=end,ema=self.ema.pack()["model"],actions=len(adv),error=error,
                    grad=max(grads),kl=kl(),passes=len(grads),sd=spread)


def generate(folder,tag,learner,core):
    before = perf_counter()
    t = tag["epoch"]
    block = block_at(folder,t)
    queue = jobs(t)
    rec = Recorder(core,learner.net,queue)
    calls = core.calls
    with Arenas(block/"native",1,rec.perceive,MODE) as env:
        trials,stats = env.collect(queue,rec,keep=False,audit=rec.audit)
    rows,samples = rec.finish(trials)
    require(core.calls-calls==rec.accepted==stats["events"],"parent calls")
    games = checked_rows(rows,t)
    core.fixed()
    info = learner.learn(rows,samples)
    state = learner.pack()
    write_rows(block/"games.jsonl.gz",rows)
    atomic(block/"state.json",state)
    return dict(**tag,line=dict(epoch=t,games=games,ppo=info),after=digest(state),dir=block.name,
                seconds=perf_counter()-before,files=files(block))


def train(out,reg,w,core,until):
    folder = out/"ready/learn"
    folder.mkdir(parents=True,exist_ok=True)
    persist(folder/"study.json",reg)
    meter = Learner()
    curves,proof,totals,elapsed = [],[],Counter(),0.
    require(0<=until<=N,"training budget")
    for t in range(until or N):
        headroom(out)
        headroom(out/"ready")
        prev = meter.pack()
        tag = dict(study=reg["identity"],parent=parent_id(w),epoch=t,before=digest(prev))
        path = folder/f"done-{t:03}.json"
        fresh = not path.exists()
        if fresh:
            require(core is not None,"missing preparation data")
            mark = generate(folder,tag,meter,core)
        else:
            mark = load(path)
        require(all(mark[k]==v for k,v in tag.items()) and mark["seconds"]>0,"different preparation block")
        block = agreement(folder,mark)
        rows = read_rows(block/"games.jsonl.gz")
        games = checked_rows(rows,t)
        native = reconcile(block/"native/host-0.log",rows,MODE)
        state = load(block/"state.json")
        line = mark["line"]
        p = line["ppo"]
        require(line["epoch"]==t and games==line["games"] and load(block/"native/counters.json")==[native]
                and digest(state)==mark["after"] and state["epoch"]==t+1 and p["before"]==prev["net"]["model"]
                and p["after"]==state["net"]["model"] and p["ema"]==state["ema"]["model"] and
                p["actions"]==games["offer"]+games["resources"] and p["error"]<5.e-5 and p["grad"]>0,
                "invalid preparation block")
        meter.restore(state)
        if fresh:
            atomic(path,mark)
        elapsed += mark["seconds"]
        curves.append(line)
        totals.update(games)
        proof.append([digest([r["trace"] for r in rows]),native,mark["after"]])
        print(now()[11:19],"ready",t+1,"of",N,"base entry",totals["control_enter"],"/",totals["control"],
              "sampled",totals["sample_enter"],"/",totals["sample"],"actions",p["actions"],
              "sps",round(totals["steps"]/elapsed,1),flush=True)
    if len(curves)==N:
        evidence = dict(study=reg["identity"],parent=parent_id(w),curve=curves,proof=proof,
                        totals=dict(totals),seconds=elapsed,actor=meter.ema.pack())
        check(evidence,reg,w)
        persist(folder/"final.json",evidence)
        print("PASS preparation training")
