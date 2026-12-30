"""Collect one reference and two isolated training comparisons per start.
Interventions are training-only. At evaluation the model has no training plan or seed.
"""
import uuid

import act_confirm as c
from act_base import BATCH,atomic,load,digest,agreement,require,read_rows,write_rows
from act_audit import first
from act_choice_fit import ARMS,SCOPES,TRAIN,CONTROL,pick,project,select

REST = "CHOOSE_OPTION/REST_OPTION/"
HEAL,SMITH = REST+"HEAL",REST+"SMITH"


def scope(f,q,pi):
    from shared_duo import G
    from visible import Kind
    if q.stage and int(f.gvals[G.ACT_INDEX])==0 and not f.gvals[G.BOSSES_WON]:
        if q.kind==Kind.MAP:
            return "route"
        if q.kind==Kind.REST and pi.room=="camp":
            return "rest"


def vote(q,plan):
    # The first vote can affect the other player's action order. Identify the
    # second displayed destination by its coordinates, never by a stale index.
    from visible import Verb
    row,col = map(int,plan["label"].split("/")[-1].split(","))
    v = q.view
    ids = [i for i,t in enumerate(v.cats[-v.n:,1]) if t==Verb.TRAVEL and
           (round(float(v.nums[-v.n+i,0])*16),round(float(v.nums[-v.n+i,1])*7))==(row,col)]
    require(len(ids)==1,"the training destination is no longer legal")
    return ids[0]


class Choice:
    def __init__(self,core,*,weights=None,plans=None,capture=False):
        self.core = core
        self.weights = weights or {}
        self.plans = plans
        self.capture = capture
        require(not self.weights or plans is None and not capture,"intervention during evaluation")
        self.events = []
        self.waiting = []
        self.stage = None

    @property
    def calls(self):
        return self.core.calls

    def perceive(self,f,q,bind,choices,voc):
        request = self.core.perceive(f,q,bind,choices,voc)
        self.step = int(f.step_id)
        if not self.step:
            require(not self.waiting,"training intervention was skipped")
            self.waiting = list(self.plans[len(self.events)]) if self.plans is not None else []
            self.events.append([])
        self.stage = scope(f,request,self.core)
        return request

    def __call__(self,qs):
        from act_roll import only
        from visible import Verb
        z = self.core(qs)[0]
        k,q = self.stage,qs[0]
        if k is None or not (self.capture or self.waiting or k in self.weights):
            return [z]
        old = chosen = int(z.argmax())
        opts = project(q,z,k)
        if self.waiting:
            e = self.waiting[0]
            if k!=e["scope"]:
                return [z]
            if k=="route":
                if (q.view.cats[-q.view.n+old,1]!=Verb.TRAVEL or
                    (q.seat,round(float(q.view.public[15])*10))!=(e["seat"],e["floor"])):
                    return [z]
                chosen = vote(q,e)
            else:
                if self.step!=e["step"]:
                    return [z]
                chosen = e["index"]
            if len(self.waiting)==2 or k=="rest":
                require(e["step"]==self.step and e["seat"]==q.seat and
                        (chosen,e["x"]) in opts and old!=chosen,"unmatched pre-intervention state")
            self.waiting.pop(0)
        elif k in self.weights:
            # A rest room also emits a separate PROCEED prompt. It has no
            # heal/smith comparison, just as a map may have no alternate vote.
            if not opts:
                return [z]
            chosen = pick(old,opts,self.weights[k])
        elif not self.capture or not opts:
            return [z]
        self.events[-1].append(dict(step=self.step,seat=int(q.seat),scope=k,old=old,chosen=chosen,
                                   options=[dict(index=i,x=x) for i,x in opts]))
        return [z] if chosen==old else [only(z,chosen)]

    def fixed(self):
        self.core.fixed()
        require(not self.waiting and (self.plans is None or len(self.events)==len(self.plans)),
                "unapplied training changes")


def agent(base,assets,key,root,weights,plans,train):
    from act_prep_model import Prepared
    _,route,x,policies = assets
    core = c.PathAgent(c.controller(base,policies["deck-E"]),route,3)
    pi = Prepared(core,x,c.REF if key=="deck-E" else "ready-both",root)
    if train:
        require(key in TRAIN and weights is None and (plans is None)==(key==CONTROL),"bad training arm")
        return Choice(pi,plans=plans,capture=key==CONTROL)
    require(key in ARMS and plans is None,"bad deployment")
    return Choice(pi,weights={k:weights[k] for k in ARMS[key]})


def join(r,events):
    # Semantic labels are used here only to check native actions and to construct
    # the training alternatives. The fitted models consume numerical projections.
    m = {u["step"]:u for u in r["menu"]}
    out = []
    prev = -1
    for e in events:
        step,k = e["step"],e["scope"]
        u = m[step]
        require(step>prev and k in SCOPES and u["act"]==1 and u["seat"]==e["seat"]
                and u["kind"]==("REST" if k=="rest" else "MAP") and
                u["selected"]==e["chosen"] and u["options"][e["chosen"]]==u["move"] and
                0<=e["old"]<u["n"]==len(u["options"]),"logged menu differs")
        prev = step
        legal = u["options"]
        opts = [dict(p,label=legal[p["index"]]) for p in e["options"]]
        names = [legal[e["old"]],u["move"],*[v["label"] for v in opts]]
        require((k=="route" and all(x.startswith("TRAVEL/") for x in names)) or
                (k=="rest" and set(names)=={HEAL,SMITH}),"intervention out of scope")
        out.append(dict(step=step,seat=u["seat"],scope=k,floor=u["floor"],old=legal[e["old"]],
                        chosen=u["move"],options=opts))
    return out


def trial(folder,key,ref,start,tokens,split,policy):
    from stock_cli import files
    folder.mkdir(parents=True,exist_ok=True)
    stamp = folder/f"done-{start//BATCH:03}.json"
    if not stamp.exists():
        require(policy is not None,"incomplete experiment")
        home = folder/f"batch-{start//BATCH:03}-{uuid.uuid4().hex[:10]}"
        home.mkdir()
        meta = c.generate(home,policy,start,tokens,split)
        require(len(policy.events)==len(tokens),"incomplete public menu log")
        write_rows(home/"changes.jsonl.gz",[dict(index=i,entries=e) for i,e in enumerate(policy.events,start)])
        meta.update(id=ref,key=key,offset=start,seeds=digest(list(tokens)),split=split,files=files(home))
        # Validate all game and host receipts before committing the batch.
        from venue import reconcile
        raw = read_rows(home/"games.jsonl.gz")
        scores = [c.game(r,i,s,split) for i,(s,r) in enumerate(zip(tokens,raw,strict=True),start)]
        native = reconcile(home/"native/host-0.log",raw,c.MODE)
        c.verify_native(home,raw,[native])
        require(native==c.clean(scores) and meta["calls"]==native["decisions"],"unmatched native actions")
        for r,e in zip(raw,policy.events,strict=True):
            join(r,e)
        atomic(stamp,meta)
    else:
        raw,scores,native,_ = c.block(folder,key,ref,start,tokens,split,None)
        meta = load(stamp)
        home = agreement(folder,meta)
    recorded = read_rows(home/"changes.jsonl.gz")
    require([e["index"] for e in recorded]==list(range(start,start+len(tokens))),"menu record order")
    return raw,scores,[join(r,e["entries"]) for r,e in zip(raw,recorded,strict=True)],native,meta["seconds"]


def observe_pair(r,t,scope,planned,events):
    diff = first(r,t,"route" if scope=="route" else "resources")
    require(len(planned)==len(events) and bool(diff)==bool(planned),"extra or missing intervention")
    if not planned:
        return None
    for j,(e,a) in enumerate(zip(planned,events,strict=True)):
        require((a["scope"],a["seat"],a["floor"],a["chosen"])==(scope,e["seat"],e["floor"],e["label"]),
                "did not apply the specified action")
        if j==0:
            require(diff[:2]==(e["step"],e["seat"]) and a["step"]==e["step"] and
                    e["old"]==a["old"] and any(p["label"]==e["label"] and p["x"]==e["x"] for p in a["options"]),
                    "mismatch at first intervention")
    e = planned[0]
    if scope=="route":
        coord = [int(x) for x in e["label"].split("/")[-1].split(",")]
        require(len(events)==2 and any(f["act"]==1 and f["floor"]==e["floor"]+1 and
                list(f["coord"])==coord for f in t["floors"]),"alternate path did not execute")
    return dict(step=e["step"],floor=e["floor"],seat=e["seat"],x=e["x"])


def schedule(pack,scope):
    raw,_,events,_,_ = pack
    require(all(e["old"]==e["chosen"] for row in events for e in row),"reference has interventions")
    return [select(r["index"],scope,row) for r,row in zip(raw,events,strict=True)]


def exposure(r):
    stop = next((f["step"] for f in r["fights"] if f["act"]==1 and f["room"]=="Boss"),r["steps"])
    eligible = [m for m in r["menu"] if m["act"]==1 and m["step"]<stop and m["kind"]=="REST"
                and SMITH in m["options"]]
    return [len(eligible),sum(m["move"]==SMITH for m in eligible),
            sum(m["move"]==HEAL and m["hp"]==m["after_hp"] for m in eligible)]


def check_fork(a,b,scope):
    for k in ("seed","index","initial","priority","ascension","mode","characters"):
        require(a[k]==b[k],"different reset")
    left = next((j for j,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),None)
    target = None
    if left is not None:
        m = next(m for m in a["menu"] if m["step"]==left)
        n = next(m for m in b["menu"] if m["step"]==left)
        target = {"MAP":"route","REST":"rest","SHOP":"shop","CARD_SELECT":"cards"}.get(m["kind"])
        require((target=="rest" and {m["move"],n["move"]}=={HEAL,SMITH} or scope=="resources" or
                 target=="route") and (target==scope or
                 scope=="either" and target in SCOPES or scope=="resources" and target in ("shop","cards","rest")),
                 "changed an unrelated menu")
    fork = first(a,b,"route" if target=="route" else "resources")
    return None if not fork else [fork[0],fork[1],target]
