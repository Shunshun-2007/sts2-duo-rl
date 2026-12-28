"""Seat-local, permutation-equivariant score residual. All off-scope decisions stay at parent argmax."""
from pick_plan import STUDY, require, credit, digest, math, Counter, defaultdict
from shared_duo import (torch, nn, np, Kind, project, fingerprint, sealed, Shared, runtime, prior)
from menu import Verb, DECK
from copy import deepcopy
from torch.nn import functional as F

D = 25


def factors(q):
    v, n = q.view, q.view.n
    if not q.stage or q.kind != Kind.CARD_REWARD or n <= 1 or q.family != 1:
        return None
    tags = v.cats[-n:,1]
    take = tags == Verb.PICK_OFFER_CARD
    if not take.any() or not np.all(take | (tags == Verb.CHOOSE_OPTION)):
        return None
    # Deck rows were sorted in project_menu, which only exposes own DECK and own offers.
    deck = v.cats[1:-n]
    cids = np.where(take,v.cats[-n:,2],0).astype(np.int64)
    require((deck[:,0]==DECK).all() and (cids[take]>=2).all() and (cids<1024).all(), "unbound offer")
    x = np.zeros((n,D),np.float32)
    card = v.nums[-n:]
    x[:,0] = 1.
    x[:,1:3] = card[:,:2]
    x[:,3:11] = card[:,7:15]
    x[:,11] = np.tanh(np.sum(cids[:,None]==deck[None,:,2],axis=1)/2.)
    x[:,12] = np.tanh(len(deck)/20.)
    x[:,13:15] = v.nums[0,14:16]
    x[:,15:17] = [v.public[1]/max(.01,v.public[2]), v.public[8]/max(.01,v.public[9])]
    # Interactions with printed type, rarity, cost style and block tags in the current deck.
    if len(deck):
        x[:,17:] = x[:,3:11]*v.nums[1:-n,7:15].mean(axis=0)
    x[~take] = 0.
    require(np.isfinite(x).all(), "nonfinite local features")
    return cids,x


class Delta(nn.Module):
    def __init__(self):
        super().__init__()
        self.card = nn.Parameter(torch.zeros(1024))
        self.tags = nn.Parameter(torch.zeros(D))

    def forward(self, ids, x):
        h = self.card[ids]+(x*self.tags).sum(-1)
        return (ids>1)*STUDY["cap"]*torch.tanh(h/STUDY["cap"])

    def pack(self):
        return dict(model=fingerprint(self), card=self.card.tolist(), tags=self.tags.tolist())

    @classmethod
    def load(cls, d):
        m = cls()
        require(set(d)=={"model","card","tags"} and len(d["card"])==1024 and len(d["tags"])==D and
                d["card"][:2]==[0.,0.] and all(type(x) in (int,float) and math.isfinite(x)
                for x in d["card"]+d["tags"]), "adapter numbers")
        m.load_state_dict({k:torch.tensor(d[k],dtype=torch.float32) for k in ("card","tags")})
        require(m.pack()==d, "wrong card delta")
        return m.eval()


class Dispatch:
    def __init__(self, parent, delta, train):
        self.pi,self.net,self.sample = parent,delta,train
        self.examples = defaultdict(list)
        self.first = {}
        self.pending = {}
        self.margin = []
        self.other = 0

    @torch.no_grad()
    def __call__(self, batch):
        result = self.pi(batch)
        for i,q in enumerate(batch):
            base = result[i]
            info = factors(q)
            if info is None:
                if self.sample:
                    # Venue adds Gumbel for a sampling run. A degenerate categorical draws
                    # the parent argmax for every non-card prompt. Check the receipt below.
                    s = np.full_like(base, -1.e9, dtype=np.float32)
                    s[int(base.argmax())] = 0.
                    result[i] = s
                continue
            ids,x = info
            delta = self.net(torch.from_numpy(ids),torch.from_numpy(x)).numpy()
            z = (base+delta).astype(np.float32)
            result[i] = z/STUDY["temperature"] if self.sample else z
            require(id(q) not in self.pending and np.isfinite(result[i]).all(), "decision re-entry")
            self.pending[id(q)] = (ids,x,base.astype(np.float32,copy=True))
            order = np.sort(base)
            self.margin.append(float(order[-1]-order[-2]))
        return result

    def audit(self,t,f,g,q,bind,j,z,options,h,vocab):
        if id(q) not in self.pending:
            require(j==int(z.argmax()), "randomized off-scope action")
            self.other += 1
            return
        ids,x,base = self.pending.pop(id(q))
        k = (t.index,t.lane)
        require(all(a.startswith("PICK_OFFER_CARD/") if cid else a.startswith("CHOOSE_OPTION/CARD_REWARD_ALT/")
                    for a,cid in zip(options,ids,strict=True)), "unexpected action in card set")
        if k not in self.first:
            self.first[k] = digest([list(h.moves[:-1]),q.seat,list(options)])
        self.examples[k].append((ids,x,base,j,z.astype(np.float32)))

    def finish(self, rows):
        require(not self.pending, "missing receipt")
        batch = [self.examples[(r["index"],r["lane"])] for r in rows]
        for r, decisions in zip(rows,batch,strict=True):
            r.update(choice_count=len(decisions), taken=sum(int(c[j]>1) for c,_,_,j,_ in decisions),
                     first_menu=self.first.get((r["index"],r["lane"]),r["trace"]))
        require(sum(map(len,batch)) + self.other==sum(r["steps"] for r in rows), "untracked action")
        return batch


def tensors(by_game, rewards):
    samples = [(t,*s) for t,choices in enumerate(by_game) for s in choices]
    info = dict(eligible=len(samples),active=sum(bool(a) for a in by_game))
    if not samples:
        return None, info
    width = max(len(s[1]) for s in samples)
    n = len(samples)
    ids = np.zeros((n,width), np.int64)
    x = np.zeros((n,width,D),np.float32)
    parent = np.zeros((n,width),np.float32)
    old = np.full((n,width),-1.e9,np.float32)
    valid = np.zeros((n,width),bool)
    act = np.zeros(n,np.int64)
    a = np.zeros(n,np.float32)
    for i,(t,c,feat,b,j,s) in enumerate(samples):
        m = len(c)
        ids[i,:m],x[i,:m],parent[i,:m],old[i,:m],valid[i,:m] = c,feat,b,s,True
        act[i],a[i] = j,rewards[t]
    return tuple(map(torch.from_numpy,(ids,x,parent,old,valid,act,a))), info


class Fit:
    def __init__(self, method):
        self.method = method
        self.net = Delta()
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.opt = torch.optim.Adam([{"params":[self.net.card],"lr":STUDY["lr_key"]},
                                      {"params":[self.net.tags],"lr":STUDY["lr_features"]}])
        self.epoch = 0

    def save(self, path, identity):
        torch.save(dict(method=self.method, identity=identity, epoch=self.epoch, net=self.net.state_dict(),
                        ema=self.ema.state_dict(), optimizer=self.opt.state_dict()), path)

    def restore(self, path, identity):
        d = torch.load(path,map_location="cpu",weights_only=True)
        require(d["method"]==self.method and d["identity"]==identity,"checkpoint scope")
        self.net.load_state_dict(d["net"])
        self.ema.load_state_dict(d["ema"])
        self.opt.load_state_dict(d["optimizer"])
        self.epoch = d["epoch"]

    def learn(self, rows, batch):
        z,info = credit(rows,self.method)
        values, counts = tensors(batch,z)
        self.epoch += 1
        info.update(counts, epoch=self.epoch, updates=0, kl=0., grad=0.)
        if values is None:
            return info
        ids,x,b,old,ok,act,adv = values
        logb = F.log_softmax(old,dim=1)
        def prob():
            l = (b+self.net(ids,x))/STUDY["temperature"]
            l = F.log_softmax(l.masked_fill(~ok,-1.e9),dim=1)
            return l,(logb.exp()*(logb-l)).sum(1).mean()
        require(torch.allclose(prob()[0],logb,atol=2.e-6,rtol=1.e-6), "wrong sampling policy")
        if not adv.abs().max():
            return info
        for i in range(STUDY["passes"]):
            lp,kl = prob()
            if float(kl.detach()) >= STUDY["kl"]:
                break
            ratio = (lp-logb).gather(1,act[:,None]).flatten().exp()
            bound = STUDY["clip"]
            obj = torch.minimum(ratio*adv,ratio.clamp(1-bound,1+bound)*adv)
            # Sum the likelihood terms of both seats, then average over complete teams.
            loss = -obj.sum()/len(rows)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(self.net.parameters(), STUDY["grad"], error_if_nonfinite=True)
            self.opt.step()
            info.update(updates=i+1,grad=max(info["grad"],float(grad)))
        with torch.no_grad():
            info["kl"] = float(prob()[1])
            require(math.isfinite(info["kl"]), "nonfinite update")
            for p,q in zip(self.ema.parameters(),self.net.parameters(),strict=True):
                p.lerp_(q,1.-STUDY["ema"])
        return info
