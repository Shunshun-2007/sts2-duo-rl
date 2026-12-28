"""Targets, diagnostics and update algebra. Label generation uses no torch."""
from base import require,FAMILIES,K,S,ARMS,scope,digest
from stats_two import validate_row,outcome
from collections import Counter
import math


def check_row(r):
    validate_row(r)
    require(0<=r["cell"]<K,"cell out of bounds")
    targets = []
    for i,m in enumerate(r["menu"]):
        f,_ = scope(m["kind"],m["choices"])
        if f>=0:
            targets.append((i,f))
    require(targets==[(i,f) for i,f,_,_ in r["targets"]],"missing/extra target")
    for i,f,lp,base in r["targets"]:
        require(0<=base<len(r["menu"][i]["choices"]) and math.isfinite(lp) and lp<=1e-8,
                "invalid action statistics")
    require(all(0<=i<len(r["menu"]) and n>0 and n>=c>=0 for i,n,c in r["repeats"]),"history count")


def same_prefix(a,b):
    require(all(a[k]==b[k] for k in ("seed","index","priority","split","method",
                "prefix_actions","opening","first","first_hp","b1_decks")) and
            a["starts"][0]==b["starts"][0] and a["counts"][0]==b["counts"][0] and
            (a["first"] is not None or a["trace"]==b["trace"]),"prefix or combat 1 mismatch")


def first_divergence(a,b):
    """Diagnose the first departure. No late changed action is treated as an
    independent intervention when legal menus have already diverged."""
    for x,y in zip(a["menu"],b["menu"]):
        if x!=y:
            require(all(x[k]==y[k] for k in ("seat","floor","kind","choices")) and
                    x["selected"]!=y["selected"],"different state before first changed choice")
            return scope(x["kind"],x["choices"])[0]
    require(len(a["menu"])==len(b["menu"]) and a["trace"]==b["trace"] and
            a["result"]==b["result"],"different trajectory without changed menu")
    return None


def value(wins,teams):
    return (wins+S["v0"]*S["pseudo"])/(teams+S["pseudo"])


def credit(y,other,v,paired):
    alpha = S["blend"] if paired else 0.
    return (1.-alpha)*(y-v)+alpha*(y-other)


def labels(rows,wins,teams,arm):
    """All eight completions have one policy version. Mate flips only family f's
    exogenous draw stream, keeping all other streams fixed. No branch selected."""
    require(len(rows)>0 and len(rows)%K==0,"incomplete group")
    v = value(wins,teams)
    paired = ARMS[arm]["paired"]
    summary = dict(groups=len(rows)//K,mixed=0,prior=v,paired=paired,
                   edges=[0]*3,changed=[0]*3,discordant=[0]*3,
                   actions=[[0,0] for _ in FAMILIES],active=[0]*3,
                   mc_squares=[0.]*3,used_squares=[0.]*3)
    out = []
    seen = set()
    for start in range(0,len(rows),K):
        group = rows[start:start+K]
        first = group[0]
        require(first["seed"] not in seen and [r["cell"] for r in group]==list(range(K)),
                "duplicate seed or cell")
        seen.add(first["seed"])
        for r in group:
            check_row(r)
            same_prefix(first,r)
        ys = [outcome(r) for r in group]
        require(None not in ys and first["method"]=="sample" and first["split"] in ("qa","train"),
                "unresolved or evaluation label")
        summary["mixed"]+=int(min(ys)!=max(ys))
        for cell,(r,y) in enumerate(zip(group,ys)):
            a = []
            for f in range(3):
                other = cell^(1<<f)
                d = credit(y,ys[other],v,paired)
                a.append(d)
                if other>cell:
                    changed = first_divergence(r,group[other])
                    require(changed in (None,f),"wrong RNG branch")
                    summary["edges"][f]+=1
                    summary["changed"][f]+=int(changed is not None)
                    summary["discordant"][f]+=int(y!=ys[other])
            for i,f,_,_ in r["targets"]:
                summary["actions"][f][r["menu"][i]["seat"]]+=1
                summary["active"][f]+=int(y!=ys[cell^(1<<f)])
                summary["mc_squares"][f]+=(y-v)**2
                summary["used_squares"][f]+=a[f]**2
            out.append(a)
    summary["label_sha256"] = digest(out)
    return out,summary


def pack(trials,advantages):
    import torch
    import numpy as np
    from residual import INPUT
    require(len(trials)==len(advantages),"target count")
    batches = []
    for f in range(3):
        items = [(d,a[f]) for t,a in zip(trials,advantages) for d in t.steps if d.family==f]
        if not items:
            continue
        size = len(items)
        maxn = max(len(d.cache[1]) for d,_ in items)
        x = np.zeros((size,maxn,INPUT),np.float32)
        z = np.full((size,maxn),-np.inf,np.float32)
        mask = np.zeros((size,maxn),bool)
        choice = np.zeros(size,np.int64)
        adv = np.zeros(size,np.float32)
        old = np.zeros(size,np.float32)
        seat = np.zeros(size,np.int64)
        for j,(d,a) in enumerate(items):
            h,b,k = d.cache
            n = len(b)
            require(n>1 and len(k)==n and k.any() and (0<=d.pick<n),"no legal support")
            x[j,:n],z[j,:n],mask[j,:n] = h,b,k
            choice[j],adv[j],old[j],seat[j] = d.pick,a,d.logp,d.seat
        batches.append((f,*map(torch.from_numpy,(x,z,mask,choice,adv,old,seat))))
    require(sum(len(b[1]) for b in batches)==sum(len(t.row["targets"]) for t in trials),"batch size")
    return batches


def terms(net,batch):
    f,x,z,mask,pick,adv,old,_ = batch
    logp = (z+mask*net(f,x)).log_softmax(-1)
    chosen = logp.gather(1,pick[:,None]).squeeze(1)
    log_ratio = chosen-old
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1-S["clip"],1+S["clip"])
    return (-(ratio*adv).minimum(clipped*adv),
            ratio,ratio-1-log_ratio,
            (logp.exp()*logp.masked_fill(~z.isfinite(),0.)).sum(-1).neg(),chosen)


def stats(net,batches):
    import torch
    with torch.no_grad():
        loss,r,kl,entropy,_ = [torch.cat(q) for q in zip(*(terms(net,b) for b in batches))]
        require(all(x.isfinite().all().item() for x in (loss,r,kl,entropy)),"nonfinite update")
        return dict(surrogate=float(-loss.mean()),kl=float(kl.mean()),
                    max_ratio_error=float((r-1).abs().max()),entropy=float(entropy.mean()),
                    clipped=float(((r-1).abs()>S["clip"]).float().mean()))


class Learner:
    def __init__(self,arm,rep):
        import torch
        from copy import deepcopy
        from residual import Adapter
        self.arm,self.rep = arm,rep
        self.net = Adapter(rep)
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(),lr=S["lr"],foreach=False)
        self.epochs = self.teams = self.wins = self.updates = self.events = self.targets = 0

    def checkpoint(self):
        return dict(arm=self.arm,rep=self.rep,state=self.net.state_dict(),ema=self.ema.state_dict(),
                    opt=self.opt.state_dict(),counters=self.counters())

    def counters(self):
        return {k:getattr(self,k) for k in ("epochs","teams","wins","updates","events","targets")}

    def restore(self,c):
        require(c["arm"]==self.arm and c["rep"]==self.rep and
                c["counters"].keys()==self.counters().keys(),"resume identity")
        self.net.load_state_dict(c["state"])
        self.ema.load_state_dict(c["ema"])
        self.opt.load_state_dict(c["opt"])
        for k,v in c["counters"].items():
            setattr(self,k,v)

    def update(self,trials):
        import torch
        from residual import fingerprint
        rows = [t.row for t in trials]
        adv,summary = labels(rows,self.wins,self.teams,self.arm)
        batches = pack(trials,adv)
        before = fingerprint(self.net)
        measures = []
        grad = [0.,0.,0.]
        first = stats(self.net,batches) if batches else None
        require(first is None or first["max_ratio_error"]<1e-5,"wrong policy ratio")
        if batches:
            for j in range(S["ppo_epochs"]):
                self.opt.zero_grad(set_to_none=True)
                # Deliberately sum over the complete team, not the two players
                # separately or the subset of seeds that happened to disagree.
                for b in batches:
                    (terms(self.net,b)[0].sum()/len(rows)).backward()
                if j==0:
                    for i,head in enumerate(self.net.heads):
                        grad[i] = math.sqrt(sum(float((p.grad**2).sum()) for p in
                                                   head.parameters() if p.grad is not None))
                g = torch.nn.utils.clip_grad_norm_(self.net.parameters(),S["grad_norm"],
                                                   error_if_nonfinite=True)
                self.opt.step()
                self.updates+=1
                m = stats(self.net,batches)
                measures.append({**m,"gradient":float(g)})
                if m["kl"]>S["kl_stop"]:
                    break
            with torch.no_grad():
                for q,p in zip(self.ema.parameters(),self.net.parameters(),strict=True):
                    q.lerp_(p,1-S["ema"])
        self.epochs+=1
        self.teams+=len(rows)
        self.wins+=sum(outcome(r) for r in rows)
        self.events+=sum(r["accepted"] for r in rows)
        self.targets+=sum(len(r["targets"]) for r in rows)
        return dict(credit=summary,initial=first,grad=grad,steps=measures,before=before,
                    after=fingerprint(self.net),ema=fingerprint(self.ema),totals=self.counters())
