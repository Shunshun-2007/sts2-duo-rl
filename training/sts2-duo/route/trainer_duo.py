"""Clocked two-seat PPO. At most one policy version of lag; no concurrent in-place updates."""
from platform_duo import require,Path,sha
from shared_duo import (torch,nn,F,np,f32,copy,Network,Shared,inputs,sealed,fingerprint,tensor_count)
from signal_duo import TeamValue,advantages,labels,ratio_terms
from learner0 import chunks
from time import perf_counter
import math


def scores(net,events,idx,battle):
    seq=[events[int(i)] for i in idx]
    batch=inputs([s.local for s in seq],battle)
    logits=(net.combat if battle else net.econ)(*batch)
    actions=torch.tensor([s.index for s in seq],dtype=torch.long)[:,None]
    require(bool(batch[-1].gather(1,actions).all()),"masked choice in buffer")
    z=F.log_softmax(logits,-1)
    return z.gather(1,actions).flatten(),-(z.exp()*z).sum(-1)


def load_actor(file,identity,old,expected=None):
    raw=torch.load(file,map_location="cpu",weights_only=True)
    require(raw["schema"]=="silent-duo-actor/2" and raw["contract"]==identity and
            raw["prior"]==fingerprint(old.prior.net) and raw["head"]==fingerprint(old.head),
            "incorrect actor dependencies")
    net=Network(old,raw["rep"])
    if raw["cfg"]["gate"]:
        net.gates()
    net.load_state_dict(raw.pop("state"))
    require(fingerprint(net)==raw["model"] and (not expected or raw["model"]==expected),"actor integrity")
    return net.eval().requires_grad_(False),raw


def save(data,file):
    temp=file.with_suffix(".partial")
    torch.save(data,temp)
    temp.replace(file)


class Trainer:
    def __init__(self,old,cfg,rep,contract,source=None):
        self.old,self.rep,self.cfg,self.contract=old,rep,cfg,contract
        self.parent=None
        self.net=Network(old,rep)
        if source:
            parent,doc=load_actor(source,contract,old)
            require(doc["rep"]==rep and doc["cfg"]["name"]==cfg["parent"]
                    and doc["epoch"]==doc["cfg"]["epochs"] and not doc["cfg"]["gate"],"wrong parent stage")
            self.net.load_state_dict(parent.state_dict())
            self.parent=doc["model"]
        else:
            require(not cfg["parent"],"missing parent")
        if cfg["gate"]:
            self.net.gates()
        self.ema=copy.deepcopy(self.net).eval().requires_grad_(False)
        self.lag=copy.deepcopy(self.ema)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(rep+300)
            self.critic=TeamValue(cfg["hl"])
        m=self.net.combat
        groups=[dict(params=m.encoder.parameters(),lr=cfg["lr_encoder"]),
                dict(params=m.extra.parameters(),lr=cfg["lr_state"]),
                dict(params=m.context.parameters(),lr=cfg["lr_state"]),
                dict(params=m.readout.parameters(),lr=cfg["lr_readout"])]
        self.copt=torch.optim.AdamW(groups,weight_decay=0.,eps=1.e-5,foreach=False)
        self.mopt=torch.optim.AdamW(self.net.econ.parameters(),lr=cfg["lr_menu"],weight_decay=0.,
                                    eps=1.e-5,foreach=False)
        self.vopt=torch.optim.Adam(self.critic.parameters(),lr=.002,eps=1.e-5,foreach=False)
        self.epoch=self.steps=self.updates=self.teams=self.retry_steps=self.active_steps=0
        self.rng=np.random.default_rng(rep+577)
        require(not ({id(x) for x in self.net.parameters()} & {id(x) for x in self.critic.parameters()}),
                "critic shares actor parameters")

    @property
    def age(self):
        return int(self.cfg["stale"] and self.epoch>0)

    def deploy(self,ema=False):
        model=self.ema if ema else (self.lag if self.age else self.net)
        return Shared(self.old,model.eval())

    def counts(self):
        return dict(epoch=self.epoch,teams=self.teams,steps=self.steps,retry_steps=self.retry_steps,
                    updates=self.updates,eligible=self.active_steps)

    def signature(self):
        return dict(contract=self.contract,rep=self.rep,cfg=self.cfg,parent=self.parent,
                    prior=fingerprint(self.old.prior.net),head=fingerprint(self.old.head))

    def save(self,file):
        save(dict(schema="silent-duo-resume/2",**self.signature(),counts=self.counts(),
                  rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                  **{k:getattr(self,k).state_dict() for k in ("net","ema","lag","critic","copt","mopt","vopt")}),file)

    def restore(self,file):
        d=torch.load(file,map_location="cpu",weights_only=True)
        require(d["schema"]=="silent-duo-resume/2" and all(d[k]==v for k,v in self.signature().items()),
                "checkpoint mismatch")
        for k in ("net","ema","lag","critic","copt","mopt","vopt"):
            getattr(self,k).load_state_dict(d[k])
        for k,name in (("epoch","epoch"),("steps","steps"),("teams","teams"),("retry_steps","retry_steps"),
                       ("updates","updates"),("active_steps","eligible")):
            setattr(self,k,d["counts"][name])
        self.rng.bit_generator.state=d["rng"]
        torch.set_rng_state(d["torch_rng"])

    def export(self,file):
        sealed(self.old)
        meta=dict(schema="silent-duo-actor/2",**self.signature(),**self.counts(),model=fingerprint(self.ema))
        save(dict(**meta,state=self.ema.state_dict()),file)
        return dict(**meta,sha256=sha(file))

    def values(self,events,y):
        states=f32(np.stack([s.local.view.public for s in events]))
        x=torch.cat((states,f32([[s.local.mode[0]] for s in events])),dim=1)
        target=f32(y[:,:3])
        with torch.no_grad():
            pred=self.critic(x)
        loss=0.
        for idx in chunks(self.rng.permutation(len(events)),512):
            self.vopt.zero_grad(set_to_none=True)
            err=self.critic(x[idx],target[idx])
            err.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(),.5,error_if_nonfinite=True)
            self.vopt.step()
            loss+=len(idx)*float(err.detach())
        return pred.numpy(),loss/len(events),float(F.mse_loss(pred,target))

    def _assist(self,snippets):
        # Max one snippet per seed. Equal weight per seed, at most 48 free decisions each.
        rows=[]
        weight=[]
        for snip in snippets:
            ix=np.arange(len(snip)) if len(snip)<=48 else self.rng.choice(len(snip),48,replace=False)
            rows.extend(snip[int(k)] for k in ix)
            weight.extend([1./(len(ix)*len(snippets))]*len(ix))
        w=f32(weight)
        nll=0.
        before=[p.grad.detach().clone() if p.grad is not None else None for p in self.net.combat.parameters()]
        self.copt.zero_grad(set_to_none=True)
        for ids in chunks(np.arange(len(rows)),48):
            n=-scores(self.net,rows,ids,True)[0]
            term=(n*(2./n.detach().clamp_min(2.))*w[ids]).sum()
            term.backward()
            nll+=float(term.detach())
        params=list(self.net.combat.parameters())
        norm=lambda seq:float(torch.sqrt(sum(g.square().sum() for g in seq if g is not None)))
        original=norm(before)
        aux=norm([p.grad for p in params])
        coef=min(self.cfg["sil"],.15*original/max(aux,1.e-9))
        for p,g in zip(params,before,strict=True):
            if p.grad is not None:
                p.grad.mul_(coef)
                if g is not None:
                    p.grad.add_(g)
            else:
                p.grad=g
        return dict(cases=len(snippets),n=len(rows),capped_nll=nll,coefficient=coef,
                    grad_fraction=coef*aux/max(original,1.e-9))

    def update(self,events,indices,adv,weight,battle,snippets):
        cfg=self.cfg
        module=self.net.combat if battle else self.net.econ
        opt=self.copt if battle else self.mopt
        mb=cfg["micro"] if battle else 192
        bs=cfg["batch"] if battle else cfg["menu_batch"]
        epochs=cfg["passes"] if battle else cfg["menu_passes"]
        out=dict(steps=0,n=0,eligible=len(indices),kl=0.,entropy=0.,loss=0.,clip_pos=0.,clip_neg=0.,
                 max_grad=0.,stop=False,frozen_error=0.,ess_fraction=1.,saturation=0.,sil=None)
        if not len(indices) or not np.any(adv[indices]):
            return out
        sizes=np.asarray([len(s.local.view.cats) for s in events])
        behavior=f32([s.logp for s in events])
        ref=behavior.clone()
        if self.age:
            # Freeze a single current reference before any gradient for this disjoint branch.
            with torch.no_grad():
                for ids in chunks(indices[np.argsort(sizes[indices],kind="stable")],mb):
                    ref[ids]=scores(self.net,events,ids,battle)[0]
                w=(ref[indices]-behavior[indices]).clamp(max=math.log(2.)).exp()
                out["saturation"]=float((w>=2.).float().mean())
                out["ess_fraction"]=float(w.sum().square()/(w.square().sum()*len(w)))
                require(out["ess_fraction"]>.5,"stale rollout has insufficient support")
        a=f32(adv)
        weights=f32(weight)
        pos=neg=0.
        for _ in range(epochs):
            for group in chunks(self.rng.permutation(indices),bs):
                opt.zero_grad(set_to_none=True)
                group=group[np.argsort(sizes[group],kind="stable")]
                sums=np.zeros(7)
                for ids in chunks(group,mb):
                    logp,entropy=scores(self.net,events,ids,battle)
                    gain,rho,w,d=ratio_terms(logp,ref[ids],behavior[ids],a[ids],cfg["high"])
                    if not out["steps"]:
                        out["frozen_error"]=max(out["frozen_error"],float((rho.detach()-1).abs().max()))
                        require(out["frozen_error"]<.0002,"unstable initial reference ratio")
                    loss=-((gain+cfg["entropy"]*entropy)*weights[ids]).sum()
                    (loss/len(group)).backward()
                    with torch.no_grad():
                        p=a[ids]>0
                        n=a[ids]<0
                        sums+=np.array([float(loss.detach()),float(((rho-1.-d)*w).sum()),float(entropy.sum()),
                                        int(p.sum()),int(n.sum()),int((p&(rho>1.+cfg["high"])).sum()),
                                        int((n&(rho<.8)).sum())])
                if out["steps"] and sums[1]/len(group)>cfg["kl"]:
                    opt.zero_grad(set_to_none=True)
                    out["stop"]=True
                    break
                if battle and cfg["sil"] and snippets and out["sil"] is None:
                    out["sil"]=self._assist(snippets)
                norm=nn.utils.clip_grad_norm_(module.parameters(),cfg["grad_clip"],error_if_nonfinite=True)
                opt.step()
                self.updates+=1
                out["steps"]+=1
                out["max_grad"]=max(out["max_grad"],float(norm))
                out["n"]+=len(group)
                pos+=sums[3]
                neg+=sums[4]
                for k,j in (("loss",0),("kl",1),("entropy",2),("clip_pos",5),("clip_neg",6)):
                    out[k]+=float(sums[j])
            if out["stop"]:
                break
        for k in ("loss","kl","entropy"):
            out[k]/=max(1,out["n"])
        out["clip_pos"]/=max(1.,float(pos))
        out["clip_neg"]/=max(1.,float(neg))
        return out

    def learn(self,trials,snippets=(),retry_steps=0):
        tic=perf_counter()
        cfg=self.cfg
        age=self.age
        require(len(trials)==cfg["teams"] and all(g.row["split"] in ("train","qa") and not g.row["retry"]
                and g.row["version"]==self.epoch-age and g.row["age"]==age and g.row["replica"]==self.rep
                and g.row["method"]=="sample" for g in trials),"mixed batch or invalid policy lag")
        if cfg["stale"]:
            self.lag.load_state_dict(self.net.state_dict())
        self.net.train()
        events,y,team,c,groups,totals=labels(trials,cfg)
        value,loss,mse=self.values(events,y)
        scale=1.-cfg["anneal"]*self.epoch/max(1,cfg["epochs"]-1)
        adv,w,stats=advantages(y,value,team,c,cfg,scale)
        active=y[:,8]==1
        battle=self.update(events,np.flatnonzero(active&(y[:,6]==1)),adv,w,True,snippets)
        menu=self.update(events,np.flatnonzero(active&(y[:,6]==0)),adv,w,False,())
        with torch.no_grad():
            for avg,current in zip(self.ema.parameters(),self.net.parameters(),strict=True):
                avg.lerp_(current,1.-cfg["ema"])
        self.teams+=len(trials)
        self.steps+=sum(g.row["steps"] for g in trials)
        self.retry_steps+=retry_steps
        self.active_steps+=int(active.sum())
        self.epoch+=1
        return dict(**self.counts(),age=age,critic_loss=loss,critic_mse=mse,scale=scale if cfg["aux"] else 0.,
                    crn=groups,labels=totals,eligible_groups=stats,combat=battle,menu=menu,seconds=perf_counter()-tic)
