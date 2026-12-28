"""Synchronous paired-seat policy optimisation. CPU, one rollout version at a time."""
from common0 import require,load,digest,sha,Path
from agent0 import (prior,Nets,Actor0,counters,fingerprint,torch,nn,combat_batch,macro_batch,f32,sealed,
                    tensor_count,np,copy)
from objectives import targets,advantage
import math
from time import perf_counter
from torch.nn import functional as F


class Value(nn.Module):
    """Team outcome, curriculum progress and battle outcome, from public pre-decision inputs only."""
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(24,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3))
        nn.init.zeros_(self.body[-1].weight)
        with torch.no_grad():
            self.body[-1].bias.copy_(torch.tensor([0.,.16,.5]))

    def forward(self,x):
        return self.body(x)


def chunks(ix,n):
    for j in range(0,len(ix),n):
        yield ix[j:j+n]


def terms(net,events,ids,battle,powers):
    steps=[events[int(i)] for i in ids]
    q=[s.local for s in steps]
    if battle:
        m=combat_batch(q)
        z=net.combat(*m,powers=powers)
    else:
        m=macro_batch(q)
        z=net.econ(*m)
    logp=F.log_softmax(z,dim=-1)
    acts=torch.tensor([s.index for s in steps],dtype=torch.long)
    loga=logp.gather(1,acts[:,None]).squeeze(-1)
    old=torch.tensor([s.logp for s in steps],dtype=torch.float32)
    require(bool(m[-1].gather(1,acts[:,None]).all()),"masked action in buffer")
    ent=-(logp.exp()*logp).sum(dim=-1)
    return loga,old,ent,logp,m[-1]


def stat_vec():
    return dict(n=0,steps=0,epochs=0,kl=0.,clip=0.,entropy=0.,loss=0.,max_grad=0.,frozen_error=0.,stop=False)


class Learner:
    def __init__(self,cfg,rep,interface,old=None):
        self.cfg=cfg
        self.interface=interface
        self.rep=rep
        self.old=old or prior()
        self.net=Nets(self.old,rep)
        self.ema=copy.deepcopy(self.net).eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(rep+300)
            self.critic=Value()
        self.vopt=torch.optim.Adam(self.critic.parameters(),lr=.002,eps=1.e-5,foreach=False)
        self.copt=torch.optim.AdamW([dict(params=self.net.combat.encoder.parameters(),lr=cfg["lr_encoder"]),
                dict(params=self.net.combat.extra.parameters(),lr=cfg["lr_state"]),
                dict(params=self.net.combat.readout.parameters(),lr=cfg["lr_readout"])],
                weight_decay=0.,eps=1.e-5,foreach=False)
        self.mopt=torch.optim.AdamW(self.net.econ.parameters(),lr=cfg["lr_resources"],weight_decay=0.,
                                    eps=1.e-5,foreach=False)
        self.net.combat.requires_grad_(cfg["combat"])
        self.net.econ.requires_grad_(cfg["resources"])
        self.epoch=self.steps=self.updates=self.teams=0
        self.rng=np.random.default_rng(rep+577)

    def deploy(self,ema=False):
        return Actor0(self.old,(self.ema if ema else self.net).eval(),powers=self.cfg["powers"],
                      economy=self.cfg["resources"],battle=self.cfg["combat"])

    def state(self):
        return dict(schema="a0-checkpoint/1",cfg=self.cfg,interface=self.interface,rep=self.rep,
                    net=self.net.state_dict(),ema=self.ema.state_dict(),critic=self.critic.state_dict(),
                    copt=self.copt.state_dict(),mopt=self.mopt.state_dict(),vopt=self.vopt.state_dict(),
                    rng=self.rng.bit_generator.state,torch_rng=torch.get_rng_state(),epoch=self.epoch,
                    steps=self.steps,updates=self.updates,teams=self.teams)

    def save(self,path):
        temp=path.with_suffix(".writing")
        torch.save(self.state(),temp)
        temp.replace(path)

    def restore(self,path):
        state=torch.load(path,map_location="cpu",weights_only=True)
        require(state["schema"]=="a0-checkpoint/1" and state["cfg"]==self.cfg and state["rep"]==self.rep
                and state["interface"]==self.interface,"incompatible continuation")
        for k in ("net","ema","critic","copt","mopt","vopt"):
            getattr(self,k).load_state_dict(state[k])
        for k in ("epoch","steps","updates","teams"):
            setattr(self,k,state[k])
        self.rng.bit_generator.state=state["rng"]
        torch.set_rng_state(state["torch_rng"])

    def save_ema(self,path):
        meta=dict(schema="a0-ema/1",interface=self.interface,cfg=self.cfg,rep=self.rep,
                  epoch=self.epoch,steps=self.steps,teams=self.teams,updates=self.updates,
                  fingerprint=fingerprint(self.ema),prior=fingerprint(self.old.prior.net),
                  heads=fingerprint(self.old.head))
        tmp=path.with_suffix(".writing")
        torch.save(dict(**meta,state=self.ema.state_dict()),tmp)
        tmp.replace(path)
        return dict(**meta,sha256=sha(path))

    def train_value(self,x,y):
        v=self.critic
        sample=f32(np.stack([s.local.view.public for s in x]))
        target=f32(y[:,:3])
        with torch.no_grad():
            pred=v(sample)
        loss=0.
        for ix in chunks(self.rng.permutation(len(x)),512):
            self.vopt.zero_grad(set_to_none=True)
            value=v(sample[ix])
            err=F.mse_loss(value,target[ix])
            err.backward()
            nn.utils.clip_grad_norm_(v.parameters(),.5,error_if_nonfinite=True)
            self.vopt.step()
            loss+=len(ix)*float(err.detach())
        return pred.numpy(),loss/len(x)

    def train_part(self,events,ix,adv,w,battle):
        """Each PPO step accumulates microbatches weighted by their true number of accepted actions."""
        cfg=self.cfg
        opt=self.copt if battle else self.mopt
        module=self.net.combat if battle else self.net.econ
        mb=cfg["micro"] if battle else 192
        bs=cfg["batch"] if battle else cfg["menu_batch"]
        n_epochs=cfg["passes"] if battle else cfg["menu_passes"]
        stats=stat_vec()
        if not len(ix) or not np.any(adv[ix]):
            return stats
        stats["eligible"]=len(ix)
        sizes=np.array([len(x.local.view.cats) for x in events])
        weights=f32(w)
        a=f32(adv)
        max_drift=cfg["kl"]
        for j in range(n_epochs):
            stats["epochs"]+=1
            for group in chunks(self.rng.permutation(ix),bs):
                if stats["stop"]:
                    break
                opt.zero_grad(set_to_none=True)
                group=group[np.argsort(sizes[group],kind="stable")]
                sums=np.zeros(4)
                for ids in chunks(group,mb):
                    loga,old,ent,_,_=terms(self.net,events,ids,battle,cfg["powers"])
                    ratio=torch.exp((loga-old).clamp(-10,10))
                    bound=ratio.clamp(1-cfg["clip"],1+cfg["clip"])
                    if not stats["steps"]:
                        stats["frozen_error"]=max(stats["frozen_error"],float((ratio.detach()-1).abs().max()))
                        require(stats["frozen_error"]<.00015,"behavior score not reproduced")
                    gain=torch.minimum(ratio*a[ids],bound*a[ids])
                    pol=-((gain+cfg["entropy"]*ent)*weights[ids]).sum()
                    (pol/len(group)).backward()
                    with torch.no_grad():
                        sums+=np.array([float(pol.detach()),float((ratio-1-(loga-old)).sum()),
                                        float((bound!=ratio).sum()),float(ent.sum())])
                if sums[1]/len(group)>max_drift and stats["steps"]:
                    opt.zero_grad(set_to_none=True)
                    stats["stop"]=True
                    break
                norm=nn.utils.clip_grad_norm_(module.parameters(),cfg["grad_clip"],error_if_nonfinite=True)
                stats["max_grad"]=max(stats["max_grad"],float(norm))
                opt.step()
                self.updates+=1
                stats["steps"]+=1
                stats["n"]+=len(group)
                for k,v in zip(("loss","kl","clip","entropy"),sums,strict=True):
                    stats[k]+=float(v)
            if stats["stop"]:
                break
        for k in ("loss","kl","clip","entropy"):
            stats[k]/=max(1,stats["n"])
        return stats

    def learn(self,trials,total):
        tick=perf_counter()
        require(all(g.row["split"] in ("train","qa") and g.row["version"]==self.epoch
                and g.row["method"]=="sample" for g in trials),"non-training example or mixed versions")
        self.net.train()
        events,y,coverage=targets(trials)
        v,vloss=self.train_value(events,y)
        scale=1.-.35*self.epoch/max(1,total-1)
        adv,weights,stats=advantage(y,v,self.cfg,scale)
        require(np.isfinite(adv).all() and np.isfinite(weights).all(),"nonfinite advantage")
        active=y[:,8].astype(bool)
        b=active & (y[:,6]==1)
        m=active & (y[:,7]>=0)
        combat=self.train_part(events,np.flatnonzero(b),adv,weights,True) if self.cfg["combat"] else stat_vec()
        menu=self.train_part(events,np.flatnonzero(m),adv,weights,False) if self.cfg["resources"] else stat_vec()
        with torch.no_grad():
            for avg,current in zip(self.ema.parameters(),self.net.parameters(),strict=True):
                avg.lerp_(current,1.-self.cfg["ema"])
        self.epoch+=1
        self.teams+=len(trials)
        self.steps+=len(events)
        return dict(epoch=self.epoch,steps=self.steps,teams=self.teams,actor_updates=self.updates,
                    critic_mse=vloss,coverage=coverage,groups=stats,combat=combat,menu=menu,
                    local_mean=float(y[:,3].mean()),aux_scale=scale if self.cfg["aux"] else 0.,
                    seconds=perf_counter()-tick)


def restore_ema(path,interface,old=None):
    old=old or prior()
    state=torch.load(path,map_location="cpu",weights_only=True)
    require(state["schema"]=="a0-ema/1" and state["interface"]==interface and
            state["prior"]==fingerprint(old.prior.net) and state["heads"]==fingerprint(old.head),
            "unrecognised EMA or wrong transferred menu")
    net=Nets(old,state["rep"])
    net.load_state_dict(state.pop("state"))
    require(fingerprint(net)==state["fingerprint"],"invalid EMA")
    return old,net.eval().requires_grad_(False),state
