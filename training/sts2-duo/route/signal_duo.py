"""Team returns after native completion. No action-facing information in this module."""
from platform_duo import require,Counter
from shared_duo import torch,F,nn,np,zero,GROUPS
from objectives import targets
import math
from collections import defaultdict


def mass(y,bins=101,sigma=.75):
    require(y.isfinite().all() and bool(((y>=0)&(y<=1)).all()),"HL target out of bounds")
    edges=torch.arange(bins+1,device=y.device,dtype=y.dtype)/bins
    cdf=.5*(1+torch.erf((edges-y.unsqueeze(-1))*(bins/(math.sqrt(2)*sigma))))
    value=(cdf[...,1:]-cdf[...,:-1]).clamp_min(0)
    return value/value.sum(dim=-1,keepdim=True).clamp_min(1.e-9)


class TeamValue(nn.Module):
    """No shared parameters with the actors. The 25th public scalar is the game mode."""
    def __init__(self,hl=False):
        super().__init__()
        self.hl=hl
        self.body=nn.Sequential(nn.Linear(25,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.predict=zero(nn.Linear(64,303 if hl else 3))
        self.register_buffer("centers",(torch.arange(101)+.5)/101)
        with torch.no_grad():
            initial=torch.tensor([0.,.16,.50])
            if hl:
                # Broad prior rather than three point masses.
                t=-.5*((self.centers[None,:]-initial[:,None])/.15)**2
                self.predict.bias.copy_(t.flatten())
            else:
                self.predict.bias.copy_(initial)

    def forward(self,x,labels=None):
        y=self.predict(self.body(x))
        if not self.hl:
            return y if labels is None else F.mse_loss(y,labels)
        logits=y.view(-1,3,101)
        if labels is None:
            return (logits.softmax(-1)*self.centers).sum(-1)
        return -(mass(labels)*logits.log_softmax(-1)).sum(-1).mean()


def ratio_terms(logp,ref,behavior,adv,high=.20):
    log_delta=(logp-ref.detach()).clamp(-10.,10.)
    rho=log_delta.exp()
    w=(ref-behavior).detach().clamp(max=math.log(2.)).exp()
    clipped=rho.clamp(.8,1.+high)
    objective=w*torch.minimum(rho*adv,clipped*adv)
    return objective,rho,w,log_delta


def corrections(items):
    """One leave-one-out estimate per complete team. Replays are not eligible."""
    groups=defaultdict(list)
    result=np.zeros(len(items),np.float32)
    counts=Counter()
    for i,tr in enumerate(items):
        r=tr.row
        require(r["reason"] in ("WIN","DEATH") and r["result"] in ("win","loss")
                and (r["reason"]=="WIN")== (r["result"]=="win")
                and not r["retry"] and r["method"]=="sample" and r["split"] in ("train","qa"),
                "invalid group member")
        groups[(r["split"],r["mode"],r["ascension"],tuple(r["characters"]),r["seed"],r["initial"],
                r["index"],r["priority"],r["version"],r["age"],r["replica"])].append(i)
    for indices in groups.values():
        require(len(indices)==4 and {items[j].row["lane"] for j in indices}==set(range(4)),
                "CRN group incomplete, wrong initial state or duplicate")
        win=np.array([items[j].row["result"]=="win" for j in indices],dtype=np.float32)
        result[indices]=win-(win.sum()-win)/3.
        require(abs(float(result[indices].sum()))<1.e-6,"unbalanced group")
        counts["all_win" if win.sum()==4 else "all_loss" if win.sum()==0 else "mixed"]+=1
    return result,dict(counts)


def labels(trials,cfg):
    events,ys,totals=targets(trials)
    team=np.repeat(np.arange(len(trials)),[len(t.steps) for t in trials])
    active=np.ones(len(events),bool)
    if cfg["goal"]=="act1":
        # Native play continues. No reward or PPO data from acts after the boundary.
        for i,t in enumerate(trials):
            r=t.row
            idx=team==i
            won=[b for b in r["fights"] if b["act"]==1 and b["status"]=="won"]
            ys[idx,0]=float(r["highest_act"]>=2 or r["result"]=="win")
            ys[idx,1]=min(1.,sum(1+(b["room"]=="Elite")+2*(b["room"]=="Boss") for b in won)/12.)
            total=sum(b["act"]==1 for b in r["fights"])
            for j in np.flatnonzero(idx):
                s=events[j]
                if s.act>1:
                    active[j]=False
                elif s.fight==total and s.local.stage==1:
                    ys[j,2]=ys[j,0]
    else:
        require(cfg["goal"]=="clear","goal")
    if cfg["group"]:
        crn,counts=corrections(trials)
    else:
        crn,counts=np.zeros(len(trials),np.float32),{}
    return [s for s,keep in zip(events,active,strict=True) if keep],ys[active],team[active],crn,counts,totals


def advantages(y,value,team,crn,cfg,scale):
    """Full undiscounted team Monte Carlo. Local shaping is annealed independently."""
    terminal,prog,battle,short,four,elite,fight,group,free=y.T
    require(value.shape==(len(y),3) and np.isfinite(value).all(),"invalid critic")
    adv=np.zeros(len(y),np.float32)
    weights=np.ones_like(adv)
    # In a constant-return batch use the observed constant as baseline. No spurious
    # actor signal from fitting a not-yet-calibrated terminal value.
    raw=4.*(terminal-value[:,0]) if np.ptp(terminal)>0 else np.zeros_like(terminal)
    groups=[]
    for g in range(-1,len(GROUPS)):
        ix=(free==1)&(group==g)
        if not ix.any():
            continue
        require(bool(np.all(fight[ix]==(g==-1))),"phase mismatch")
        local=raw[ix].copy()
        if cfg["aux"]:
            local+=scale*((prog[ix]-value[ix,1])*1.4+(battle[ix]-value[ix,2])*(.50 if g==-1 else .75)
                          +short[ix]*(.90 if g==-1 else 1.3))
        if len(local)>1:
            local-=local.mean()
        if g==-1 and cfg["aux"]:
            p=1.+four[ix]+1.5*elite[ix]
            weights[ix]=p/p.mean()
        if g>=0 and cfg["group"]:
            local/=max(.25,float(local.std()))
            local+=cfg["alpha"]*crn[team[ix]]
        adv[ix]=np.clip(local,-3.,3.)
        groups.append(dict(group=g,n=int(ix.sum()),std=float(local.std()),mean_abs=float(abs(local).mean())))
    if cfg["group"]:
        ix=(fight==0)&(free==1)
        if ix.any():
            count=np.bincount(team[ix])
            weights[ix]=1./count[team[ix]]
            weights[ix]/=weights[ix].mean()
    require(np.isfinite(adv).all() and np.isfinite(weights).all(),"nonfinite targets")
    return adv,weights,groups


def winning_slices(parents,attempts):
    """Keep the first successful retry per distinct source seed. Never use a later battle."""
    index={(t.row["index"],t.row["seed"]):t.row for t in parents}
    require(len(index)==len(parents),"SIL expects one parent per seed")
    chosen={}
    audits=[]
    for trial in attempts:
        r=trial.row
        key=r["index"],r["seed"]
        p=index[key]
        k=len(p["fights"])-1
        require(r["retry"] and r["split"]==p["split"] and r["split"] in ("qa","train")
                and p["reason"]=="DEATH" and k>=0 and p["fights"][k]["status"]=="loss"
                and p["mode"]==r["mode"] and r["starts"][:k+1]==p["starts"]
                and r["version"]==p["version"] and p["replica"]==r["replica"],"SIL provenance")
        b=r["fights"][k]
        won=b["status"]=="won"
        if won and key not in chosen:
            snippet=[s for s in trial.steps[b["step"]:b["end"]] if s.ready and s.local.stage==0]
            require(all(s.fight==k+1 for s in snippet),"wrong encounter")
            if snippet:
                chosen[key]=snippet
        audits.append(dict(index=r["index"],seed=r["seed"],encounter=k+1,step=b["step"],end=b["end"],
                           lane=r["lane"],won=won,stamp=r["starts"][k]["prefix"],steps=r["steps"]))
    return list(chosen.values()),audits
