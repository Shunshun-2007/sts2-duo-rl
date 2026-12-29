"""Successful encounter examples only. No serialized code, local IDs or hidden state in the actor."""
from collections import Counter
from copy import deepcopy
from act_base import require,digest
from act_model import SCALE,WIDTH,CombatDelta,torch,np,fingerprint
from act_roll import Action
from act_ppo import Adam,PARAM,F,matrices
from act_rescue import KEEP,EPOCHS,KL,REGULARIZE,CAP,ROOT_RNG


def chosen(rows):
    """Choose by lane hash, independent of downstream score, number of turns or deck."""
    by_seed = {}
    for r in rows:
        i = r["index"]
        if r["recovered"] and r["randomized"]:
            by_seed.setdefault(i,[]).append(r)
    return [r for i,v in sorted(by_seed.items()) for r in sorted(v,key=lambda x:
            digest([ROOT_RNG,x["target"],i,x["lane"]]))[:KEEP]]


def save(path,rows,raw):
    winners = chosen(rows)
    if not winners:
        return
    acts,slots = [],[]
    for r in winners:
        i,k = r["index"],r["lane"]
        for step in r["randomized"]:
            j,action = raw[i,k][step]
            slots.append((i,k,step,j,action.chosen,len(action.ids)))
            acts.append(action)
    np.savez_compressed(path,slots=np.array(slots,np.int64),ids=np.concatenate([a.ids for a in acts]),
             x=np.vstack([a.x for a in acts]),base=np.concatenate([a.parent for a in acts]),
             frozen=np.concatenate([a.old for a in acts]))


def read(path,rows):
    winners = chosen(rows)
    require(path.is_file()==bool(winners),"unexpected demonstration file")
    if not winners:
        return []
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)=={"slots","ids","x","base","frozen"},"bad numeric example keys")
        slots,ids,x,base,old = [f[k] for k in ("slots","ids","x","base","frozen")]
    size = len(ids)
    require(ids.shape==base.shape==old.shape==(size,) and x.shape==(size,WIDTH) and
            ids.dtype==slots.dtype==np.int64 and x.dtype==base.dtype==old.dtype==np.float32 and
            np.all((ids>=0)&(ids<1024)&(ids!=1)) and np.all(np.abs(x)<=3.) and
            np.isfinite(old).all() and np.isfinite(base).all() and
            slots.shape==(sum(len(r["randomized"]) for r in winners),6),"invalid demonstration tensors")
    events = []
    offset,j = 0,0
    for r in winners:
        group = []
        for step in r["randomized"]:
            idx,lane,pos,native,selected,n = map(int,slots[j])
            require((idx,lane,pos,native,n)==(r["index"],r["lane"],step,r["moves"][step][0],
                    r["moves"][step][4]) and 0<=selected<n and n>=2 and offset+n<=size,"unbound example")
            section = slice(offset,offset+n)
            require((ids[section]>=2).any(),"no playable demonstration")
            group.append(Action(ids[section],x[section],base[section],old[section],selected))
            offset += n
            j += 1
        events.append((r["index"],group))
    require(offset==size,"extra examples")
    return events


def batches(events):
    counts = Counter(i for i,_ in events)
    actions,p = [],[]
    for i,trajectory in events:
        require(0<len(trajectory) and 1<=counts[i]<=KEEP,"unbalanced rescue bank")
        actions.extend(trajectory)
        p.extend([1./(len(counts)*counts[i]*len(trajectory))]*len(trajectory))
    require(abs(sum(p)-1.)<1.e-6,"probability mass")
    for j in range(0,len(actions),256):
        yield matrices(actions[j:j+256]),torch.tensor(p[j:j+256],dtype=torch.float32)


def fit(initial,events):
    """Freeze demonstration collection. Accumulate gradients in bounded chunks."""
    if not events:
        return initial,[]
    net = CombatDelta.unpack(initial).requires_grad_(True).train()
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = Adam(net)
    log = []
    for epoch in range(EPOCHS):
        before = fingerprint(net)
        net.zero_grad(set_to_none=True)
        kl = nll = 0.
        for (ids,x,base,old,selected,mask),w in batches(events):
            logits = ((base+SCALE*net(ids,x))/SCALE).masked_fill(~mask,-1.e9)
            frozen = (old/SCALE).masked_fill(~mask,-1.e9)
            if epoch==0:
                require(float((logits.detach()-frozen).abs().max())<5.e-5,"different parent scores")
            ref = F.log_softmax(frozen,dim=1)
            pred = F.log_softmax(logits,dim=1)
            neg = -pred.gather(1,selected.reshape(-1,1)).flatten()
            trust = (ref.exp()*(ref-pred)).sum(-1)
            kl += float(torch.dot(w,trust.detach()))
            nll += float(torch.dot(w,neg.detach()))
            capped = neg*(CAP/neg.detach().clamp_min(CAP))
            torch.dot(w,capped+REGULARIZE*trust).backward()
        if kl>KL:
            break
        grad = opt.step()
        with torch.no_grad():
            for p,mean in zip(net.parameters(),ema.parameters(),strict=True):
                mean.lerp_(p,1.-PARAM["ema"])
        require(grad>0 and not torch.cuda.is_initialized(),"bad self-imitation update")
        log.append(dict(epoch=epoch,grad=grad,kl=kl,nll=nll,before=before,
                        after=fingerprint(net),ema=fingerprint(ema)))
    require(log and log[-1]["ema"]!=initial["model"],"no trained head")
    return ema.pack(),log
