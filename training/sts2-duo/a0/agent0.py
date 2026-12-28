"""Dispatched once per seat-local observation. No look-ahead or decision rules."""
from common0 import p,require,load,sha,HEAD,PREV
from visible import POWER_NAMES,BASIC,EXTRA,RES,ECON
from residual import fixed,frozen,read_ema,Policy
from model import torch,nn,tensor_count,fingerprint,runtime
from tokens import DIMS,NUM
import numpy as np
import copy


def prior():
    p.actor_sign()
    head=read_ema(HEAD,load(PREV/"registration.json")["interface"],"paired_h",4801)
    return Policy(frozen(),head,"full")


def sealed(old):
    fixed(old.prior)
    require(fingerprint(old.head)==p.ACTOR and not old.head.training and
            all(not x.requires_grad and x.grad is None for x in old.head.parameters()),"menu trunk updated")


def f32(x):
    return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))


def combat_batch(qs):
    n=len(qs)
    if n==1:
        q=qs[0]
        v=q.view
        return (torch.from_numpy(v.cats)[None],torch.from_numpy(v.nums)[None],torch.from_numpy(q.extra)[None],
                None,torch.arange(len(v.cats)-v.n,len(v.cats))[None],torch.ones(1,v.n,dtype=torch.bool))
    length=max(len(q.view.cats) for q in qs)
    acts=max(q.view.n for q in qs)
    cat=np.zeros((n,length,len(DIMS)),np.int32)
    num=np.zeros((n,length,NUM),np.float32)
    ex=np.zeros((n,length,EXTRA),np.float32)
    valid=np.zeros((n,length),bool)
    indices=np.zeros((n,acts),np.int64)
    mask=np.zeros((n,acts),bool)
    for i,q in enumerate(qs):
        v=q.view
        t=len(v.cats)
        cat[i,:t]=v.cats
        num[i,:t]=v.nums
        ex[i,:t]=q.extra
        valid[i,:t]=True
        indices[i,:v.n]=np.arange(t-v.n,t)
        mask[i,:v.n]=True
    return tuple(torch.from_numpy(x) for x in (cat,num,ex,valid,indices,mask))


def macro_batch(qs):
    n=len(qs)
    width=max(q.view.n for q in qs)
    length=max(1,max(len(q.own) for q in qs))
    ids=np.zeros((n,width,2),np.int32)
    x=np.zeros((n,width,RES),np.float32)
    own=np.zeros((n,length),np.int32)
    z=np.zeros((n,width),np.float32)
    mask=np.zeros((n,width),bool)
    for i,q in enumerate(qs):
        v=q.view
        ids[i,:v.n]=v.cats[-v.n:,2:4]
        x[i,:v.n]=q.extra
        own[i,:len(q.own)]=q.own
        z[i,:v.n]=q.frozen
        mask[i,:v.n]=True
    return tuple(torch.from_numpy(t) for t in (ids,x,own,z,mask))


class Combat(nn.Module):
    """Unfreeze every parameter used to produce combat logits."""
    def __init__(self,base):
        super().__init__()
        self.encoder=copy.deepcopy(base)
        del self.encoder.menu_score
        self.encoder.requires_grad_(True)
        self.extra=nn.Linear(EXTRA,128,bias=False)
        nn.init.zeros_(self.extra.weight)
        self.readout=nn.Sequential(nn.Linear(EXTRA,80),nn.Tanh(),nn.Linear(80,1,bias=False))
        nn.init.zeros_(self.readout[-1].weight)

    def forward(self,cat,num,ex,valid,idx,mask,*,powers=True):
        if not powers:
            ex=nn.functional.pad(ex[:,:,:BASIC],(0,EXTRA-BASIC))
        m=self.encoder
        x=m.emb(cat+m.offset).sum(dim=-2)+m.numeric(num)+self.extra(ex)
        attn=None if valid is None else valid[:,None,None,:]
        for block in m.blocks:
            x=block(x,attn)
        z=(m.score(m.norm(x))+self.readout(ex)).squeeze(-1).gather(1,idx)
        return z.masked_fill(~mask,-1.e9)


class Resources(nn.Module):
    """A learned logit correction over ALL legal actions of four menu kinds.
    Own relics and potions form an unordered set. Other offers use local IDs only.
    """
    def __init__(self):
        super().__init__()
        self.items=nn.Embedding(3072,16,padding_idx=0)
        self.inventory=nn.Embedding(1024,12,padding_idx=0)
        for emb in (self.items,self.inventory):
            nn.init.normal_(emb.weight,std=.07)
            with torch.no_grad():
                emb.weight[0].zero_()
        self.trunk=nn.Sequential(nn.Linear(RES+44,96),nn.Tanh(),nn.Linear(96,1,bias=False))
        self.direct=nn.Linear(RES,1,bias=False)
        nn.init.zeros_(self.direct.weight)
        nn.init.zeros_(self.trunk[-1].weight)

    def forward(self,ids,x,own,base,mask):
        ownvec=self.inventory(own).sum(1)/((own!=0).sum(1).clamp_min(1).sqrt()[:,None])
        item=self.items(ids[:,:,0])
        key=self.items(torch.where(ids[:,:,1]>0,ids[:,:,1]+2048,0))
        w=torch.cat([x,item,key,ownvec[:,None,:].expand(-1,x.size(1),-1)],-1)
        delta=(self.trunk(w)+self.direct(x)).squeeze(-1)
        return (base+delta).masked_fill(~mask,-1.e9)


class Nets(nn.Module):
    def __init__(self,old,init):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init)
            self.combat=Combat(old.prior.net)
            self.econ=Resources()


class Actor0:
    """The pre-existing card, route and menu scores use one preserved menu branch."""
    def __init__(self,old,net,powers=True,economy=True,battle=True,disabled=()):
        self.old,self.net=old,net
        self.powers=powers
        self.groups=set(range(len(ECON)))-set(disabled) if economy else set()
        self.battle=battle
        self.calls=0

    @torch.no_grad()
    def __call__(self,qs):
        output=[None]*len(qs)
        mi=[i for i,q in enumerate(qs) if q.stage==1 or not self.battle]
        ci=[i for i,q in enumerate(qs) if q.stage==0 and self.battle]
        if ci:
            z=self.net.combat(*combat_batch([qs[i] for i in ci]),powers=self.powers).numpy()
            for r,i in enumerate(ci):
                output[i]=z[r,:qs[i].view.n].copy()
        if mi:
            m=self.old([qs[i] for i in mi])
            for i,x in zip(mi,m,strict=True):
                q=qs[i]
                q.cached=None
                q.frozen=x.astype(np.float32,copy=True)
                output[i]=q.frozen
            ei=[i for i in mi if qs[i].group in self.groups]
            if ei:
                z=self.net.econ(*macro_batch([qs[i] for i in ei])).numpy()
                for r,i in enumerate(ei):
                    output[i]=z[r,:qs[i].view.n].copy()
        self.calls+=len(qs)
        return output


def counters(m):
    return dict(combat_base=tensor_count(m.combat.encoder),state=tensor_count(m.combat)-tensor_count(m.combat.encoder),
                resources=tensor_count(m.econ),total=tensor_count(m))
