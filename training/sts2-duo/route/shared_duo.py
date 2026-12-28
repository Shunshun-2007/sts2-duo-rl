"""Shared two-seat policy. No environment handles, team tensors, random streams or return labels."""
from platform_duo import require,load,DIST
from agent0 import (prior,sealed,torch,nn,f32,copy,np,Combat,Resources,combat_batch,macro_batch,
                    tensor_count,fingerprint,runtime)
from visible import (Query,project0,RES,EXTRA,ECON,Kind,T,S,G,R,P,ItemZone,E,CreatureKind,W)
from restricted import restrict_logits
from dataclasses import dataclass
from functools import lru_cache
from torch.nn import functional as F

DOMAINS=("AEONGLASS_DOMINION_POWER","INSATIABLE_DOMINION_POWER","LAGAVULIN_MATRIARCH_DOMINION_POWER")
KINDS=("CARD_REWARD","MAP","EVENT","CARD_SELECT")
GROUPS=ECON+KINDS+("OTHER",)
CONTEXT=1+2*len(DOMAINS)


@dataclass(slots=True)
class LocalState(Query):
    mode:object=None


@lru_cache(maxsize=1)
def domains():
    entries=load(DIST/"vocab/vocab.json")["categories"]["power"]["entries"]
    return {entries.index(k):i for i,k in enumerate(DOMAINS)}


def environment(f,seat,vocab):
    # The game mode is public. No telemetry or undisclosed Dominion roll.
    state=np.zeros(CONTEXT,np.float32)
    state[0]=float(int(f.gvals[G.GAME_MODE])==vocab.id("enum:GameMode","Dread"))
    if state[0] and f.gvals[G.IN_COMBAT]:
        mine=int(f.table(T.SEATS)[seat,S.CREATURE_ROW])
        enemies={j for j,x in enumerate(f.table(T.CREATURES)) if x[E.KIND]==CreatureKind.ENEMY and x[E.ALIVE]}
        ids=domains()
        for x in f.table(T.POWERS):
            if not (int(x[W.VISIBLE_MASK]) & (1<<seat)):
                continue
            owner=int(x[W.OWNER_ROW])
            k=ids.get(int(x[W.POWER_ID]))
            if k is not None and (owner==mine or owner in enemies):
                # Presence plus bounded visible amount, retained even if amount == 0.
                state[1+k+len(DOMAINS)*int(owner!=mine)]+=1.+.5*np.tanh(int(x[W.AMOUNT])/5.)
    return state


def project(f,q,bind,choices,vocab):
    p=project0(f,q,bind,choices,vocab)
    extra,own,g=p.extra,p.own,p.group
    if p.stage and g<0:
        kind=Kind(q.kind).name
        g=GROUPS.index(kind) if kind in GROUPS else len(GROUPS)-1
        # Use previously audited local candidate features. No other player's offer table.
        v=q.view
        extra=np.zeros((v.n,RES),np.float32)
        extra[:,:32]=v.nums[-v.n:,:32]
        extra[:,32]=q.kind/16
        extra[:,37:52]=np.tanh(q.hist)
        extra[:,52:66]=v.public[:14]
        extra[:,66:]=v.nums[0,14:20]
        own=np.zeros(0,np.int32)
    return LocalState(p.view,p.stage,p.seat,p.kind,p.family,p.active,p.hist,
                      extra=extra,group=g,own=own,mode=environment(f,p.seat,vocab))


def zero(m):
    nn.init.zeros_(m.weight)
    if m.bias is not None:
        nn.init.zeros_(m.bias)
    return m


class Gate(nn.Module):
    """Identity on transfer. Pre-Wo head gate and Post-Wo channel gate."""
    def __init__(self,b):
        super().__init__()
        self.core=b
        d=b.proj.in_features
        self.head=zero(nn.Linear(d,b.h))
        self.post=zero(nn.Linear(d,d))

    def forward(self,x,mask):
        m=self.core
        b,n,d=x.shape
        a=m.norm1(x)
        q,k,v=m.qkv(a).view(b,n,3,m.h,d//m.h).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        y=y.transpose(1,2)*(2*torch.sigmoid(self.head(a))).unsqueeze(-1)
        x=x+m.proj(y.reshape(b,n,d))*(2*torch.sigmoid(self.post(a)))
        return x+m.ffn(m.norm2(x))


class Battle(Combat):
    def __init__(self,base):
        super().__init__(base)
        self.context=zero(nn.Linear(CONTEXT+EXTRA,128,bias=False))

    def forward(self,cat,num,ex,valid,idx,env,mask):
        m=self.encoder
        ctx=env[:,None,:].expand(-1,ex.size(1),-1)
        x=m.emb(cat+m.offset).sum(-2)+m.numeric(num)+self.extra(ex)
        x=x+self.context(torch.cat([ctx,ctx[:,:,:1]*ex],-1))
        attn=None if valid is None else valid[:,None,None,:]
        for block in m.blocks:
            x=block(x,attn)
        z=(m.score(m.norm(x))+self.readout(ex)).squeeze(-1).gather(1,idx)
        return z.masked_fill(~mask,-1.e9)


class Menus(Resources):
    """Separate output rows protect rare menu families from reward-screen gradients."""
    def __init__(self):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(RES+44+CONTEXT,96),nn.Tanh(),
                                 zero(nn.Linear(96,len(GROUPS),bias=False)))
        self.direct=zero(nn.Linear(RES,len(GROUPS),bias=False))

    def forward(self,ids,x,own,base,env,group,mask):
        n=x.shape[1]
        vec=self.inventory(own).sum(1)/((own!=0).sum(1).clamp_min(1).sqrt()[:,None])
        item=self.items(ids[:,:,0])
        key=self.items(torch.where(ids[:,:,1]>0,ids[:,:,1]+2048,0))
        w=torch.cat([x,item,key,vec[:,None,:].expand(-1,n,-1),env[:,None,:].expand(-1,n,-1)],-1)
        delta=(self.trunk(w)+self.direct(x)).gather(2,group[:,None,None].expand(-1,n,1)).squeeze(-1)
        # Only Gold/Relic get a residual at REWARD. All native actions remain eligible.
        return restrict_logits(base+delta,base,x,mask)


class Network(nn.Module):
    def __init__(self,old,init):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init)
            self.combat=Battle(old.prior.net)
            self.econ=Menus()
        self.gated=False

    def gates(self):
        require(not self.gated,"gates already installed")
        with torch.random.fork_rng(devices=[]):
            m=self.combat.encoder
            m.blocks=nn.ModuleList(Gate(b) for b in m.blocks)
        self.gated=True
        return self


def inputs(qs,combat):
    m=(combat_batch if combat else macro_batch)(qs)
    env=f32(np.stack([q.mode for q in qs]))
    extra=(env,) if combat else (env,torch.tensor([q.group for q in qs],dtype=torch.long))
    return (*m[:-1],*extra,m[-1])


class Shared:
    def __init__(self,old,net):
        self.old,self.net=old,net
        self.calls=0

    @torch.no_grad()
    def __call__(self,qs):
        out=[None]*len(qs)
        for stage,module in enumerate((self.net.combat,self.net.econ)):
            ix=[i for i,q in enumerate(qs) if q.stage==stage]
            if not ix:
                continue
            part=[qs[i] for i in ix]
            if stage:
                for q,z in zip(part,self.old(part),strict=True):
                    q.cached=None
                    q.frozen=z.astype(np.float32,copy=True)
            z=module(*inputs(part,stage==0)).numpy()
            for i,s in zip(ix,z,strict=True):
                out[i]=s[:qs[i].view.n].copy()
        self.calls+=len(qs)
        return out
