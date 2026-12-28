"""A zero-initialized local score adjustment. No trace labels or future information."""
from stock_spec import SPEC,require
from shared_duo import (LocalState,project,Shared,torch,nn,np,f32,Kind,T,S,P,ItemZone,ECON,
                        fingerprint,prior,sealed,runtime,tensor_count)
from visible import Verb,ACTIONS
from dataclasses import dataclass
from torch.nn import functional as F

NAMES=("use","discard","reward","shop")
WIDTH=24
NO_ITEM=4


@dataclass(slots=True)
class LocalStock(LocalState):
    factors:object=None
    base:object=None


def own(f,i):
    return [(int(r[P.SLOT]),int(r[P.POTION_ID])) for r in f.table(T.POTIONS)
            if r[P.SEAT]==i and r[P.ZONE]==ItemZone.OWNED]


def features(q,stock,capacity):
    n=q.view.n
    if n<=1:
        return None
    v=q.view
    ids=v.cats[-n:]
    slots=np.full(n,NO_ITEM,np.int64)
    slots[ids[:,1]==Verb.USE_POTION]=0
    slots[ids[:,1]==Verb.DISCARD_POTION]=1
    if q.stage and q.group==ECON.index("REWARD"):
        slots[q.extra[:,ACTIONS.index("Potion")]>0]=2
    if q.stage and q.group==ECON.index("SHOP"):
        slots[q.extra[:,ACTIONS.index("POTION")]>0]=3
    if not (slots<NO_ITEM).any():
        return None
    item=np.where((ids[:,2]>1024)&(ids[:,2]<1536),ids[:,2]-1024,0).astype(np.int64)
    x=np.zeros((n,WIDTH),np.float32)
    a=v.public
    x[:,:14]=(1.,stock/3,max(0,capacity-stock)/3,float(stock>=capacity),
              a[1]/max(a[2],.01),a[8]/max(a[9],.01),a[3],a[4],a[15]/2,
              float(q.stage),float(not q.stage),float(q.kind==Kind.REWARD),
              float(q.kind==Kind.MAP),float(q.kind==Kind.EVENT))
    if q.stage:
        x[:,14:18]=v.nums[0,14:18]
        x[:,18:21]=v.nums[-n:,28:31]
    else:
        x[:,14:18]=q.extra[-n:,15:19]
        x[:,18:21]=v.nums[-n:,8:11]
        x[:,21:]=v.nums[-n:,13:16]
    require(np.isfinite(x).all() and all(0<=j<512 for j in item),"potion factors")
    return slots,item,x


def perceive(f,request,bind,choices,voc):
    q=project(f,request,bind,choices,voc)
    if q.view.n<=1:
        return q
    # Skip allocating a residual when no consumable is present in any local action.
    if not (q.stage and q.group in (ECON.index("REWARD"),ECON.index("SHOP"))):
        tags=q.view.cats[-q.view.n:,1]
        if not np.any((tags==Verb.USE_POTION)|(tags==Verb.DISCARD_POTION)):
            return q
    stock=features(q,len(own(f,q.seat)),int(f.table(T.SEATS)[q.seat,S.POTION_SLOTS]))
    if stock is None:
        return q
    return LocalStock(q.view,q.stage,q.seat,q.kind,q.family,q.active,q.hist,
                     extra=q.extra,own=q.own,mode=q.mode,group=q.group,factors=stock)


class Residual(nn.Module):
    """Same learned parameters in both seats. Inactive decisions reproduce the parent exactly."""
    def __init__(self):
        super().__init__()
        self.weights=nn.Parameter(torch.zeros(4,WIDTH))
        self.item=nn.Parameter(torch.zeros(4,512))

    def forward(self,part):
        sizes=[q.view.n for q in part]
        slots,item,x=[torch.from_numpy(np.concatenate(xs)) for xs in zip(*(q.factors for q in part),strict=True)]
        k=slots.clamp_max(3)
        raw=(self.weights[k]*x).sum(-1)+(item!=0)*self.item[k,item]
        cap=SPEC["cap"]
        y=(slots<NO_ITEM)*(cap*torch.tanh(raw/cap))
        return y.split(sizes)


class Policy:
    def __init__(self,pi,adapter):
        self.pi,self.adapter=pi,adapter
        self.calls=0

    @torch.no_grad()
    def __call__(self,qs):
        z=self.pi(qs)
        self.calls+=len(qs)
        mods=[i for i,q in enumerate(qs) if isinstance(q,LocalStock)]
        if mods:
            bump=self.adapter([qs[i] for i in mods])
            for i,v in zip(mods,bump,strict=True):
                qs[i].base=z[i].astype(np.float32,copy=True)
                z[i]=qs[i].base+v.numpy()
        return z


def readout(net,steps):
    qs=[s.local for s in steps]
    change=net(qs)
    z=nn.utils.rnn.pad_sequence([torch.from_numpy(q.base)+v for v,q in zip(change,qs,strict=True)],
                                batch_first=True,padding_value=-1.e9)
    actions=torch.tensor([s.index for s in steps])[:,None]
    result=F.log_softmax(z,dim=-1)
    return result.gather(1,actions).flatten(),-(result.exp()*result).sum(-1)


def encode(net):
    return dict(model=fingerprint(net),weights=net.weights.detach().tolist(),item=net.item.detach().tolist())


def decode(obj):
    net=Residual()
    require(set(obj)=={"model","weights","item"},"bad state fields")
    with torch.no_grad():
        for key,p in net.named_parameters():
            x=f32(obj[key])
            require(p.shape==x.shape and torch.isfinite(x).all() and float(x.abs().max())<100.,"bad adjustment")
            p.copy_(x)
    require(fingerprint(net)==obj["model"],"bad residual digest")
    return net.eval().requires_grad_(False)
