"""One shared linear actor for first-act preparations. Public projected input only."""
from dataclasses import dataclass
from act_base import require,digest
from act_model import torch,np,nn
from visible import ACTIONS,vocab_tables,Verb,Kind
from pick_model import factors
from shared_duo import G
from spire.schema import CardSelectSub
from act_prep_spec import WIDTH,BUCKETS,ITEMS,SCOPES,CAP,TEMP

ACTIONS_USED = ("SKIP","PICK","HEAL","MEND","SMITH","CHARACTER_CARD","COLORLESS_CARD",
                "RELIC","POTION","CARD_REMOVAL","PROCEED","UPGRADE","REMOVE")
require(len(ACTIONS_USED)==BUCKETS,"action layout")


@dataclass(slots=True)
class Features:
    group: str
    indices: object
    bins: object
    item: object
    values: object
    reference: object


def room_marker(f,q,vocab):
    if not q.stage or int(f.gvals[G.ACT_INDEX])!=0 or f.gvals[G.BOSSES_WON]:
        return None
    room = vocab.name("enum:RoomType",int(f.gvals[G.ROOM_TYPE]))
    if room=="Boss":
        return None
    if q.kind==Kind.CARD_REWARD:
        return "offer"
    if room in ("RestSite","Shop") and q.kind in (Kind.REST,Kind.SHOP,Kind.CARD_SELECT):
        return "camp" if room=="RestSite" else "shop"
    return None


def project(q,z,room,allowed):
    """Rank inside an eligible menu. Never change which seat, prompt or menu is active."""
    if room not in ("offer","camp","shop") or not q.stage or q.view.n<2:
        return None
    v,n = q.view,q.view.n
    tags,rows = v.cats[-n:],v.nums[-n:]
    take = tags[:,1]
    bins = np.full(n,-1,np.int64)
    items = np.zeros(n,np.int64)
    group = "offer" if room=="offer" else "resources"
    if group not in allowed:
        return None
    if group=="offer":
        part = factors(q)
        if part is None:
            return None
        cids,_ = part
        bins[:] = (take==Verb.PICK_OFFER_CARD).astype(np.int64)
        items[:] = cids
    elif q.kind in (Kind.REST,Kind.SHOP):
        for j,name in enumerate(ACTIONS_USED[2:11],2):
            bins[q.extra[:,ACTIONS.index(name)]>0] = j
        for i,k in enumerate(bins):
            c,h = map(int,tags[i,2:4])
            if k in (5,6) and 1<c<1024:
                items[i] = 1024+c
            elif k==7 and 513<h<1024:
                items[i] = 2048+h-512
            elif k==8 and 1025<c<1536:
                items[i] = 2560+c-1024
    elif q.kind==Kind.CARD_SELECT:
        purpose = CardSelectSub.DECK_UPGRADE if room=="camp" else CardSelectSub.DECK_REMOVAL
        if round(float(v.nums[0,19])*16)!=purpose:
            return None
        eligible = (take==Verb.SELECT_CARD)&(tags[:,2]>1)&(tags[:,2]<1024)
        bins[eligible] = 11 if room=="camp" else 12
        items[eligible] = (3072 if room=="camp" else 4096)+tags[eligible,2]
    else:
        return None
    ix = np.flatnonzero(bins>=0)
    # A score tie between an item use/discard and a reviewed menu action stays untouched.
    if len(ix)<2 or bins[int(z.argmax())]<0 or np.any((bins<0)&(z==z.max())):
        return None
    x = np.zeros((len(ix),WIDTH),np.float32)
    hp = float(v.public[1])/max(float(v.public[2]),.01)
    ally = float(v.public[8])/max(float(v.public[9]),.01)
    c = v.nums[0]
    x[:,:12] = (1.,hp,ally,1.-hp,1.-ally,hp-ally,c[14],c[15],c[16],c[17],len(ix)/10.,
                 np.tanh(float(c[15])))
    if q.kind in (Kind.REST,Kind.SHOP):
        x[:,12:16] = q.extra[ix][:,[29,65,66,67]]
    catalog = vocab_tables()[1]
    for j,i in enumerate(ix):
        cid = int(tags[i,2])
        if 1<cid<1024 and bins[i] in (1,5,6,11,12):
            lv = round(float(rows[i,1])*2.)
            x[j,16:26] = rows[i,[0,1,7,8,9,10,11,12,13,14]]
            x[j,26:38] = catalog.get((cid,lv),catalog.get((cid,0),(0.,)*12))
            x[j,38] = np.tanh(np.count_nonzero(v.cats[1:-n,2]==cid)/2.)
    np.clip(x,-3.,3.,out=x)
    # Center only inside the reviewed group. Initial order is the frozen actor's.
    parent = z[ix].astype(np.float64)
    ref = ((parent-parent.max())/max(1.,float(parent.std()))).astype(np.float32)
    require(np.isfinite(x).all() and np.isfinite(ref).all() and items.max()<ITEMS
            and int(ix[ref.argmax()])==int(z.argmax()),"preparation features or rank")
    return Features(group,ix,bins[ix],items[ix],x,ref)


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.card = nn.Parameter(torch.zeros(ITEMS))
        self.weights = nn.Parameter(torch.zeros(BUCKETS,WIDTH))

    def forward(self,bins,item,x,ref):
        raw = (x*self.weights[bins]).sum(-1)+(item!=0)*self.card[item]
        return (ref+CAP*torch.tanh(raw/CAP))/TEMP

    @torch.no_grad()
    def scores(self,f):
        return self(*(torch.from_numpy(a) for a in (f.bins,f.item,f.values,f.reference))).numpy()

    def pack(self):
        params = {k:p.detach().tolist() for k,p in self.named_parameters()}
        return dict(model=digest(params),params=params)

    @classmethod
    def unpack(cls,d):
        from act_prep_spec import validate_weights
        validate_weights(d)
        m = cls()
        with torch.no_grad():
            for k,p in m.named_parameters():
                p.copy_(torch.tensor(d["params"][k],dtype=p.dtype))
        require(m.pack()==d,"lossy parameter conversion")
        return m.eval().requires_grad_(False)


def revise(z,f,net):
    if f is None:
        return z
    score = net.scores(f)
    winner = int(f.indices[score.argmax()])
    if winner==int(z.argmax()):
        return z
    altered = z.copy()
    changed = np.maximum(1.e-4,score.max()-score)
    altered[f.indices] = np.minimum(np.nextafter(z.max(),z.dtype.type(-np.inf)),z.max()-changed)
    altered[winner] = z.max()
    require(int(altered.argmax())==winner and np.isfinite(altered).all(),"new action outside allowed group")
    return altered


class Prepared:
    def __init__(self,core,actor,key,root):
        self.core,self.root,self.net,self.key = core,root,Update.unpack(actor),key
        self.identity = actor["model"]
        self.room = None
        self.first = True

    def perceive(self,f,q,b,choices,voc):
        if self.first:
            from act_base import headroom
            headroom(self.root)
            self.first = False
        self.room = room_marker(f,q,voc)
        return self.core.perceive(f,q,b,choices,voc)

    def __call__(self,qs):
        z = self.core(qs)[0]
        return [revise(z,project(qs[0],z,self.room,SCOPES[self.key]),self.net)]

    @property
    def calls(self):
        return self.core.calls

    def fixed(self):
        self.core.fixed()
        self.first = True
        require(self.identity==self.net.pack()["model"],"preparation model changed")
