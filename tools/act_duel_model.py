"""Seat-local, zero-output residual for a publicly identified Act 1 room."""
from act_base import require
from act_duel import PPO,CONTEXT,MONSTERS,WIDTH,DIMS,model_id,initial
from act_model import inputs,NAMES,torch,np,nn,fingerprint
from shared_duo import G
from tokens import FOE,HAND

EXTRA = ("at_risk guard_risk weak_risk attack_risk threat_guard threat_weak thin_guard thin_attack "
         "ally_guard ally_attack hand_guard hand_damage crowded_hand draw_low conditional_kill active_target "
         "attack_max target_fraction multi_wound focus_known focus_threat free_draw setup_open early_damage "
         "thorns_guard exposed_hits hand_surplus energy_left hand_short attack_short guard_short missing_hp").split()
assert len(EXTRA)+len(NAMES)==WIDTH
ROLE = [NAMES.index(x) for x in CONTEXT]
MASK = [NAMES.index(x) for x in "poison_enemy_hp hp wounded focus smaller smallest ratio overflow "
        "within_printed close_printed focus_intent finish_intent".split()]


def scope(f,q,voc):
    if not q.stage and int(f.gvals[G.ACT_INDEX])==0:
        room = voc.name("enum:RoomType",int(f.gvals[G.ROOM_TYPE]))
        if room in ("Elite","Boss"):
            return room


def visible_hp(public):
    return None if public[20]<0 or public[17]<0 else round(float(public[17])*120)


def features(q):
    """Read only the acting seat's public vector, hand, visible opponents and candidate matrix."""
    base = inputs(q)
    if base is None:
        return None
    ids,x = base
    play = ids>1
    v,n = q.view,len(ids)
    rows = v.cats[-n:]
    field = v.cats[:,0]
    foes = v.cats[field==FOE,3]
    target = np.where(play & (rows[:,4]==3),rows[:,3],0).astype(np.int64)
    require(((foes>=2)&(foes<MONSTERS)).all() and (target<MONSTERS).all() and
            ((target==0)|(target>=2)).all(),"unexpected enemy vocabulary")
    mix = np.bincount(foes,minlength=MONSTERS).astype(np.float32)/max(1,len(foes))
    e,y,p = q.extra[-n:],v.nums[-n:],v.public
    atk,skill,power,guard,hit,shield,_,weak,draw,hits,area,_ = e[:,:12].T
    hp,h,block,incoming,missing,energy,_,hand,turn,_ = e[0,12:22]
    gap = max(0.,float(missing*12))
    life = max(1.,float(h*40))
    danger = min(2.,gap/life)
    fragile = max(0.,1.-life/32)
    ally = max(0.,1.-p[8]/max(.01,p[9]))
    hand_text = q.extra[field==HAND,:12]
    hguard = float(hand_text[:,5].sum())
    hhit = float((hand_text[:,4]*np.maximum(1.,hand_text[:,9]*3)).sum())
    threat = min(2.,gap/12.)
    demand = max(0.,gap/8.-hguard)
    cost = np.maximum(y[:,0]*4.,0.)
    left = energy*3.-cost
    dmg = hit*np.maximum(1.,3*hits)
    aim = target>0
    known = (y[:,8]>=0)&aim
    remaining = np.maximum(0.,y[:,8]*60)+np.maximum(0.,y[:,10]*30)
    potential = known*(hhit*10.+.01>=remaining)*(hhit>.01)
    focus = known*np.maximum(0.,1.-np.maximum(y[:,8],0.)/np.maximum(.01,y[:,9]))
    move = np.maximum(0.,y[:,14])*aim
    thorns = e[:,-4]
    burden = max(0.,hand*7.-3*energy)/5
    short = max(0.,3*energy-hand*7.)/3.
    if visible_hp(p) is None:
        # The inherited parent is unchanged. Never interpret masked HP as a finisher here.
        x[:,MASK] = 0.
    more = (play*danger,guard*danger,weak*danger,atk*danger,shield*threat,weak*threat,shield*fragile,
            dmg*fragile,guard*ally,atk*ally,atk*hguard,guard*hhit,draw*hand,draw*fragile,
            potential*atk,aim*move,dmg*known*y[:,9],focus,focus*max(0,len(foes)-1),focus*atk,focus*move,
            draw*(cost<.01),power/(1+turn),dmg/(1+turn),guard*thorns,dmg*threat*hits,
            draw*burden,play*left,draw*short,dmg*demand,shield*demand,play*(visible_hp(p) is None))
    additional = np.column_stack(more).astype(np.float32)
    additional[~play] = 0.
    np.clip(additional,-3.,3.,out=additional)
    x = np.concatenate((x,additional),axis=1)
    require(x.shape==(n,WIDTH) and np.isfinite(x).all(),"invalid context")
    return ids,target,x,mix


class Delta(nn.Module):
    def __init__(self,values=None):
        super().__init__()
        weights = initial() if values is None else values
        model_id(weights)
        for k in DIMS:
            self.register_parameter(k,nn.Parameter(torch.tensor(weights[k],dtype=torch.float32)))
        require(fingerprint(self)==weights["model"],"unexpected numerical load")

    def pack(self):
        return dict(model=fingerprint(self),**{k:v.detach().tolist() for k,v in self.named_parameters()})

    def forward(self,ids,target,x,mix):
        w = (mix@self.role).unsqueeze(-2)
        style = (x[...,ROLE]*w).sum(-1)
        value = self.card[ids]+(target>1)*self.foe[target]+(x*self.linear).sum(-1)+style
        value = value+(torch.tanh(x@self.projection)*self.readout).sum(-1)
        return (ids>1)*PPO["cap"]*torch.tanh(value/PPO["cap"])

    @torch.no_grad()
    def scores(self,z,part):
        adjust = self(*(torch.from_numpy(v) for v in part)).numpy()
        out = np.asarray(z+PPO["temperature"]*adjust,dtype=np.float32)
        require(out.shape==z.shape and np.isfinite(out).all() and
                np.array_equal(out[part[0]==0],z[part[0]==0]),"non-play or illegal score change")
        return out


def freeze(values):
    return Delta(values).eval().requires_grad_(False)


class Agent:
    """Deployment only. The monitor sees decisions after projection and never supplies input."""
    def __init__(self,parent,heads,capture=False):
        self.parent = parent
        self.heads = {room:freeze(x) for room,x in heads.items()}
        self.identities = {k:x["model"] for k,x in heads.items()}
        self.capture = capture
        self.records = []
        self.pending = None
        self.fixed()

    @property
    def calls(self):
        return self.parent.calls

    def perceive(self,f,q,binding,choices,voc):
        require(self.pending is None,"unfinished request")
        self.room = scope(f,q,voc)
        self.pending = self.parent.perceive(f,q,binding,choices,voc)
        if self.capture:
            step = int(f.step_id)
            if not step:
                self.records.append([])
            if self.room:
                p = self.pending.view.public
                self.records[-1].append([step,self.room,int(f.gvals[G.COMBAT_ROUND]),visible_hp(p)])
        return self.pending

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"wrong seat or batch")
        self.pending = None
        z = self.parent(qs)[0]
        if self.room not in self.heads:
            return [z]
        info = features(qs[0])
        return [z] if info is None else [self.heads[self.room].scores(z,info)]

    def fixed(self):
        self.parent.fixed()
        require(self.pending is None and set(self.heads)<={"Elite","Boss"} and
                all(fingerprint(v)==self.identities[k] and not v.training and
                    not any(p.requires_grad for p in v.parameters()) for k,v in self.heads.items()),
                "changed inference head")
