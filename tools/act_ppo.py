"""Small-batch on-policy PPO for one residual. Numeric, restartable state, no serialized code."""
from copy import deepcopy
from act_base import require
from act_credit import Baseline
from act_model import SCALE, WIDTH, CombatDelta, np, torch, nn, fingerprint
from torch.nn import functional as F

PARAM = dict(lr=0.014,lr_card=0.085,passes=5,clip=.20,high=.24,kl=.025,grad=.7,
             entropy=.001,ema=.58,beta1=.9,beta2=.999,eps=1.e-5)


def matrices(actions):
    n = len(actions)
    width = max(len(a.ids) for a in actions)
    ids = np.zeros((n,width),np.int64)
    x = np.zeros((n,width,WIDTH),np.float32)
    base = np.full((n,width),-1.e9,np.float32)
    old = np.full((n,width),-1.e9,np.float32)
    index = np.zeros((n,1),np.int64)
    mask = np.zeros((n,width),bool)
    for i,a in enumerate(actions):
        size = len(a.ids)
        require(0<=a.chosen<size and size>1,"illegal training action")
        ids[i,:size] = a.ids
        x[i,:size] = a.x
        base[i,:size] = a.parent
        old[i,:size] = a.old
        index[i,0] = a.chosen
        mask[i,:size] = True
    return tuple(map(torch.from_numpy,(ids,x,base,old,index,mask)))


class Adam:
    """Two tensors only. Store moments as numbers in the same order as named parameters."""
    def __init__(self,net):
        self.steps = 0
        self.net = net
        self.moments = {k:(torch.zeros_like(v),torch.zeros_like(v)) for k,v in net.named_parameters()}

    def pack(self):
        return dict(steps=self.steps,moments={k:[x.tolist() for x in vv] for k,vv in self.moments.items()})

    def restore(self,d):
        self.steps = d["steps"]
        require(type(self.steps) is int and self.steps>=0,"bad optimizer count")
        for k,vv in self.moments.items():
            for a,b in zip(vv,d["moments"][k],strict=True):
                x = torch.tensor(b,dtype=a.dtype)
                require(x.shape==a.shape and torch.isfinite(x).all(),"bad optimizer state")
                a.copy_(x)
        require(self.pack()==d,"optimizer mismatch")

    @torch.no_grad()
    def step(self):
        self.steps += 1
        u,v = PARAM["beta1"],PARAM["beta2"]
        g = nn.utils.clip_grad_norm_(self.net.parameters(),PARAM["grad"],error_if_nonfinite=True)
        for k,p in self.net.named_parameters():
            a,b = self.moments[k]
            a.mul_(u).add_(p.grad,alpha=1-u)
            b.mul_(v).addcmul_(p.grad,p.grad,value=1-v)
            lr = PARAM["lr_card"] if k=="card" else PARAM["lr"]
            p.addcdiv_(a/(1-u**self.steps),(b/(1-v**self.steps)).sqrt().add_(PARAM["eps"]),value=-lr)
        return float(g)


class Learner:
    def __init__(self,initial=None):
        self.net = CombatDelta() if initial is None else CombatDelta.unpack(initial).requires_grad_(True)
        self.net.train()
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.critic = Baseline()
        self.optimizer = Adam(self.net)
        self.epoch = 0

    def pack(self):
        return dict(epoch=self.epoch,net=self.net.pack(),ema=self.ema.pack(),
                    optimizer=self.optimizer.pack(),critic=self.critic.pack())

    def restore(self,d):
        self.epoch = d["epoch"]
        for m,k in ((self.net,"net"),(self.ema,"ema")):
            m.load_state_dict(CombatDelta.unpack(d[k]).state_dict())
        self.optimizer.restore(d["optimizer"])
        self.critic.restore(d["critic"])
        require(self.pack()==d,"checkpoint changed")

    def update(self,games):
        before = fingerprint(self.net)
        actions,adv,meta = self.critic.advantages(games)
        ids,x,base,old,index,mask = matrices(actions)
        adv = torch.from_numpy(adv)
        ref = F.log_softmax(old,dim=-1)
        target = ref.gather(1,index).flatten()
        def logits():
            z = (base+SCALE*self.net(ids,x))/SCALE
            return z.masked_fill(~mask,-1.e9)
        def measure(logp):
            return float((ref.exp()*(ref-logp.detach())).sum(-1).mean())
        with torch.no_grad():
            error = float((logits()-old).abs().max())
            require(error<5.e-5,"unexpected frozen behavior drift")
        grad,clip,div = [],[],[]
        for _ in range(PARAM["passes"]):
            logp = F.log_softmax(logits(),dim=-1)
            if measure(logp)>PARAM["kl"]:
                break
            ratio = (logp.gather(1,index).flatten()-target).clamp(-10,10).exp()
            upper = ratio.clamp(1.-PARAM["clip"],1.+PARAM["high"])
            entropy = -(logp.exp()*logp).sum(-1).mean()
            loss = -torch.minimum(ratio*adv,upper*adv).mean()-PARAM["entropy"]*entropy
            self.net.zero_grad(set_to_none=True)
            loss.backward()
            grad.append(self.optimizer.step())
            clip.append(float((ratio!=upper).float().mean()))
            with torch.no_grad():
                div.append(measure(F.log_softmax(logits(),dim=-1)))
        require(grad and max(grad)>0 and all(np.isfinite(div)),"no valid update")
        with torch.no_grad():
            for current,average in zip(self.net.parameters(),self.ema.parameters(),strict=True):
                average.lerp_(current,1.-PARAM["ema"])
            delta = self.net(ids,x)
            meta.update(mean_change=float(delta[mask].abs().mean()),
                        saturation=float((delta[mask].abs()>8.5).float().mean()))
        self.epoch += 1
        after = fingerprint(self.net)
        require(before!=after and not torch.cuda.is_initialized(),"no gradient change or GPU use")
        return dict(epoch=self.epoch,first=before,last=after,ema=fingerprint(self.ema),updates=len(grad),
                    grad=max(grad),kl=div[-1],clip=clip[-1],max_error=error,actions=len(actions),**meta)
