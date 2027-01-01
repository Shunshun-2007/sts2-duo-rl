"""Single-CPU on-policy clipped updates with a separate critic and numeric restart state."""
from copy import deepcopy
from dataclasses import dataclass
from torch.nn import functional as F
from act_base import require
from act_duel import PPO,WIDTH,MONSTERS
from act_duel_model import Delta,torch,np,nn,fingerprint
from act_duel_credit import Critic
from act_ppo import Adam as NumericMoments


@dataclass(slots=True)
class Sample:
    part: tuple
    base: object
    old: object
    chosen: int


def matrices(samples):
    n,width = len(samples),max(len(a.base) for a in samples)
    ids = np.zeros((n,width),np.int64)
    targets = np.zeros_like(ids)
    x = np.zeros((n,width,WIDTH),np.float32)
    mixes = np.zeros((n,MONSTERS),np.float32)
    parent = np.full((n,width),-1.e9,np.float32)
    old = parent.copy()
    index = np.zeros((n,1),np.int64)
    mask = np.zeros((n,width),bool)
    for i,a in enumerate(samples):
        m = len(a.base)
        require(m>1 and 0<=a.chosen<m and len(a.old)==m,"bad legal set")
        ids[i,:m],targets[i,:m],x[i,:m],mixes[i] = a.part
        parent[i,:m],old[i,:m] = a.base,a.old
        index[i,0] = a.chosen
        mask[i,:m] = True
    return tuple(map(torch.from_numpy,(ids,targets,x,mixes,parent,old,index,mask)))


class Adam(NumericMoments):
    @torch.no_grad()
    def step(self):
        self.steps += 1
        u,v = PPO["beta1"],PPO["beta2"]
        g = nn.utils.clip_grad_norm_(self.net.parameters(),PPO["grad"],error_if_nonfinite=True)
        for k,p in self.net.named_parameters():
            a,b = self.moments[k]
            a.mul_(u).add_(p.grad,alpha=1-u)
            b.mul_(v).addcmul_(p.grad,p.grad,value=1-v)
            rate = PPO["lr" if k=="linear" else k]
            p.addcdiv_(a/(1-u**self.steps),(b/(1-v**self.steps)).sqrt().add_(PPO["eps"]),value=-rate)
        return float(g)


class Learner:
    def __init__(self):
        self.net = Delta()
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.critic = Critic()
        self.optimizer = Adam(self.net)
        self.epoch = 0

    def pack(self):
        return dict(epoch=self.epoch,net=self.net.pack(),ema=self.ema.pack(),
                    critic=self.critic.pack(),optimizer=self.optimizer.pack())

    def restore(self,d):
        self.epoch = d["epoch"]
        for actor,k in ((self.net,"net"),(self.ema,"ema")):
            actor.load_state_dict(Delta(d[k]).state_dict())
        self.optimizer.restore(d["optimizer"])
        self.critic.restore(d["critic"])
        require(self.pack()==d and type(self.epoch) is int and
                self.epoch<=self.optimizer.steps<=PPO["passes"]*self.epoch,"bad training restart")

    def update(self,batch):
        actions,adv,info = self.critic.advantages(batch)
        return self.optimize(actions,adv,info)

    def optimize(self,actions,adv,info):
        before = fingerprint(self.net)
        ids,target,x,mix,parent,old,index,mask = matrices(actions)
        adv = torch.from_numpy(adv)
        temp = PPO["temperature"]
        reference = F.log_softmax(old,dim=-1)
        behavior = reference.gather(1,index).flatten()
        probability = reference.exp()
        def logits():
            delta = self.net(ids,target,x,mix)
            return ((parent+temp*delta)/temp).masked_fill(~mask,-1.e9)
        def kl(current):
            return float((probability*(reference-current.detach())).sum(-1).mean())
        with torch.no_grad():
            drift = float((logits()-old).abs().max())
            require(drift<5.e-5,"behavior does not match this on-policy snapshot")
        grads = []
        for _ in range(PPO["passes"]):
            logp = F.log_softmax(logits(),dim=-1)
            if kl(logp)>PPO["kl"]:
                break
            ratio = (logp.gather(1,index).flatten()-behavior).clamp(-10.,10.).exp()
            clipped = ratio.clamp(1.-PPO["clip"],1.+PPO["high"])
            clip = float((ratio!=clipped).float().mean())
            entropy = -(logp.exp()*logp).sum(-1).mean()
            loss = -torch.minimum(ratio*adv,clipped*adv).mean()-PPO["entropy"]*entropy
            self.net.zero_grad(set_to_none=True)
            loss.backward()
            grads.append(self.optimizer.step())
        require(grads and max(grads)>0,"no PPO update")
        with torch.no_grad():
            for current,mean in zip(self.net.parameters(),self.ema.parameters(),strict=True):
                mean.lerp_(current,1.-PPO["ema"])
            saturation = float((self.net(ids,target,x,mix)[ids>1].abs()>.95*PPO["cap"]).float().mean())
            divergence = kl(F.log_softmax(logits(),dim=-1))
        self.epoch += 1
        last = fingerprint(self.net)
        require(before!=last and not torch.cuda.is_initialized(),"no weight change or unexpected device")
        return dict(epoch=self.epoch,first=before,last=last,ema=fingerprint(self.ema),updates=len(grads),
                    grad=max(grads),clip=clip,kl=divergence,max_error=drift,actions=len(actions),
                    entropy=float((-(probability*reference).sum(-1)).mean()),saturation=saturation,**info)
