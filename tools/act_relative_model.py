"""Separate the total odds of playing from the ordering of playable cards at the sampling temperature."""
from copy import deepcopy
from torch.nn import functional as F

from act_base import require
from act_duel import PPO
from act_duel_model import Delta,Agent,ROLE,EXTRA,torch,np,fingerprint
from act_model import NAMES
from act_duel_credit import Critic
from act_duel_opt import Adam,Learner,matrices

# Each of these pre-existing columns is identical for all plays of the acting seat at a given prompt.
# Partition the original linear weights instead of adding parameters or obtaining any new information.
GATE_KEYS = ("play","low_hp","early","late","ally_low","ally_down","at_risk","missing_hp")
GATE = [(NAMES+EXTRA).index(k) for k in GATE_KEYS]
RANK = [j for j in range(len(NAMES)+len(EXTRA)) if j not in GATE]


class SplitDelta(Delta):
    def components(self,ids,target,x,mix):
        mask = ids>1
        n = mask.sum(-1,keepdim=True)
        require(bool((n>0).all()),"no eligible play")
        # Eight independent linear coefficients determine the log odds shift between play and non-play.
        gate = ((x[...,GATE]*self.linear[GATE]).sum(-1)*mask).sum(-1,keepdim=True)/n
        # Nonlinear context still sees all original inputs. Its weights affect relative ranking only.
        w = (mix@self.role).unsqueeze(-2)
        raw = (self.card[ids]+(target>1)*self.foe[target]+(x[...,RANK]*self.linear[RANK]).sum(-1)
               +(x[...,ROLE]*w).sum(-1)+(torch.tanh(x@self.projection)*self.readout).sum(-1))
        relative = (raw-(raw*mask).sum(-1,keepdim=True)/n)*mask
        cap = PPO["cap"]
        return cap*torch.tanh(gate/cap),cap*torch.tanh(relative/cap)

    def forward(self,ids,target,x,mix,base):
        gate,rank = self.components(ids,target,x,mix)
        # At T = PPO.temperature, the play log-sum-exp rises by exactly gate, independent of rank.
        p = (base/PPO["temperature"]).masked_fill(ids<=1,-torch.inf)
        correction = torch.logsumexp(p+rank,dim=-1,keepdim=True)-torch.logsumexp(p,dim=-1,keepdim=True)
        return (ids>1)*(gate+rank-correction)

    @torch.no_grad()
    def scores(self,z,part):
        shift = self(*(torch.from_numpy(v) for v in part),torch.from_numpy(z)).numpy()
        y = np.asarray(z+PPO["temperature"]*shift,dtype=np.float32)
        require(y.shape==z.shape and np.isfinite(y).all() and np.array_equal(y[part[0]==0],z[part[0]==0]),
                "invalid relative scores")
        return y


class Combined(Agent):
    """Instantiate selected frozen heads by room. Only the formula may differ between paired policies."""
    def __init__(self,parent,heads,relative,capture=True):
        self.parent = parent
        require(set(relative)<=set(heads),"missing factorized weights")
        self.heads = {k:(SplitDelta if k in relative else Delta)(v).eval().requires_grad_(False)
                      for k,v in heads.items()}
        self.identities = {k:v["model"] for k,v in heads.items()}
        self.capture = capture
        self.records = []
        self.pending = None
        self.fixed()


class SplitLearner(Learner):
    def __init__(self):
        self.net = SplitDelta()
        self.ema = deepcopy(self.net).eval().requires_grad_(False)
        self.critic = Critic()
        self.optimizer = Adam(self.net)
        self.epoch = 0

    def optimize(self,actions,adv,info):
        """The original PPO schedule with a base-aware forward and rank-only saturation statistic."""
        before = fingerprint(self.net)
        ids,target,x,mix,parent,old,index,mask = matrices(actions)
        adv = torch.from_numpy(adv)
        temp = PPO["temperature"]
        reference = F.log_softmax(old,dim=-1)
        behavior = reference.gather(1,index).flatten()
        probability = reference.exp()
        def logits():
            delta = self.net(ids,target,x,mix,parent)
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
            for current,average in zip(self.net.parameters(),self.ema.parameters(),strict=True):
                average.lerp_(current,1.-PPO["ema"])
            gate,rank = self.net.components(ids,target,x,mix)
            saturation = float((rank[ids>1].abs()>.95*PPO["cap"]).float().mean())
            divergence = kl(F.log_softmax(logits(),dim=-1))
        self.epoch += 1
        last = fingerprint(self.net)
        require(before!=last and not torch.cuda.is_initialized(),"no weight change or unexpected device")
        return dict(epoch=self.epoch,first=before,last=last,ema=fingerprint(self.ema),updates=len(grads),
                    grad=max(grads),clip=clip,kl=divergence,max_error=drift,actions=len(actions),
                    entropy=float((-(probability*reference).sum(-1)).mean()),saturation=saturation,**info)
