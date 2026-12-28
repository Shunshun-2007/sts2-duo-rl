"""Frozen Transformer plus three small shared action scorers. No game state access."""
from base import (PLAN,S,PRIOR,FAMILIES,require,check_prior,sha)
from streams import HDIM
from policy import torch,nn,runtime,fingerprint,load_weights
from tokens import NUM
import numpy as np

INPUT = 128 + NUM*2 + HDIM


def frozen():
    check_prior()
    model,meta = load_weights(PRIOR,PLAN["prior_interface"])
    require(meta["actor_sha256"]==PLAN["prior_actor"] and meta["ema"] and
            meta["epoch"]==16 and meta["config"]["name"]==PLAN["prior"],"wrong actor")
    fixed(model)
    return model


def fixed(p):
    require(not p.net.training and
            all(not x.requires_grad and x.grad is None for x in p.net.parameters()) and
            fingerprint(p.net)==PLAN["prior_actor"],"frozen actor changed")


class Adapter(nn.Module):
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.heads = nn.ModuleList()
            for _ in FAMILIES:
                # Zero final weights: the initial distribution equals the frozen prior
                # plus (if enabled) the existing, fixed generic revisit coefficient.
                out = nn.Linear(S["width"],1)
                nn.init.zeros_(out.weight)
                nn.init.zeros_(out.bias)
                self.heads.append(nn.Sequential(nn.Linear(INPUT,S["width"]),nn.Tanh(),out))

    def forward(self,f,x):
        return self.heads[f](x).squeeze(-1)


def sample_features(v,h,history):
    # Local encoder already contextualizes the option with the deck and all
    # visible alternatives. Add explicit numerical card / map features.
    x = np.empty((v.n,INPUT),np.float32)
    x[:,:128] = h
    x[:,128:128+NUM] = 3*v.nums[-v.n:]
    x[:,128+NUM:128+2*NUM] = v.nums[0]
    x[:,-HDIM:] = np.tanh(history) if history is not None else 0.
    return x


class Policy:
    """Exactly one frozen forward for every decision. Same heads for either seat."""
    def __init__(self,p,head,variant):
        self.prior,self.head = p,head
        self.variant = variant
        require(variant in ("full","none","no_history","count_only","no_gate",
                            "no_pick","no_route"),"unsupported inference condition")
        self.count = variant not in ("none","no_history")
        self.rich = self.count and variant!="count_only"
        self.enabled = tuple(variant!="no_"+k and head is not None for k in FAMILIES)
        self.calls = 0

    @torch.no_grad()
    def __call__(self,qs):
        output = []
        tape = []
        if any(q.family>=0 for q in qs):
            # Read the frozen normalized tokens from *the same* batched forward.
            # No extra rollout and no second pass through the encoder.
            handle = self.prior.net.norm.register_forward_hook(
                lambda module,args,h:tape.append(h.detach().numpy()))
            try:
                raw = self.prior(qs)
            finally:
                handle.remove()
            require(len(tape)==1,"one encoder call")
        else:
            raw = self.prior(qs)
        for j,(q,z) in enumerate(zip(qs,raw,strict=True)):
            self.calls+=1
            if q.stage!=1:
                require(q.family==-1 and q.hist is None,"combat contamination")
                output.append(z)
                continue
            a = z + np.float32(PLAN["revisit_weight"])*q.hist[:,0] if self.count else z
            f = q.family
            if f>=0:
                v = q.view
                end = len(v.cats)
                h = tape[0][j,end-v.n:end]
                x = sample_features(v,h,q.hist if self.rich else None)
                q.cached = x,a.copy(),q.active
                q.frozen = a.astype(np.float64)
                if self.enabled[f]:
                    delta = self.head(f,torch.from_numpy(x)).numpy()
                    a = a+q.active*delta
            output.append(a)
        return output


def save_ema(path,net,metadata):
    obj = dict(**metadata,fingerprint=fingerprint(net),schema="credit-ema/1")
    tmp = path.with_suffix(".writing")
    torch.save(dict(**obj,state=net.state_dict()),tmp)
    tmp.replace(path)
    return {**obj,"sha256":sha(path)}


def read_ema(path,interface,arm,rep):
    obj = torch.load(path,map_location="cpu",weights_only=True)
    require(obj["schema"]=="credit-ema/1" and obj["interface"]==interface and
            obj["arm"]==arm and obj["rep"]==rep and obj["prior"]==PLAN["prior_actor"] and
            obj["epoch"]==S["epochs"],"EMA identity")
    head = Adapter(rep)
    head.load_state_dict(obj["state"])
    require(obj["fingerprint"]==fingerprint(head),"EMA corrupted")
    return head.eval().requires_grad_(False)
