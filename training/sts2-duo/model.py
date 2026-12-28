"""One shared seat-local actor and one separate public-value model."""
import copy
import hashlib
import math

import numpy as np
from project import require
from tokens import DIMS, NUM, PUBLIC, View
import torch
from torch import nn
from torch.nn import functional as F


def runtime():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        require(d % heads == 0, "head width")
        self.h = heads
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d,3*d)
        self.proj = nn.Linear(d,d)
        self.ffn = nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self, x, mask):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b,n,3,self.h,d//self.h)
        q,k,v = qkv.permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        x = x + self.proj(y.transpose(1,2).reshape(b,n,d))
        return x + self.ffn(self.norm2(x))


class Actor(nn.Module):
    def __init__(self, width=128, layers=3, heads=4):
        super().__init__()
        self.register_buffer("offset", torch.tensor(np.cumsum((0,)+DIMS[:-1]), dtype=torch.int32))
        self.emb = nn.Embedding(sum(DIMS), width)
        nn.init.normal_(self.emb.weight, std=.10)
        self.numeric = nn.Linear(NUM, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.normal_(self.score.weight, std=.04/math.sqrt(width))

    def forward(self, cat, num, valid=None):
        # No absolute position embedding, seat ID, global frame size or target address.
        x = self.emb(cat + self.offset).sum(dim=-2) + self.numeric(num)
        mask = None if valid is None else valid[:,None,None,:]
        for block in self.blocks:
            x = block(x, mask)
        return self.score(self.norm(x)).squeeze(-1)


class TeamValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(PUBLIC,128),nn.Tanh(),nn.Linear(128,128),
                                 nn.Tanh(),nn.Linear(128,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias,.5)

    def forward(self, public):
        return self.net(public).squeeze(-1)


def make_actor(cfg):
    return Actor(cfg["width"],cfg["layers"],cfg["heads"])


class CpuPolicy:
    def __init__(self, cfg, state):
        self.net = make_actor(cfg)
        self.net.load_state_dict(state)
        self.net.requires_grad_(False).eval()

    @torch.inference_mode()
    def __call__(self, v: View):
        cat, num = torch.from_numpy(v.cats)[None], torch.from_numpy(v.nums)[None]
        return self.net(cat,num)[0,-v.n:].numpy()


def pack(steps, device):
    # Gather only local legal rows. Padding has no influence on tokens or probabilities.
    count = len(steps)
    max_len = max(len(s.view.cats) for s in steps)
    max_act = max(s.view.n for s in steps)
    cat = np.zeros((count,max_len,len(DIMS)),np.int32)
    num = np.zeros((count,max_len,NUM),np.float32)
    valid = np.zeros((count,max_len),bool)
    indices = np.zeros((count,max_act),np.int64)
    legal = np.zeros_like(indices,dtype=bool)
    for i, s in enumerate(steps):
        v = s.view
        n = len(v.cats)
        cat[i,:n] = v.cats
        num[i,:n] = v.nums
        valid[i,:n] = True
        indices[i,:v.n] = np.arange(n-v.n,n)
        legal[i,:v.n] = True
    arrs = [cat,num,valid,indices,legal,
            np.stack([s.view.public for s in steps]),
            np.array([s.index for s in steps],np.int64),
            np.array([s.logp for s in steps],np.float32)]
    return tuple(torch.from_numpy(x).to(device) for x in arrs)


def policy_terms(actor, batch):
    cat,num,valid,idx,legal,_,chosen,_ = batch
    raw = actor(cat,num,valid).gather(1,idx)
    logits = raw.masked_fill(~legal, -1.e9)
    logp = F.log_softmax(logits,1)
    ent = -(logp.exp()*logp).sum(1)
    return logp.gather(1,chosen[:,None]).squeeze(1), ent, logits


def tensor_count(net):
    return sum(p.numel() for p in net.parameters())
