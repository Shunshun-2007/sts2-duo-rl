"""One shared encoder. Two linear heads distinguish combat decisions and menus."""
from boot import require, sha, HERE, digest
import numpy as np
from tokens import DIMS, NUM
from menu import MENU_FLAG
from model import (Actor, TeamValue, torch, nn, tensor_count, fingerprint, runtime,
                   pack, policy_terms)
from learner import load_actor


class DuoActor(Actor):
    def __init__(self,cfg):
        super().__init__(cfg["width"],cfg["layers"],cfg["heads"])
        self.menu_score=nn.Linear(cfg["width"],1,bias=False)
        nn.init.normal_(self.menu_score.weight,std=.04/np.sqrt(cfg["width"]))

    def forward(self,cat,num,valid=None):
        x=self.emb(cat+self.offset).sum(dim=-2)+self.numeric(num)
        mask=None if valid is None else valid[:,None,None,:]
        for block in self.blocks:
            x=block(x,mask)
        h=self.norm(x)
        # A visible state flag chooses the head. Both seats always use the same weights.
        return torch.where(num[:,0,MENU_FLAG,None]>0.5,
                           self.menu_score(h).squeeze(-1),self.score(h).squeeze(-1))


def initialize(config):
    torch.manual_seed(config["init"])
    net=DuoActor(config)
    if config["prior"] is not None:
        path=HERE/"runs"/("pilot-"+str(config["prior"]))/"final-ema.pt"
        require(sha(path)==config["prior_sha"],"unexpected source checkpoint")
        old,meta=load_actor(path)
        require(meta["ema"] and meta["cfg"]["init"]==config["prior"],"prior identity")
        missing,extra=net.load_state_dict(old.net.state_dict(),strict=False)
        require(missing==["menu_score.weight"] and not extra,"invalid transfer")
    return net


class Batched:
    """The network sees the local tensors only. No observations shared along the batch axis."""
    def __init__(self,cfg,state):
        self.net=DuoActor(cfg)
        self.net.load_state_dict(state)
        self.net.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,queries):
        n=len(queries)
        if n==1:
            v=queries[0].view
            return [self.net(torch.from_numpy(v.cats)[None],torch.from_numpy(v.nums)[None])[0,-v.n:].numpy()]
        maxlen=max(len(q.view.cats) for q in queries)
        cat=np.zeros((n,maxlen,len(DIMS)),np.int32)
        num=np.zeros((n,maxlen,NUM),np.float32)
        mask=np.zeros((n,maxlen),bool)
        slices=[]
        for i,q in enumerate(queries):
            v=q.view
            length=len(v.cats)
            cat[i,:length]=v.cats
            num[i,:length]=v.nums
            mask[i,:length]=True
            slices.append(slice(length-v.n,length))
        scores=self.net(torch.from_numpy(cat),torch.from_numpy(num),
                        torch.from_numpy(mask)).numpy()
        return [scores[i,s] for i,s in enumerate(slices)]


class Splice:
    """Only for an experimental *ablation*: freeze the macro policy of both seats.
    Never choose a policy using logits, eligibility, or future outcomes."""
    def __init__(self,battle,menu,only=None):
        self.battle=battle
        self.menu=menu
        self.only=only

    def __call__(self,queries):
        output=[None]*len(queries)
        for is_menu,policy in ((False,self.battle),(True,self.menu)):
            idx=[i for i,q in enumerate(queries) if
                 (q.stage==1 and (self.only is None or q.kind in self.only))==is_menu]
            if idx:
                for i,row in zip(idx,policy([queries[i] for i in idx]),strict=True):
                    output[i]=row
        return output


def load_weights(path,contract):
    obj=torch.load(path,map_location="cpu",weights_only=True)
    require(obj["schema"]=="duo-two-actor/1" and obj["interface"]==contract,"actor contract mismatch")
    p=Batched(obj["config"],obj.pop("state_dict"))
    require(fingerprint(p.net)==obj["actor_sha256"],"actor integrity")
    return p,obj
