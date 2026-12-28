"""Synchronous on-policy PPO over accepted team events, including forced value-only events."""
import copy
import math
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from project import require, interface, digest
from duo_math import team_gae
from model import (torch, nn, make_actor, TeamValue, CpuPolicy, fingerprint, tensor_count, pack,
                   policy_terms)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def subset(data, ix):
    return tuple(x.index_select(0,ix) for x in data)


class PPO:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.epoch = 0
        self.episodes = 0
        self.accepted = 0
        self.eligible = 0
        self.seed = cfg["init"]
        self.rng = np.random.default_rng(self.seed+577)
        torch.manual_seed(self.seed)
        self.actor = make_actor(cfg).to(device)
        self.critic = TeamValue().to(device)
        self.ema = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW([{"params":self.actor.parameters(), "lr":cfg["lr"]},
                                     {"params":self.critic.parameters(),"lr":cfg["critic_lr"]}],
                                    weight_decay=cfg["weight_decay"],eps=1.e-5,foreach=False)
        self.cpu = CpuPolicy(cfg,self.actor.state_dict())
        self.counts = dict(actor=tensor_count(self.actor),critic=tensor_count(self.critic))
        self.updates = 0

    def deploy(self, ema=False):
        model = self.ema if ema else self.actor
        self.cpu.net.load_state_dict(model.state_dict())
        return self.cpu

    def _targets(self, episodes, batch):
        cfg = self.cfg
        with torch.no_grad():
            v = self.critic(batch[5])
        old = v.cpu().tolist()
        adv, ret, i = [], [], 0
        for e in episodes:
            n = len(e.steps)
            require(n == sum(e.row["seats"]) > 0 and e.row["result"] in ("first_win","team_death"),
                    "incomplete trajectory")
            # One short-task terminal reward. No repetition at a seat switch or a death.
            reward = float(e.row["result"] == "first_win")
            a,y = team_gae([0.]*(n-1)+[reward], old[i:i+n], ["combat"]*n,
                           gamma=1.,battle=cfg["gae_lambda"])
            adv.extend(a)
            ret.extend(y)
            i += n
        require(i == len(old), "event accounting")
        eligible = batch[4].sum(1)>1
        a, y = [torch.tensor(x, dtype=torch.float32, device=self.device) for x in (adv,ret)]
        with torch.no_grad():
            m = a[eligible].mean()
            s = a[eligible].std(unbiased=False)
            normalized = ((a - m) / (s+1.e-8)).masked_fill(~eligible,0.)
            ev = 1 - (y-v).var(unbiased=False)/y.var(unbiased=False).clamp_min(1.e-8)
        return y, normalized, eligible, torch.stack([m,s,ev])

    def update(self, episodes):
        cfg = self.cfg
        steps = [s for ep in episodes for s in ep.steps]
        n = len(steps)
        nfree = sum(s.view.n>1 for s in steps)
        require(nfree > 1 and all(ep.row["method"] == "sample" for ep in episodes),
                "PPO requires sampled choices")
        tic = clock()
        batch = pack(steps,self.device)
        y,adv,eligible,info = self._targets(episodes,batch)
        micro = cfg["microbatch"]
        # Compare CPU behavior likelihoods to the same weights on a padded learner batch.
        with torch.no_grad():
            probes = torch.arange(min(micro,n), device=self.device)
            observed = policy_terms(self.actor,subset(batch,probes))[0]
            err = float((observed - batch[-1][:len(probes)]).abs().max().item())
            require(err < 2.e-4, f"wrong behavior logp {err}")
        packed = clock() - tic
        accum = torch.zeros(9, device=self.device, dtype=torch.float64)
        n_steps = 0
        for k in range(cfg["ppo_epochs"]):
            # Balance the last minibatch. A singleton tail must not get a full optimizer step.
            blocks = np.array_split(self.rng.permutation(n),max(1,round(n/cfg["minibatch"])))
            for chunk in blocks:
                ix = torch.from_numpy(chunk).to(self.device)
                count = sum(steps[int(i)].view.n > 1 for i in chunk)
                denom = max(count,1)
                self.opt.zero_grad(set_to_none=True)
                for take in ix.split(micro):
                    b = subset(batch,take)
                    local_a = adv.index_select(0,take)
                    free = eligible.index_select(0,take).float()
                    logp, ent, _ = policy_terms(self.actor,b)
                    ratio_log = logp - b[7]
                    ratio = torch.exp(ratio_log.clamp(-10.,10.))
                    bound = ratio.clamp(1-cfg["clip"],1+cfg["clip"])
                    pg = torch.minimum(ratio*local_a,bound*local_a)
                    newval = self.critic(b[5])
                    sq = (y.index_select(0,take)-newval).square()
                    loss = (-(pg + cfg["entropy"]*ent)*free).sum()/denom
                    loss = loss + .5 * cfg["vf_coef"] * sq.sum()/len(chunk)
                    loss.backward()
                    with torch.no_grad():
                        kl = (ratio-1.0)-ratio_log
                        accum[:6] += torch.stack([(pg*free).sum(),(sq*.5).sum(),(ent*free).sum(),
                                                  (kl*free).sum(), ((ratio!=bound)*free).sum(),
                                                  (ent/torch.log(b[4].sum(1).clamp_min(2).float())*free).sum()])
                an = nn.utils.clip_grad_norm_(self.actor.parameters(),cfg["grad_norm"],error_if_nonfinite=True)
                cn = nn.utils.clip_grad_norm_(self.critic.parameters(),cfg["grad_norm"],error_if_nonfinite=True)
                self.opt.step()
                with torch.no_grad():
                    for ew,w in zip(self.ema.parameters(),self.actor.parameters(),strict=True):
                        ew.lerp_(w,1.-cfg["ema_decay"])
                    accum[6:] += torch.stack([an,cn,an>cfg["grad_norm"]])
                n_steps += 1
        self.epoch += 1
        self.episodes += len(episodes)
        self.accepted += n
        self.eligible += nfree
        self.updates += n_steps
        self.deploy()
        sync(self.device)
        actor_obj,vf,entropy,kl,frac,relative,an,cn,gradclips = accum.cpu().tolist()
        mean,std,ev = info.cpu().tolist()
        den = float(nfree*cfg["ppo_epochs"])
        result = dict(surrogate=actor_obj/den,vf_half_mse=vf/n/cfg["ppo_epochs"],
                      entropy=entropy/den,approx_kl=kl/den,clipped=frac/den,
                      entropy_relative=relative/den,grad_actor=an/n_steps,grad_critic=cn/n_steps,
                      actor_grad_clipped=gradclips/n_steps,adv_mean=mean,adv_sd=std,explained_variance=ev,
                      pack_and_gae_s=packed,update_s=clock()-tic,behavior_logp_max_error=err,
                      optimizer_steps=n_steps,max_tokens=int(batch[0].shape[1]))
        require(all(math.isfinite(x) for x in result.values()), "nonfinite update")
        return result

    def save(self,path):
        p = Path(path)
        tmp = p.with_suffix(".tmp")
        obj = dict(schema=1,cfg=self.cfg,interface=digest(interface()),
                   actor=self.actor.state_dict(),ema=self.ema.state_dict(),
                   critic=self.critic.state_dict(),optimizer=self.opt.state_dict(),
                   rng=self.rng.bit_generator.state,epoch=self.epoch,episodes=self.episodes,
                   accepted=self.accepted,eligible=self.eligible,updates=self.updates)
        torch.save(obj,tmp)
        tmp.replace(p)

    def restore(self,path):
        o = torch.load(path,map_location="cpu",weights_only=True)
        require(o["cfg"]==self.cfg and o["schema"]==1 and o["interface"]==digest(interface()),
                "resume build mismatch")
        for key in ("actor","critic","ema"):
            getattr(self,key).load_state_dict(o[key])
        self.opt.load_state_dict(o["optimizer"])
        self.rng.bit_generator.state = o["rng"]
        for key in ("epoch","episodes","accepted","eligible","updates"):
            setattr(self,key,o[key])
        self.deploy()

    def export(self,path, ema=True):
        model = self.ema if ema else self.actor
        snapshot = {k:t.detach().cpu() for k,t in model.state_dict().items()}
        ident = fingerprint(model)
        report = dict(schema="duo-actor/1",cfg=self.cfg,interface=digest(interface()),
                      epoch=self.epoch,eligible=self.eligible,accepted=self.accepted,
                      actor_sha256=ident,ema=ema)
        p = Path(path)
        temp = p.with_suffix(".tmp")
        torch.save(dict(**report,state_dict=snapshot),temp)
        temp.replace(p)
        return report


def load_actor(path):
    o = torch.load(path,map_location="cpu",weights_only=True)
    require(o["schema"]=="duo-actor/1" and o["interface"]==digest(interface()), "bad actor interface")
    cpu = CpuPolicy(o["cfg"],o.pop("state_dict"))
    require(fingerprint(cpu.net)==o["actor_sha256"], "weights integrity error")
    return cpu,o
