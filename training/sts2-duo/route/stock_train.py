"""Complete team PPO on the subset of choices with a consumable option."""
from stock_actor import *
from stock_spec import SPEC,require,Counter,ARMS_S
from signal_duo import TeamValue,ratio_terms
from learner0 import chunks
from time import perf_counter
from copy import deepcopy
from collections import defaultdict


class Ledger:
    """Training-only receipts. An accepted USE counts if its bottle leaves the seat's inventory."""
    def __init__(self):
        self.consumed=defaultdict(list)
        self.events=Counter()

    def __call__(self,t,f,g,q,bind,j,z,choices,h,voc):
        i=q.seat
        req=int(q.view.cats[-q.view.n+j,1])
        if req not in (Verb.USE_POTION,Verb.DISCARD_POTION):
            return
        before=own(f,i)
        after=own(g,i)
        item=int(q.view.cats[-q.view.n+j,2])-1024
        require(0<item<512 and item in {k for _,k in before},"unknown owned item")
        # No hypothetical effects, unplayed item lookahead or reward-table access.
        key="use" if req==Verb.USE_POTION else "discard"
        stamp="battle" if q.stage==0 else "menu"
        gone=sum(k==item for _,k in after)<sum(k==item for _,k in before)
        self.events[stamp+"_"+key]+=1
        self.events["removed_"+key]+=int(gone)
        if req==Verb.USE_POTION and gone:
            self.consumed[t.index].append([int(f.step_id),i])

    def attach(self,games):
        for trial in games:
            r=trial.row
            use=self.consumed.pop(r["index"],[])
            require(all(0<=t<r["steps"] and r["moves"][t][1:3]==[i,int(Verb.USE_POTION)]
                        for t,i in use),"bad conversion index")
            r["confirmed_use"]=use
        require(not self.consumed,"unassigned use")


def opportunities(games):
    selected=[]
    labels=[]
    group=[]
    meter=Counter()
    for trial in games:
        r=trial.row
        f=r["fights"]
        require(r["result"] in ("win","loss") and r["steps"]==len(trial.steps) and not r["retry"] and
                r["method"]=="sample" and r["split"] in ("train","qa"),"invalid training rollout")
        win=float(r["result"]=="win")
        progress=min(1.,(r["fights_won"]+r["elites_won"]+2*r["bosses_won"]+2*(r["highest_act"]-1))/12.)
        active=[]
        for j,s in enumerate(trial.steps):
            q=s.local
            if not isinstance(q,LocalStock):
                continue
            require(s.ready and len(q.base)==q.view.n,"invalid on-policy record")
            k=s.fight-1 if not q.stage else s.fight
            require(0<=k<=len(f),"encounter index")
            if k<len(f):
                b=f[k]
                until=b["end"]
                next_result=.6*int(b["status"]=="won")+.4*min(1.,max(0,sum(b["end_hp"]))/max(1,sum(b["max_hp"])))
                require(j<until and (q.stage or b["step"]<=j),"misaligned encounter")
            else:
                require(q.stage,"missing combat")
                until=r["steps"]
                next_result=win
            # One future binary label for every eligible instant, including skipped actions.
            conversion=int(any(j<=t<until and i==q.seat for t,i in r["confirmed_use"]))
            stage=0 if not q.stage else 1
            selected.append(s)
            labels.append((win,progress,next_result,conversion))
            group.append(stage)
            active.append([j,int(until),conversion])
            meter["battle" if not stage else "menu"]+=1
            meter["seat"+str(q.seat)]+=1
            meter["future_use"]+=conversion
        r["opportunities"]=active
    return selected,np.asarray(labels,dtype=np.float32),np.asarray(group),dict(meter)


class Trainer:
    def __init__(self,rep,arm,identity):
        require(arm in ARMS_S,"unknown arm")
        self.rep,self.arm,self.identity=rep,arm,identity
        self.net=Residual()
        self.ema=deepcopy(self.net).eval().requires_grad_(False)
        self.rng=np.random.default_rng(rep+341)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(rep+915)
            self.value=TeamValue(False)
        self.crit=torch.optim.Adam(self.value.parameters(),lr=.003,foreach=False)
        self.opt=torch.optim.Adam(self.net.parameters(),lr=SPEC["lr"],eps=1.e-5,foreach=False)
        self.epoch=0

    def save(self,path):
        cpu=dict(epoch=self.epoch,arm=self.arm,rep=self.rep,identity=self.identity,rng=self.rng.bit_generator.state,
                 **{k:getattr(self,k).state_dict() for k in ("net","ema","value","crit","opt")})
        torch.save(cpu,path)

    def resume(self,path):
        doc=torch.load(path,weights_only=True,map_location="cpu")
        require(doc["arm"]==self.arm and doc["rep"]==self.rep and doc["identity"]==self.identity,"resume identity")
        self.rng.bit_generator.state=doc["rng"]
        self.epoch=doc["epoch"]
        for k in ("net","ema","value","crit","opt"):
            getattr(self,k).load_state_dict(doc[k])

    def advantages(self,steps,labels,group):
        x=np.stack([np.append(s.local.view.public,s.local.mode[0]) for s in steps])
        x=f32(x)
        y=f32(labels[:,:3])
        with torch.no_grad():
            pred=self.value(x)
            mse=F.mse_loss(pred,y)
        for ix in chunks(self.rng.permutation(len(steps)),256):
            self.crit.zero_grad(set_to_none=True)
            self.value(x[ix],y[ix]).backward()
            nn.utils.clip_grad_norm_(self.value.parameters(),.5,error_if_nonfinite=True)
            self.crit.step()
        delta=labels[:,:3]-pred.numpy()
        delta[:,np.ptp(labels[:,:3],axis=0)==0]=0.
        a=4.*delta[:,0]+1.4*delta[:,1]+.75*delta[:,2]
        if self.arm=="convert":
            a+=SPEC["bonus"]*labels[:,3]
        for k in (0,1):
            mask=group==k
            if mask.any():
                a[mask]-=a[mask].mean()
        return f32(a.clip(-3.,3.)),float(mse)

    def learn(self,games):
        t=perf_counter()
        require(all(r.row["version"]==self.epoch and r.row["replica"]==self.rep and r.row["age"]==0
                    for r in games),"wrong version")
        steps,y,g,counts=opportunities(games)
        require(len(steps)>=2,"no consumable decisions")
        old=f32([s.logp for s in steps])
        adv,mse=self.advantages(steps,y,g)
        maximum=0.
        with torch.no_grad():
            for ids in chunks(np.arange(len(steps)),256):
                diff=(readout(self.net,[steps[i] for i in ids])[0]-old[ids]).abs().max()
                maximum=max(maximum,float(diff))
        require(maximum<.0002,"bad PPO reference")
        stop=False
        kl=n=updates=0
        for _ in range(SPEC["passes"]):
            for ids in chunks(self.rng.permutation(len(steps)),SPEC["batch"]):
                logp,entropy=readout(self.net,[steps[i] for i in ids])
                gain,rho,w,d=ratio_terms(logp,old[ids],old[ids],adv[ids],SPEC["clip"])
                diff=float((rho-1.-d).mean().detach())
                if updates and diff>SPEC["kl"]:
                    stop=True
                    break
                self.opt.zero_grad(set_to_none=True)
                loss=-(gain+SPEC["entropy"]*entropy).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(),SPEC["grad"],error_if_nonfinite=True)
                self.opt.step()
                kl+=diff*len(ids)
                n+=len(ids)
                updates+=1
            if stop:
                break
        with torch.no_grad():
            for avg,p in zip(self.ema.parameters(),self.net.parameters(),strict=True):
                avg.lerp_(p,1.-SPEC["ema"])
        self.epoch+=1
        return dict(epoch=self.epoch,valid=len(steps),counts=counts,updates=updates,visits=n,kl=kl/max(1,n),
                    stop=stop,max_ref_error=maximum,critic_mse=mse,adv_std=float(adv.std()),
                    learning_s=perf_counter()-t,model=fingerprint(self.net),ema=fingerprint(self.ema))
