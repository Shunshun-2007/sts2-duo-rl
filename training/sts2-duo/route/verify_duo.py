"""Reserved offline checks. No record from this program is admissible for training or scoring."""
from campaign import *
from venue import Arenas,RunJob
from shared_duo import (runtime,prior,sealed,project,Network,Shared,environment,domains,torch,nn,np,
                        fingerprint,Kind,copy,T,S,W,G)
from trainer_duo import Trainer,scores,load_actor,tensor_count
from signal_duo import mass,corrections,ratio_terms,winning_slices,TeamValue
from objectives import Receipts
from checks import checksum
from analyze import check
from qa0 import changed,swapped,equal,clone
from streams import Local
from menu import project_menu,describe
from tokens import project as combat
from types import SimpleNamespace
import tempfile,argparse


def maths():
    y=torch.tensor([0.,.5,1.])
    p=mass(y)
    expectation=p@((torch.arange(101)+.5)/101)
    require(torch.allclose(p.sum(1),torch.ones(3)) and (p>=0).all() and
            abs(float(expectation[1])-.5)<1.e-6 and 0<float(expectation[0])<.01 and
            torch.allclose(p[0],p[2].flip(0),atol=2.e-6),"HL-Gauss mass")
    a=torch.tensor([1.,1.,1.,-1.])
    ref=torch.zeros(4,requires_grad=True)
    z=torch.tensor([1.,1.24,1.50,.65]).log().requires_grad_()
    mu=torch.tensor([.25,1.,2.,1.]).log()
    gain,rho,w,_=ratio_terms(z,ref,mu,a,.28)
    require(torch.allclose(gain,torch.tensor([2.,1.24,.64,-.8])),"ratio or asymmetric clip")
    gain.sum().backward()
    require(ref.grad is None and torch.allclose(z.grad,torch.tensor([2.,1.24,0.,0.])),"gradient path")
    fake=[SimpleNamespace(row=dict(initial="example",seed="QA",index=0,replica=9101,method="sample",
              age=0,mode="Standard",ascension=10,characters=PLAN["seats"],split="qa",version=0,lane=i,
              priority=0,retry=False,result="loss" if i else "win",reason="DEATH" if i else "WIN")) for i in range(4)]
    c,g=corrections(fake)
    require(np.allclose(c,[1.,-1./3,-1./3,-1./3]) and g=={"mixed":1},"LOO")
    for key in ("version","initial","lane","priority","mode","age"):
        changed=copy.deepcopy(fake)
        changed[0].row[key]=3
        try:
            corrections(changed)
        except RuntimeError:
            continue
        raise RuntimeError("bad CRN cell was accepted: "+key)
    seen=set()
    for rep in REPS:
        for arm in ("act1","full","mixed","plain","smoke"):
            cfg=config(arm)
            idx={i for e in range(cfg["epochs"]) for m,i,l in assignment(cfg,rep,e)}
            require(len(idx)==cfg["epochs"]*cfg["teams"] and seen.isdisjoint(idx),"training overlap")
            seen.update(idx)
    return dict(hl_expectation=expectation.tolist(),gain=gain.tolist(),crn=c.tolist(),panel=panel()["sha256"])


def remake(g,seat,q,voc):
    if q.stage:
        v,m=project_menu(g,seat,voc.id("rest_option","MEND"))
        options=describe(g,seat,m,0,voc)["choices"]
    else:
        v,m=combat(g,seat)
        options=None
    return project(g,Local(v,q.stage,seat,q.kind,q.family,q.active,q.hist),m,options,voc)


class Audit:
    def __init__(self):
        self.cover=Counter()
        self.private=[]
        self.signal=0
        self.effects=Receipts()

    def __call__(self,t,f,g,q,b,j,z,choices,h,vocab):
        self.effects(t,f,g,q,b,j,z,choices,h,vocab)
        key=f"{int(q.mode[0])}-{Kind(q.kind).name}-{q.seat}"
        if self.cover[key]>=4:
            return
        self.cover[key]+=1
        hidden=changed(f,q.seat)
        if q.mode[0] and not q.stage:
            w=hidden.table(T.POWERS)
            w[0,W.POWER_ID]=next(iter(domains()))
            w[0,W.AMOUNT]=8
            w[0,W.VISIBLE_MASK]=1<<(1-q.seat)
            probe=clone(hidden)
            probe.table(T.POWERS)[0,W.VISIBLE_MASK]=1<<q.seat
            if int(f.table(T.SEATS)[q.seat,S.CREATURE_ROW])>=0 and f.gvals[G.IN_COMBAT]:
                require(not np.array_equal(q.mode,environment(probe,q.seat,vocab)),"positive domain control")
                self.signal+=1
        group=[q,remake(hidden,q.seat,q,vocab),remake(swapped(f),1-q.seat,q,vocab)]
        for r in group[1:]:
            equal(q,r)
            require(np.array_equal(q.mode,r.mode),"environment leaked private power")
        self.private.append(group)

    def verify(self,pi):
        peak=0.
        for qs in self.private:
            a,b,c=pi(qs)
            peak=max(peak,float(max(abs(a-b).max(),abs(a-c).max())))
        require(peak<.0001 and self.signal and self.private,"seat swap or privacy drift")
        return dict(max_error=peak,coverage=dict(self.cover),positive_control=self.signal)


def gradients(tr,records):
    rows=[s for t in records for s in t.steps]
    tests=[]
    for battle,module in ((True,tr.net.combat),(False,tr.net.econ)):
        for seat in (0,1):
            ids=[i for i,s in enumerate(rows) if s.ready and (s.local.stage==0)==battle and s.local.seat==seat][:24]
            require(len(ids)>=8,"not enough independent gradient cases")
            module.zero_grad(set_to_none=True)
            logp,_=scores(tr.net,rows,ids,battle)
            peak=float((logp-torch.tensor([rows[i].logp for i in ids])).abs().max().detach())
            require(peak<.0002,f"frozen actor mismatch, battle={battle} seat={seat} delta={peak}")
            (-logp.mean()).backward()
            target=module.encoder.score.weight if battle else module.direct.weight
            ref=target.grad.detach().clone()
            ix=int(ref.abs().flatten().argmax())
            with torch.no_grad():
                v=target.view(-1)[ix].item()
                vals=[]
                for d in (.002,-.002):
                    target.view(-1)[ix]=v+d
                    vals.append(float(-scores(tr.net,rows,ids,battle)[0].mean()))
                target.view(-1)[ix]=v
            rate=(vals[0]-vals[1])/.004
            exact=float(ref.view(-1)[ix])
            require(abs(exact)>1.e-5 and abs(rate-exact)<.0025,"finite differences")
            module.zero_grad(set_to_none=True)
            j=len(ids)//2
            for part in (ids[:j],ids[j:]):
                (-scores(tr.net,rows,part,battle)[0].sum()/len(ids)).backward()
            delta=float((target.grad-ref).abs().max())
            require(delta<.0001,"microbatch weighting")
            tests.append(dict(combat=battle,seat=seat,n=len(ids),max_logp_error=peak,analytic=exact,
                              central=rate,gradient_max_delta=delta))
    tr.net.zero_grad(set_to_none=True)
    return tests


def qa(folder,workers,native):
    folder.mkdir(exist_ok=False,parents=True)
    r=maths()
    _,build=try_native()
    old=prior()
    rep=9101
    cfg=dict(config("smoke"),teams=8,gate=True,hl=True,stale=True,high=.28,group=True,alpha=.25)
    tr=Trainer(old,cfg,rep,"qa")
    baseline=Shared(old,Network(old,rep))
    tied=tr.deploy()
    audit=Audit()
    games=[]
    peak=0.
    def actor(qs):
        nonlocal peak
        output=tied(qs)
        # Historical adapters write their own intermediates on the query.
        # Never let a side comparison change the rollout's training buffer.
        for a,b,c in zip(output,baseline([copy.copy(q) for q in qs]),old([copy.copy(q) for q in qs]),strict=True):
            peak=max(peak,float(abs(a-b).max()),float(abs(a-c).max()))
        return output
    with checksum(native):
        for i,mode in enumerate(MODES):
            with Arenas(folder/mode,workers,project,mode) as pool:
                batch=[RunJob(QA_SEEDS[i],i,"qa","sample",123,rep,lane) for lane in range(4)]
                g,t=pool.collect(batch,actor,keep=True,audit=audit)
                for x in g:
                    check(x.row)
                games.extend(g)
                p=next(x for x in g if x.row["fights"][-1]["status"]=="loss")
                src=p.row
                extra,_=pool.collect([RunJob(src["seed"],i,"qa","sample",123,rep,8,parent=src)],
                                     tied,keep=True)
                snips,logs=winning_slices([p],extra)
                r[mode]=dict(original=t,retries=logs)
            r[mode]["native"]=pool.summaries
    require(peak<.0002,"identity transfer failed")
    audit.effects.attach(games)
    r["gate_and_warm_start_max_error"]=peak
    r["privacy"]=audit.verify(tied)
    r["grad"]=gradients(tr,games)
    r["parameters"]=dict(actor=tensor_count(tr.net),team_value=tensor_count(tr.critic))
    old_hash=fingerprint(tr.net)
    first=tr.learn(games)
    require(fingerprint(tr.net)!=old_hash and fingerprint(tr.lag)==old_hash,"lag or update")
    r["post"]=audit.verify(tr.deploy(ema=True))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path=Path(tmp)/"resume.pt"
        tr.save(path)
        tr2=Trainer(old,cfg,rep,"qa")
        tr2.restore(path)
        for g in games:
            g.row["age"]=1
        second=tr.learn(games)
        tr2.learn(games)
        for k in ("net","ema","lag","critic"):
            require(fingerprint(getattr(tr,k))==fingerprint(getattr(tr2,k)),"restart mismatch")
        tr.export(path)
        model,meta=load_actor(path,"qa",old)
        require(fingerprint(model)==fingerprint(tr.ema),"checkpoint roundtrip")
    sealed(old)
    r.update(updates=[first,second],resume=True,contract=digest(build["contract"]),qa=True)
    dump(folder/"qa.json",r)
    print("PASS",len(games),"reserved teams, both modes, privacy, replay, gradients, ratio, ESS, resume",folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--native",type=Path)
    a=parser.parse_args()
    runtime()
    if a.out:
        qa(a.out,a.workers,a.native)
    else:
        print("PASS",maths())
