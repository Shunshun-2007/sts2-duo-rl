"""Diagnostic checks on reserved seed labels. No training export."""
from stock_cli import *
from verify_duo import changed,swapped,equal,project_menu,describe,combat,Local
from stock_train import opportunities
from stock_actor import readout
import copy


def remake(g,seat,q,voc):
    if q.stage:
        v,b=project_menu(g,seat,voc.id("rest_option","MEND"))
        opts=describe(g,seat,b,0,voc)["choices"]
    else:
        v,b=combat(g,seat)
        opts=None
    return perceive(g,Local(v,q.stage,seat,q.kind,q.family,q.active,q.hist),b,opts,voc)


class Probe(Ledger):
    def __init__(self):
        super().__init__()
        self.samples=[]
        self.seen=Counter()

    def __call__(self,t,f,g,q,bind,j,z,choices,h,voc):
        super().__call__(t,f,g,q,bind,j,z,choices,h,voc)
        if not isinstance(q,LocalStock):
            return
        key=("menu" if q.stage else "battle")+str(q.seat)
        if self.seen[key]>=6:
            return
        variants=[q,remake(changed(f,q.seat),q.seat,q,voc),remake(swapped(f),1-q.seat,q,voc)]
        for r in variants[1:]:
            equal(q,r)
            require(isinstance(r,LocalStock) and all(np.array_equal(a,b) for a,b in zip(
                     q.factors,r.factors,strict=True)),"private inventory or seat order leaked")
        self.seen[key]+=1
        self.samples.append(variants)


def qa(out,pi,workers):
    out.mkdir(exist_ok=False,parents=True)
    parent=fingerprint(pi.net)
    rep=RUNS[0]
    tr=Trainer(rep,"convert","qa")
    policy=Policy(pi,tr.net)
    require(tensor_count(tr.net)==2144,"unexpected residual size")
    audit=Probe()
    cases=[RunJob(QA_SEEDS[i],i,"qa","sample",SPEC["root"],rep) for i in range(30,42)]
    with Arenas(out/"native",workers,perceive,"Standard") as env, Meter(env) as meter:
        games,speed=env.collect(cases,policy,keep=True,audit=audit)
    audit.attach(games)
    games.sort(key=lambda g:g.row["index"])
    verify_native(out,[t.row for t in games],env.summaries)
    require(len(audit.seen)==4 and audit.events["removed_use"]>0 and policy.calls==speed["events"],"QA coverage")
    steps,y,g,counts=opportunities(games)
    require(counts["future_use"]>0 and all(np.isfinite(trial.local.base).all() for trial in steps),
            "QA label or factor")
    for t in games:
        r=t.row
        for j,u,b in r["opportunities"]:
            require(next((f["end"] for f in r["fights"] if f["end"]>j),r["steps"])==u and
                    b==int(any(j<=k<u and r["moves"][j][1]==i for k,i in r["confirmed_use"])),
                    "misaligned outcome")
    with torch.no_grad():
        for group in audit.samples:
            a=pi([copy.copy(group[0])])[0]
            b=policy([copy.copy(group[0])])[0]
            require(np.array_equal(a,b),"initial policy changed")
    batch=steps[:160]
    logp=readout(tr.net,batch)[0]
    (-logp.mean()).backward()
    grads=tr.net.weights.grad
    j=int(grads.abs().flatten().argmax())
    actual=float(grads.flatten()[j])
    with torch.no_grad():
        nll=[]
        for value in (.005,-.005):
            tr.net.weights.view(-1)[j]=value
            nll.append(float(-readout(tr.net,batch)[0].mean()))
        tr.net.weights.view(-1)[j]=0.
    central=(nll[0]-nll[1])/.01
    require(abs(actual)>1.e-5 and abs(actual-central)<.001,"gradient test failed")
    baseline=Trainer(rep,"team","qa")
    a=baseline.learn(games)
    b=tr.learn(games)
    require(a["valid"]==b["valid"] and fingerprint(tr.value)==fingerprint(baseline.value)
            and fingerprint(tr.net)!=fingerprint(baseline.net),"comparison not active")
    post=Policy(pi,decode(encode(tr.ema)))
    bad=encode(tr.ema)
    bad["weights"][1][0]+=1.
    try:
        decode(bad)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("corrupted state accepted")
    peak=0.
    for row in audit.samples:
        x,y,z=post([copy.copy(q) for q in row])
        peak=max(peak,float(np.max(np.abs(x-y))),float(np.max(np.abs(x-z))))
    require(peak<.0002,"adjusted output differs after swapping or redacting")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path=Path(tmp)/"training.pt"
        tr.save(path)
        clone=Trainer(rep,"convert","qa")
        clone.resume(path)
        for k in ("net","ema","value"):
            require(fingerprint(getattr(tr,k))==fingerprint(getattr(clone,k)),"weights mismatch")
        require(clone.rng.bit_generator.state==tr.rng.bit_generator.state and tr.epoch==clone.epoch==1,"resume")
        require(all(torch.equal(val,clone.opt.state_dict()["state"][i][k])
                    for i,v in tr.opt.state_dict()["state"].items() for k,val in v.items()),"optimizer mismatch")
    verify=Ledger()
    jobs=[RunJob(QA_SEEDS[i],i,"qa","greedy",0) for i in range(42,46)]
    with Arenas(out/"greedy",workers,perceive,"Standard") as pool:
        results,_=pool.collect(jobs,lambda qs:[post([q])[0] for q in qs],keep=False,audit=verify)
    verify.attach(results)
    for t in results:
        check(t.row)
    sealed(pi.old)
    require(parent==fingerprint(pi.net) and not torch.cuda.is_initialized(),"parent drift or CUDA")
    doc=dict(qa=True,n=len(games),parent=parent,events=speed["events"],active=counts,private=audit.seen,
        hidden_and_swap_max_error=peak,initial_delta=0.,resume=True,gradient=[actual,central],
        ledger=dict(audit.events),arms=[a,b],native=env.summaries,greedy_native=pool.summaries,
        greedy_ledger=dict(verify.events),tampered_rejected=True)
    dump(out/"qa.json",doc)
    print("PASS",doc["n"],doc["active"],doc["ledger"],"max error",peak,flush=True)
