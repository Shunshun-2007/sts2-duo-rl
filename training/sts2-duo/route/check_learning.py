"""Local positive/negative controls on one isolated QA episode. No actors are exported."""
from campaign import require,dump,digest,QA_SEEDS,config,try_native,Path,panel
from shared_duo import runtime,prior,project,fingerprint,torch,nn,np,sealed
from venue import Arenas,RunJob
from trainer_duo import Trainer,scores
from signal_duo import winning_slices
from objectives import Receipts
from checks import checksum
from analyze import check
from copy import deepcopy
import argparse


def distance(left,right):
    return max(float((a-b).abs().max().detach()) for a,b in zip(
        left.parameters(),right.parameters(),strict=True))


def overfit(actor,snippet):
    # Deliberately learn the same small batch repeatedly. This does not count as a test.
    ids=np.arange(len(snippet))
    def nll():
        return -scores(actor,snippet,ids,True)[0].mean()
    with torch.no_grad():
        values=[float(nll())]
    opt=torch.optim.Adam(actor.combat.parameters(),lr=1.e-4,foreach=False)
    for j in range(128):
        opt.zero_grad(set_to_none=True)
        nll().backward()
        nn.utils.clip_grad_norm_(actor.combat.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        if (j+1)%4==0:
            with torch.no_grad():
                values.append(float(nll()))
    require(np.isfinite(values).all() and values[-1]<.8*values[0],"small batch does not learn "+str(values))
    return dict(batch=len(ids),update_stride=4,mean_nll=values)


def probe(folder,native=None):
    runtime()
    _,host=try_native()
    panel()
    folder.mkdir(exist_ok=False,parents=True)
    rep=9101
    base=prior()
    cfg=dict(config("smoke"),teams=1,retry=1)
    parent=Trainer(base,cfg,rep,"qa")
    effects=Receipts()
    seed=QA_SEEDS[1]
    with checksum(native), Arenas(folder/"Dread",1,project,"Dread") as pool:
        pi=parent.deploy()
        games,_=pool.collect([RunJob(seed,1,"qa","sample",123,rep,0)],pi,keep=True,audit=effects)
        src=games[0].row
        check(src)
        effects.attach(games)
        retries,_=pool.collect([RunJob(seed,1,"qa","sample",123,rep,8,parent=src)],pi,keep=True)
    r=retries[0].row
    check(r)
    snippets,audit=winning_slices(games,retries)
    require(len(snippets)==1 and audit[0]["won"] and audit[0]["encounter"]==3 and
            all(s.local.stage==0 and s.ready and s.fight==3 for s in snippets[0]),"no positive control")
    more,_=winning_slices(games,retries+retries)
    require(len(more)==1 and len(more[0])==len(snippets[0]),"repeated seed double counted")
    corrupt=deepcopy(r)
    corrupt["starts"][2]["prefix"]="invalid"
    try:
        winning_slices(games,[type(retries[0])(corrupt,retries[0].steps)])
    except RuntimeError:
        pass
    else:
        raise RuntimeError("tampered replay accepted")
    raw=fingerprint(parent.net)
    empty=Trainer(base,dict(cfg,aux=False,entropy=0.),rep,"qa")
    no_signal=empty.learn(games)
    require(no_signal["updates"]==0 and fingerprint(empty.net)==raw,"constant signal moved the policy")
    del empty
    sil=Trainer(base,dict(cfg,sil=.05),rep,"qa")
    require(fingerprint(sil.net)==raw,"different initial parameters")
    policy_only=parent.learn(games,retry_steps=r["steps"])
    both=sil.learn(games,snippets,r["steps"])
    rec=both["combat"]["sil"]
    require(0<rec["grad_fraction"]<=.15001 and rec["cases"]==1 and
            policy_only["combat"]["sil"] is None and both["eligible"]==policy_only["eligible"]
            and both["steps"]==src["steps"] and both["retry_steps"]==r["steps"] and
            policy_only["updates"]==both["updates"]>0,"auxiliary gradient accounting")
    diff={k:distance(getattr(sil.net,k),getattr(parent.net,k)) for k in ("combat","econ")}
    diff["critic"]=distance(parent.critic,sil.critic)
    require(diff["combat"]>0 and diff["critic"]==diff["econ"]==0,"SIL leaked into another objective")
    require(both["combat"]["n"]==policy_only["combat"]["n"],"SIL included in PPO denominator")
    curve=overfit(parent.net,snippets[0])
    sealed(base)
    summary=dict(qa=True,mode="Dread",ascension=10,contract=digest(host["contract"]),seed=seed,
                 main_trace=src["trace"],retry_trace=r["trace"],natural_steps=src["steps"],
                 native=pool.summaries,successful_retry=audit[0],sil=rec,ppo_samples=both["combat"]["n"],
                 eligible=both["eligible"],zero_signal_actor_updates=no_signal["updates"],
                 max_abs_parameter_delta=diff,overfit=curve,tampered_rejected=True,duplicate_suppressed=True)
    dump(folder/"learning.json",summary)
    print("PASS QA only. SIL",rec,"max change",diff,"NLL",curve)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--native",type=Path)
    a=p.parse_args()
    probe(a.out,a.native)
