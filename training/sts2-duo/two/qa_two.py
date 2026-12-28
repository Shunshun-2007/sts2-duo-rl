"""Host-based privacy, gradient, algebra, replay and resume tests. Never optimize on dev."""
from boot import BASE, dump, require, sha, digest, verify_host, Path, HERE
from design import config, contract
from checks import checksum
from resources import sample,gpu,cuda_guard
from pool import Pool
from rollout import Job, Request
from duo_eval import QA,label
from menu import project_menu
from tokens import project
from spire.schema import (Table as T, CardCol as C, G, Kind, ActionCol as A, MapNodeCol as M,
    OptionCol as O, SeatCol as S, Zone, PotionCol as P, IntentCol as I, CreatureCol as E,
    RelicCol as R, Verb)
import numpy as np
import argparse
import copy
from collections import Counter


def clone(f):
    g=copy.copy(f)
    g.tables=[x.copy() if x is not None else None for x in f.tables]
    return g


def swap(f):
    g=clone(f)
    v=list(g.gvals)
    if v[G.ACTING_SEAT]!=-1:
        v[G.ACTING_SEAT]=1-v[G.ACTING_SEAT]
    g._gvals=tuple(v)
    g.tables[T.SEATS]=g.table(T.SEATS)[::-1].copy()
    for t,k in [(T.SEATS,S.SEAT),(T.CARDS,C.SEAT),(T.POTIONS,P.SEAT),(T.OPTIONS,O.SEAT),
                (T.RELICS,R.SEAT),(T.CREATURES,E.SEAT),(T.ACTIONS,A.SEAT)]:
        col=g.table(t)[:,k]
        mask=(col==0)|(col==1)
        col[mask]=1-col[mask]
    z=g.table(T.INTENTS)
    z[:,[I.DMG_SEAT0,I.DMG_SEAT1]]=z[:,[I.DMG_SEAT1,I.DMG_SEAT0]]
    for table,key,shift in ((T.MAP_NODES,M.FLAGS,4),(T.OPTIONS,O.FLAGS,7)):
        c=g.table(table)[:,key]
        c[:]=(c&~(3<<shift))|(((c>>shift)&1)<<(shift+1))|(((c>>(shift+1))&1)<<shift)
    a=g.table(T.ACTIONS)
    if g.kind==Kind.REST:
        a[:,A.AUX]=1-a[:,A.AUX]
    return g


def redacted(f,seat):
    g=clone(f)
    g.episode_id+=151
    g.step_id+=291
    c=g.table(T.CARDS)
    hidden=(c[:,C.SEAT]!=seat)|(c[:,C.ZONE]==Zone.DRAW)
    c[hidden,C.CARD_ID]+=900
    c[hidden,C.POS]+=5000
    c[hidden,C.ENERGY_COST]+=80
    c[c[:,C.ZONE]==Zone.DECK,C.POS]+=233
    # Insert extra rows at the beginning and rebind visible references.
    add=c[hidden][::-1]
    g.tables[T.CARDS]=np.concatenate([add,c])
    a=g.actions[g.actions[:,A.SEAT]==seat].copy()
    a[a[:,A.SRC_TABLE]==T.CARDS,A.SRC_ROW]+=len(add)
    g.tables[T.ACTIONS]=a
    o=g.table(T.OPTIONS)
    o[o[:,O.REF_TABLE]==T.CARDS,O.REF_ROW]+=len(add)
    o[o[:,O.SEAT]!=seat,O.KEY_ID]+=512
    g.table(T.MAP_NODES)[:,M.RESOLVED_ROOM]+=412
    return g


def tests(opt):
    opt.out.mkdir(parents=True,exist_ok=False)
    start=cuda_guard() if opt.device=="cuda" else sample(gpu())
    env=verify_host()
    from policy import (runtime,torch,pack,policy_terms,load_weights,fingerprint,DuoActor,
                        load_actor)
    from ppo import TwoPPO
    runtime()
    if opt.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.10)
    spec=digest(contract())
    cfg=config("warm1")
    tr=TwoPPO(cfg,opt.device,spec)
    prior,_=load_actor(HERE/"runs/pilot-1701/final-ema.pt")
    net=tr.deploy()
    seen=Counter()
    errs=[]
    print("qa",spec,tr.counts,opt.device,flush=True)
    with checksum(opt.native) as native, Pool(opt.out/"hosts",opt.workers) as p:
        mend=p.hosts[0].mend
        def check(f,seat,v,bind,z,stage,job):
            kind=Kind(f.kind).name
            if seen[kind]>=16:
                return
            seen[kind]+=1
            def view(g,j):
                return project_menu(g,j,mend) if stage==1 else project(g,j)
            def score(v):
                return net([Request(v,stage,seat,int(f.kind))])[0]
            one=score(v)
            errs.append(float(np.max(np.abs(one-z))))
            if stage!=1:
                require(np.array_equal(prior(v),one),"v1 transfer changed combat scores")
            for g,j,k in ((redacted(f,seat),seat,"private/offset"),(swap(f),1-seat,"relative seat")):
                r,m=view(g,j)
                require(len(m)==len(bind) and all(np.array_equal(getattr(r,a),getattr(v,a))
                        for a in ("cats","nums","public")) and np.array_equal(one,score(r)),k)
            m=clone(f)
            m.table(T.SEATS)[seat,S.HP]-=1
            u,_=view(m,seat)
            require(not np.array_equal(v.public,u.public) and not np.array_equal(one,score(u)),
                    "visible HP did not change scores")
            q=copy.deepcopy(v)
            q.nums[-v.n:]=q.nums[-v.n:][::-1].copy()
            q.cats[-v.n:]=q.cats[-v.n:][::-1].copy()
            require(np.allclose(one,score(q)[::-1],atol=2.e-5),"permutation")
        def jobs(start,n):
            return [Job(label(QA[i]),i,"qa","sample",71212) for i in range(start,start+n)]
        first,speed=p.collect(jobs(0,opt.runs),net,keep=True,audit=check)
        print("views",dict(seen),"max delta",max(errs),flush=True)
        require(all(seen[k] for k in ("MAP","CARD_REWARD","REWARD","COMBAT"))
                and max(errs)<3.e-5,"coverage or padding")
        replay,_=p.collect(jobs(0,2),net)
        require([e.row["trace"] for e in first[:2]]==[e.row["trace"] for e in replay],"replay")
        st,_,_,_,norm,_,ga,ev=tr.prepare(first)
        grad={}
        for field,filter_fn in (("fight",lambda s:s.stage!=1),
                           ("card",lambda s:s.stage==1 and s.kind==Kind.CARD_REWARD),
                           ("route",lambda s:s.stage==1 and s.kind==Kind.MAP and
                            (s.view.cats[-s.view.n:,1]==Verb.TRAVEL).sum()>=2)):
            for seat in (0,1):
                idx=[i for i,s in enumerate(st) if filter_fn(s) and s.seat==seat and s.view.n>1][:16]
                require(idx,f"QA lacks {field} seat {seat}")
                tr.opt.zero_grad(set_to_none=True)
                b=pack([st[i] for i in idx],opt.device)
                l,ent,logits=policy_terms(tr.actor,b)
                q=logits.softmax(1)
                require(float(q.detach()[~b[4]].sum())==0.,"illegal probability")
                (-(l*norm[idx]).mean()).backward()
                head=tr.actor.score if field=="fight" else tr.actor.menu_score
                value=float(head.weight.grad.norm())
                require(value>0. and np.isfinite(value),"empty gradient")
                grad[f"{field}_{seat}"]=dict(n=len(idx),norm=value)
        # Mean objective on mixed-length prompts vs exact weighted accumulation.
        probe=[s for s in st if s.view.n>1 and s.stage==1][:17]+[s for s in st if s.view.n>1 and s.stage==2][:11]
        def gradients(size):
            tr.opt.zero_grad(set_to_none=True)
            for j in range(0,len(probe),size):
                l=policy_terms(tr.actor,pack(probe[j:j+size],opt.device))[0]
                (-l.sum()/len(probe)).backward()
            return torch.cat([p.grad.flatten() for p in tr.actor.parameters()])
        g1,g2=gradients(len(probe)),gradients(7)
        diff=float((g1-g2).abs().max())
        require(diff<3.e-5,"accumulation mismatch")
        ident=fingerprint(tr.actor)
        metric=tr.update(first)
        require(fingerprint(tr.actor)!=ident and metric["macro_head_grad"]>0,"no training")
        tr.save(opt.out/"resume.pt")
        meta=tr.export(opt.out/"test-ema.pt")
        copy_net,_=load_weights(opt.out/"test-ema.pt",spec)
        require(fingerprint(copy_net.net)==meta["actor_sha256"],"inference reload")
        print("qa update",metric["behavior_logp_error"],grad,flush=True)
        extra,_=p.collect(jobs(160,4),tr.cpu,keep=True)
        tr.update(extra)
        def ids():
            return list(map(fingerprint,(tr.actor,tr.ema,tr.critic)))
        expected=ids()
        tr.restore(opt.out/"resume.pt")
        tr.update(extra)
        require(ids()==expected,"resume differs")
        # QA-only memorisation of an actual visible card pick and a map fork.
        fit=[]
        for which in (Kind.CARD_REWARD,Kind.MAP):
            fit.append(next(s for s in st if s.stage==1 and s.kind==which and s.view.n>1 and
                        ((s.view.cats[-s.view.n:,1]==Verb.TRAVEL).sum()>=2 if which==Kind.MAP
                          else s.view.cats[-s.view.n+s.index,1]==Verb.PICK_OFFER_CARD)))
        batch=pack(fit,opt.device)
        loss=[]
        for j in range(65):
            tr.opt.zero_grad(set_to_none=True)
            l=-policy_terms(tr.actor,batch)[0].mean()
            loss.append(float(l.detach()))
            if j<64:
                l.backward()
                tr.opt.step()
        require(loss[-1]<.35*loss[0],"menu fit failed")
    out=dict(host=env,interface=spec,device=opt.device,torch=torch.__version__,params=tr.counts,
             start=start,end=sample(gpu()),native=native,seen=seen,negative_privacy=sum(seen.values()),
             swapped=sum(seen.values()),hp_changed=sum(seen.values()),logit_max_error=max(errs),
             gradient=grad,gradient_accumulation_max_error=diff,replay=2,resume_exact=True,ema_load=True,
             illegal_probability=0,menu_overfit=loss,initial_update=metric,
             actor_transfer=True,timing=speed,rows=[e.row for e in first])
    if opt.device=="cuda":
        out["cuda_peak"]=[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]
    dump(opt.out/"qa.json",out)
    print("PASS",diff,loss[0],loss[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--native",type=Path)
    p.add_argument("--runs",type=int,default=16)
    p.add_argument("--workers",type=int,default=2)
    tests(p.parse_args())
