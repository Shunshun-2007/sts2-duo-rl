"""Isolated QA only. No panel seeds, model selection or retained fitted policy."""
from base import (HOME,PLAN,S,K,FAMILIES,require,digest,dump,verify_host,contract,
                  Path,QA,label,Counter)
from residual import (runtime,torch,Adapter,Policy,frozen,fixed,fingerprint)
from streams import Hosts,Local,Task,Diary,Noise,Kind
from assign import Learner,labels,terms,pack,stats,credit,same_prefix,first_divergence
from qa_two import swap,redacted,clone,project,project_menu,T,S as Seats,Kind
from menu import describe
from checks import checksum
from audit_two import reconcile
import argparse
import numpy as np
import copy
import math


def audit_actor(pi,p,mend,seen,err):
    def check(frame,seat,v,b,z,stage,job,q,choices):
        kind = Kind(frame.kind).name
        key = f"{kind}-{seat}"
        if seen[key]>=12:
            return
        seen[key]+=1
        def view(g,j):
            return project_menu(g,j,mend) if stage==1 else project(g,j)
        def score(w,j,actor=pi):
            r = Local(w,q.stage,j,q.kind,q.family,q.active,q.hist)
            return actor([r])[0]
        one = score(v,seat)
        err.append(float(np.max(np.abs(one-z))))
        if stage!=1:
            require(np.array_equal(one,p([q])[0]),"combat changed")
        for g,j in ((redacted(frame,seat),seat),(swap(frame),1-seat)):
            t,b2 = view(g,j)
            require(len(b)==len(b2) and np.array_equal(one,score(t,j)) and
                    all(np.array_equal(getattr(t,k),getattr(v,k)) for k in ("cats","nums","public")),
                    "privacy or relative-seat drift")
            if stage==1:
                require(describe(g,j,b2,0,check.vocab)["choices"]==choices,"choice leak")
        vis = clone(frame)
        vis.table(T.SEATS)[seat,Seats.HP]-=1
        vt,_ = view(vis,seat)
        require(not np.array_equal(v.public,vt.public) and not np.array_equal(one,score(vt,seat)),
                "visible HP no response")
        if stage==1:
            x = Diary()
            token,zero = x.before(q,choices)
            require(not zero.hist.any(),"new episode history")
            x.ack(seat,token,0,choices[0])
            _,again = x.before(q,choices)
            other = Local(v,stage,1-seat,q.kind,q.family,q.active,None)
            _,foreign = x.before(other,choices)
            require(again.hist[0,0]==1 and again.hist[0,2]==1 and not foreign.hist.any() and
                    not zero.hist.any(),"history ownership or alias")
            none = Policy(p,pi.head,"none")
            require(np.array_equal(none([zero])[0],none([again])[0]),"no-history path reads history")
            require(not np.array_equal(pi([zero])[0],pi([again])[0]),"history not consumed")
            if q.family>=0:
                u = np.array(pi([q])[0])
                require(np.array_equal(u[~q.active],q.frozen[~q.active]),"non-target changed")
    return check


def gradients(trials):
    a,summary = labels([t.row for t in trials],0,0,"paired_h")
    batch = pack(trials,a)
    probe = Adapter(7902)
    report = {}
    for b in batch:
        f,x,z,mask,pick,adv,old,seat = b
        require(torch.isfinite(z).any(1).all() and (z.softmax(1)[~z.isfinite()]==0).all(),
                "illegal probability")
        for j in (0,1):
            idx = (seat==j)
            require(idx.any(),"missing participant")
            probe.zero_grad(set_to_none=True)
            terms(probe,b)[0][idx].mean().backward()
            g = probe.heads[f][-1].weight.grad
            require(torch.isfinite(g).all() and g.norm()>0,"no gradient")
            report[f"{FAMILIES[f]}-{j}"] = [int(idx.sum()),float(g.norm())]
        # Central difference at a high-signal output coordinate, double precision.
        head = copy.deepcopy(probe).double()
        bd = (f,*(t.double() if t.dtype==torch.float32 else t for t in b[1:]))
        terms(head,bd)[0].sum().backward()
        w = head.heads[f][-1].weight
        i = int(w.grad[0].abs().argmax())
        analytic = float(w.grad[0,i])
        with torch.no_grad():
            w[0,i]=1.e-5
            pos = float(terms(head,bd)[0].sum())
            w[0,i]=-1.e-5
            neg = float(terms(head,bd)[0].sum())
        approx = (pos-neg)/2.e-5
        require(abs(analytic-approx)<1.e-6,"finite difference")
        report["fd-"+FAMILIES[f]] = [analytic,approx]
    require(len(report)==9,"family coverage")
    def grad(size):
        probe.zero_grad(set_to_none=True)
        for b in batch:
            for i in range(0,len(b[1]),size):
                mini = (b[0],*(v[i:i+size] for v in b[1:]))
                (terms(probe,mini)[0].sum()/len(trials)).backward()
        return torch.cat([p.grad.flatten() for p in probe.parameters()])
    err = float((grad(10**6)-grad(7)).abs().max())
    require(err<2.e-6,"accumulation")
    # Fit exactly this tiny on-policy surrogate as a numerical test only.
    opt = torch.optim.Adam(probe.parameters(),lr=.002)
    before = stats(probe,batch)
    for _ in range(32):
        opt.zero_grad(set_to_none=True)
        sum(terms(probe,b)[0].sum() for b in batch).backward()
        opt.step()
    after = stats(probe,batch)
    require(after["surrogate"]>before["surrogate"]+1.e-5,"tiny-batch optimization")
    return dict(credit=summary,grad=report,max_accumulation_error=err,
                overfit_surrogate=[before["surrogate"],after["surrogate"]])


def run(out,native,workers,groups):
    host = verify_host()
    require(digest(contract())==PLAN["prior_interface"],"interface changed")
    runtime()
    p = frozen()
    tr = Learner("paired_h",7901)
    require(not {id(x) for x in p.net.parameters()}.intersection(
        id(x) for b in tr.opt.param_groups for x in b["params"]),"optimizer includes prior")
    pi = Policy(p,tr.net,"full")
    seen,err = Counter(),[]
    rows = []
    out.mkdir(parents=True,exist_ok=False)
    with checksum(native) as ck, Hosts(out/"hosts",workers) as pool:
        audit = audit_actor(pi,p,pool.hosts[0].mend,seen,err)
        audit.vocab = pool.hosts[0].vocab
        jobs = [Task(label(QA[i]),i,"qa","sample",6148,c)
                for i in range(groups) for c in range(K)]
        trials,speed = pool.collect(jobs,pi,keep=True,audit=audit)
        rows.extend(t.row for t in trials)
        print("QA sample",speed["events_s"],speed["targets"],dict(seen),flush=True)
        check = gradients(trials)
        print("QA math",check,flush=True)
        selected = jobs[::K]
        replay,_ = pool.collect(selected,Policy(p,None,"full"))
        require([r.row["trace"] for r in trials[::K]]==[r.row["trace"] for r in replay],
                "initial actor equivalence")
        rows.extend(t.row for t in replay)
        step = tr.update(trials)
        fixed(p)
        require(step["before"]!=step["after"] and step["initial"]["max_ratio_error"]<1.e-5,
                "PPO drift")
        # Resume a true second fresh batch with the same checkpoint and optimizer.
        resume = Learner("paired_h",7901)
        resume.restore(copy.deepcopy(tr.checkpoint()))
        nextjobs = [Task(label(QA[i]),i,"qa","sample",6641,c)
                    for i in range(groups,groups+3) for c in range(K)]
        newer,_ = pool.collect(nextjobs,pi,keep=True,audit=audit)
        rows.extend(t.row for t in newer)
        step2 = tr.update(newer)
        require(resume.update(newer)==step2,"optimizer resume")
        again,_ = pool.collect(selected,pi,audit=audit)
        rows.extend(t.row for t in again)
        for u,v in zip(replay,again):
            same_prefix(u.row,v.row)
            first_divergence(u.row,v.row)
        fixed(p)
        require(max(err)<3.e-5,"batch composition drift")
    data = dict(schema="live-credit-qa/1",host=host,actor=fingerprint(p.net),checksum=ck,
                trainable=sum(x.numel() for x in tr.net.parameters()),
                frozen=sum(x.numel() for x in p.net.parameters()),cuda=torch.cuda.is_initialized(),
                prior_parameter_updates=0,views=seen,max_abs_padding=max(err),math=check,
                update=step,resume_update=step2,resume_exact=True,first_replayed=len(selected),
                counters=reconcile(out/"hosts",rows),timing=speed,rows=rows)
    dump(out/"validation.json",data)
    print("PASS",data["counters"],max(err),flush=True)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--native",type=Path)
    arg.add_argument("--workers",type=int,default=4)
    arg.add_argument("--groups",type=int,default=8)
    run(**vars(arg.parse_args()))
