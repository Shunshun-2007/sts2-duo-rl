"""Real diagnostic seeds, including reset/seat pairing, loss, optimizer, and zero-residual parity checks."""
from pick_study import *
from copy import deepcopy


def reject(f):
    try:
        f()
    except RuntimeError:
        return
    raise RuntimeError("malformed data accepted")


def validate_qa(a,plan):
    root = a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    parent = prior()
    net,_ = load_actor(a.parent/"train"/BASELINE/"final-ema.pt",plan["campaign"],parent,plan["parent"])
    pi = Shared(parent,net)
    init = fingerprint(pi.net)
    zero = Delta()
    with Arenas(root/"paired"/"native",a.workers,project,"Standard") as env:
        rows, batch, speed, margin = collect(env,pi,zero,"qa",range(3),STREAMS[0],0)
    verify_native(root/"paired",rows,env.summaries)
    require(len(batch)==12 and len(margin)>0, "QA needs nonempty menus")
    print("observations",sum(r["steps"] for r in rows),"choices",len(margin),np.percentile(margin,[25,50,90]))
    reject(lambda: credit(rows[:-1],"within"))
    for field in ("lane","priority","initial","version","split"):
        bad = [dict(r) for r in rows]
        bad[0][field] = {"lane":1,"initial":"3"*64,"version":7,"priority":1,"split":"test"}[field]
        reject(lambda: credit(bad,"within"))
    proof = dict(scope="local Standard A10, diagnostic teams only",identity=digest(plan),sampled=len(rows),
                 steps=sum(r["steps"] for r in rows),choices=len(margin),
                 gap_quartiles=np.percentile(margin,[25,50,75]).tolist(), methods={})
    for method in METHODS:
        tr = Fit(method)
        first = tr.learn(rows,batch)
        require(first["varying"] and first["updates"]>0 and first["grad"]>0 and
                fingerprint(tr.net)!=fingerprint(zero), "no update")
        tr.save(root/(method+".pt"),proof["identity"])
        state = Fit(method)
        state.restore(root/(method+".pt"),proof["identity"])
        require(state.net.pack()==tr.net.pack() and state.ema.pack()==tr.ema.pack() and
                state.epoch==tr.epoch==1, "diagnostic resume")
        m = Delta.load(tr.ema.pack())
        changed = deepcopy(m.pack())
        changed["card"][-1]+=1
        reject(lambda: Delta.load(changed))
        # Reversing candidate order should only reverse the vector of residuals.
        ids,x,b,j,s = next(s for team in batch for s in team)
        t = m(torch.from_numpy(ids),torch.from_numpy(x))
        reverse = m(torch.from_numpy(ids[::-1].copy()),torch.from_numpy(x[::-1].copy()))
        require(torch.allclose(t,reverse.flip(0),atol=1.e-6),"permutation")
        proof["methods"][method] = {k:first[k] for k in ("grad","updates","kl","varying","eligible","groups")}
        print(method,proof["methods"][method],flush=True)
    require(credit(rows,METHODS[0])[0]!=credit(rows,METHODS[1])[0], "credit estimators did not separate")
    # Perturb outcomes outside the group. Only the across-seed estimator should change in this group.
    other = [dict(r) for r in rows]
    other[-1]["fights_won"] += 1
    require(credit(rows,"within")[0][:4]==credit(other,"within")[0][:4] and
            credit(rows,"across")[0][:4]!=credit(other,"across")[0][:4], "inter-group leakage")
    # With a constant outcome both estimators vanish, even if the groups still have many menu choices.
    flat = [dict(r, result="loss", highest_act=1, fights_won=3, elites_won=0, bosses_won=0) for r in rows]
    require(all(not any(credit(flat,method)[0]) for method in METHODS), "false credit")
    proof["control_checks"] = ["cross-group perturbation","constant outcome"]
    with Arenas(root/"parent"/"native",1,project,"Standard") as env:
        games,_ = env.collect([RunJob(QA_SEEDS[i],i,"qa","greedy",0) for i in range(3)],pi)
    reference = [t.row for t in games]
    verify_native(root/"parent",reference,env.summaries)
    with Arenas(root/"greedy"/"native",1,project,"Standard") as env:
        greedy,_,_,_ = collect(env,pi,zero,"qa-reference",range(3))
    verify_native(root/"greedy",greedy,env.summaries)
    require([r["trace"] for r in reference]==[r["trace"] for r in greedy], "zero changed baseline")
    proof.update(greedy=len(greedy),greedy_steps=sum(r["steps"] for r in greedy),
                 zero_matches=[r["trace"] for r in greedy],parent_unchanged=fingerprint(pi.net)==init)
    sealed(parent)
    require(proof["parent_unchanged"] and not torch.cuda.is_initialized(), "parent or backend")
    dump(root/"proof.json",proof)
    print("PASS",proof)
