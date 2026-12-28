"""Short first-fight engineering checks on reserved QA seeds, never a score."""
from pathlib import Path
import argparse
import copy
import json
from time import perf_counter as now
from project import HERE, verify_host, require, dump, load
from resources import gpu, sample, cuda_guard


def main(args):
    import numpy as np
    before = cuda_guard() if args.device=="cuda" else sample(gpu())
    from battle import FirstFight
    from duo_eval import QA, label
    from spire.schema import Table as T, ActionCol as A, CardCol as C, SeatCol as S, Zone
    from tokens import project
    from model import torch, runtime, fingerprint, pack, policy_terms
    from learner import PPO,load_actor,sync
    runtime()
    if args.device=="cuda":
        require(torch.cuda.is_available(), "CUDA required")
        torch.cuda.set_per_process_memory_fraction(.10)
    args.out.mkdir(parents=True,exist_ok=False)
    cfg = load(HERE/"config.json")
    report = dict(config=cfg,device=args.device,torch=torch.__version__,before=before,host=verify_host())
    learner = PPO(cfg,args.device)
    report["params"] = learner.counts
    print("started",report["params"],flush=True)
    ctrl = dict(hidden=0,positive=0)
    def audit(f,seat,v,bind,logits,policy):
        if ctrl["hidden"] >= 64: return
        cards = f.table(T.CARDS)
        other = (cards[:,C.SEAT]!=seat)&(cards[:,C.ZONE]==Zone.HAND)
        if not other.any(): return
        m = copy.copy(f)
        m.tables = list(f.tables)
        changed = cards.copy()
        changed[other,C.CARD_ID] += 211
        changed[other,C.ENERGY_COST] += 33
        changed[other,C.POS] += 100
        m.tables[T.CARDS] = np.concatenate((changed[other][::-1],changed))
        actions = f.actions[f.actions[:,A.SEAT]==seat].copy()
        refs = actions[:,A.SRC_TABLE]==T.CARDS
        actions[refs,A.SRC_ROW] += int(other.sum())
        m.tables[T.ACTIONS] = actions
        test, mapping = project(m,seat)
        require(np.array_equal(v.cats,test.cats) and np.array_equal(v.nums,test.nums)
                and np.array_equal(v.public,test.public) and np.array_equal(logits,policy(test))
                and mapping==tuple(range(len(bind))),"privacy/offset test")
        ctrl["hidden"] += 1
        m.tables[T.SEATS]=f.table(T.SEATS).copy()
        m.tables[T.SEATS][seat,S.HP]-=1
        pos,_=project(m,seat)
        require(not np.array_equal(v.public,pos.public) and not np.array_equal(logits,policy(pos)),
                "positive control")
        ctrl["positive"] += 1

    with FirstFight(args.out/"host.log") as env:
        initial = learner.deploy()
        tic = now()
        episodes = [env.run(label(QA.start+i),i,"qa",initial,False,1222,audit=audit)
                    for i in range(args.runs)]
        report["collection_s"] = now()-tic
        report["cases"] = [x.row for x in episodes]
        require(ctrl["hidden"] == ctrl["positive"] > 0, "missing privacy checks")
        report["counterfactuals"] = ctrl
        replay = env.run(label(QA.start),0,"qa",initial,False,1222)
        require(replay.row["trace"]==episodes[0].row["trace"],"non-reproducible reset")
        first_greedy = env.run(label(QA.start),0,"qa",initial,True,0)
        require(first_greedy.row["opening"]==episodes[0].row["opening"],"prefix changed")
        allsteps = [x for t in episodes for x in t.steps]
        batch = pack(allsteps[:64],args.device)
        with torch.no_grad():
            lp,_,raw = policy_terms(learner.actor,batch)
            require(float((lp-batch[-1]).abs().max())<2e-4,"padding")
            require((raw.softmax(-1)[~batch[4]]==0).all().item(),"masked action")
            v = next(x.view for x in allsteps if x.view.n>1)
            logits = initial(v)
            perm = copy.deepcopy(v)
            perm.cats[-v.n:] = perm.cats[-v.n:][::-1].copy()
            perm.nums[-v.n:] = perm.nums[-v.n:][::-1].copy()
            require(np.allclose(logits,initial(perm)[::-1],atol=2e-5),"row permutation")
        h0 = fingerprint(learner.actor)
        report["first_update"] = learner.update(episodes)
        require(h0!=fingerprint(learner.actor) and report["first_update"]["grad_actor"]>0
                and report["first_update"]["grad_critic"]>0, "no gradients")
        learner.save(args.out/"state.pt")
        export = learner.export(args.out/"ema.pt")
        exported,_ = load_actor(args.out/"ema.pt")
        require(export["actor_sha256"]==fingerprint(exported.net),"actor round-trip")
        # The second segment is newly collected and used only for the restart equality test.
        more = [env.run(label(QA.start+args.runs+i),args.runs+i,"qa",learner.cpu,False,1222)
                for i in range(4)]
        report["second_update"] = learner.update(more)
        comparison = [fingerprint(m) for m in (learner.actor,learner.critic,learner.ema)]
        learner.restore(args.out/"state.pt")
        learner.update(more)
        report["resume_identical"] = comparison == [fingerprint(m) for m in
                                                       (learner.actor,learner.critic,learner.ema)]
        require(report["resume_identical"],"resume mismatch")
        # Memorize an explicit local action on a QA observation only. Never export these weights.
        x = next(x for x in allsteps if x.view.n>=4)
        b = pack([x],args.device)
        nlls = []
        print("fit_target", x.index, x.view.cats[-x.view.n:].tolist(),
              x.view.nums[-x.view.n:,2].tolist(),flush=True)
        for j in range(128):
            learner.opt.zero_grad(set_to_none=True)
            loss = -policy_terms(learner.actor,b)[0].mean()
            nlls.append(loss.item())
            loss.backward()
            learner.opt.step()
            if j+1 in (1,10,20,40,64,96,128):
                print("qa_fit",j+1,nlls[-1],flush=True)
        report["fit_nll_curve"] = nlls
        dump(args.out/"qa.partial.json",report)
        require(nlls[-1]<.4*nlls[0],"single observation fitting failure")
        report["qa_only_nll"] = [nlls[0],nlls[-1]]
        sync(args.device)
        if args.device=="cuda":
            report["gpu_peak_mib"] = [torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]
    report["after"] = sample(gpu())
    dump(args.out/"qa.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("config","cases","host")},indent=2))
    print("PASS: masked PPO, no partner hand leakage on tested views, first fight replay, fit and resume")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--runs",type=int,default=8)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    main(p.parse_args())
