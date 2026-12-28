"""Local, synchronous, team-event PPO. Run train.py --help for entry points."""
from pathlib import Path
from time import perf_counter as clock
import argparse
import json
import os
import platform
import sys
import time
import traceback

from project import (HERE, ROOT, DIST, require, interface, digest, dump, load, sha, append, verify_host)
from resources import Monitor, gpu, sample, brief, cuda_guard
from metrics import compare, summary
from duo_eval import make_panel, verify_panel

EVAL_STREAM = 859691
TRAIN_STREAM = 677389


def log(tag, **data):
    print(tag,json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")),flush=True)


def panel_for(cfg):
    return make_panel(cfg["panel_namespace"],cfg["train_size"],cfg["dev_size"],cfg["test_size"])


def validate_cfg(cfg):
    require(0 < cfg["dev_preview"] < cfg["dev_size"] and cfg["train_size"]>cfg["updates"],
            "insufficient panel")
    require(cfg["rollout"] >= cfg["minibatch"] >= cfg["microbatch"] > 0, "batch sizes")
    require(0 < cfg["gae_lambda"] <= 1 and 0<=cfg["ema_decay"]<1
            and cfg["ppo_epochs"]>=1 and cfg["updates"]>0 and cfg["dev_every"]>0, "invalid config")


def eval_set(env, cpu, panel, cfg, stage, mode, label, out):
    from model import fingerprint
    require(mode in ("greedy","sample") and stage in ("preview","heldout"),"scope")
    ident = fingerprint(cpu.net)
    name = f"{stage}-{label}-{mode}"
    dest = out/"eval"/(name+".json")
    dev = panel["partitions"]["dev"]
    indexes = (range(cfg["dev_preview"]) if stage=="preview" else range(cfg["dev_preview"],len(dev)))
    path = dest.with_suffix(".partial.jsonl")
    base = dict(scope=stage,method=mode,checkpoint=label,weights=ident,
                interface=digest(interface()),panel=panel["sha256"],sampling_root=EVAL_STREAM)
    if dest.is_file():
        d = load(dest)
        require(all(base[k]==d[k] for k in base) and len(d["rows"])==len(indexes),"stale evaluation")
        return d
    rows = []
    # Resume only whole valid judgments. A fault is separately logged and invalidates publication.
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(raw)
            i = indexes[len(rows)]
            require(entry["id"] == digest(base) and entry["row"]["seed"] == dev[i],"eval resume drift")
            rows.append(entry["row"])
    log("eval_start",name=name,remaining=len(indexes)-len(rows))
    for i in indexes[len(rows):]:
        row = env.run(dev[i],i,"dev",cpu,mode=="greedy",EVAL_STREAM,keep=False).row
        append(path,dict(id=digest(base),row=row))
        rows.append(row)
        if len(rows)%64 == 0:
            log("eval_progress",name=name,teams=len(rows))
    result = dict(**base,rows=rows,summary=summary(rows))
    dump(dest,result)
    log("eval_done",name=name,n=len(rows),wins=result["summary"]["first_wins"],
        mean_hp=round(result["summary"]["end_team_hp"],2))
    return result


def peak(torch, device):
    if device=="cpu":
        return dict(allocated_mib=0.,reserved_mib=0.)
    return dict(allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def checkpoint_name(n):
    return "init" if n==0 else f"ema-{n:03}"


def train_loop(env, monitor, learner, cfg, panel, out, args, torch):
    state = out/"resume.pt"
    if state.exists():
        learner.restore(state)
        log("resumed",epoch=learner.epoch,episodes=learner.episodes)
    else:
        learner.save(state)
        learner.export(out/"init.pt")
    if learner.epoch==0:
        eval_set(env,learner.deploy(ema=True),panel,cfg,"preview","greedy","init",out)
    # An interrupted preview can be recomputed from the checkpoint.
    elif learner.epoch % cfg["dev_every"]==0:
        label = checkpoint_name(learner.epoch)
        learner.export(out/(label+".pt"))
        eval_set(env,learner.deploy(ema=True),panel,cfg,"preview","greedy",label,out)
    seeds=panel["partitions"]["train"]
    while learner.epoch < cfg["updates"]:
        if (out/"STOP_AFTER_BATCH").exists():
            log("paused_by_file",epoch=learner.epoch)
            return False
        if learner.device=="cuda" and monitor.points:
            p=monitor.points[-1]
            if p["commit_free"]<480 or p.get("gpu_c",0)>=86 or p.get("vram_free",8192)<220:
                log("paused_low_headroom",epoch=learner.epoch,sample=p)
                return False
        run_tag = learner.epoch+1
        t = clock()
        begin_telemetry = len(monitor.points)
        if learner.device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        behavior = learner.deploy()
        snapshot = learner.episodes
        n = 0
        trialset=[]
        while n < cfg["rollout"]:
            i = snapshot+len(trialset)
            require(i<len(seeds),"train panel exhausted")
            ep=env.run(seeds[i],i,"train",behavior,False,TRAIN_STREAM+cfg["init"])
            n += len(ep.steps)
            trialset.append(ep)
        rows=[ep.row for ep in trialset]
        sample_end=clock()
        info=learner.update(trialset)
        end=clock()
        require(learner.epoch==run_tag and learner.episodes==snapshot+len(rows),"incorrect batch")
        data=summary(rows)
        require(data["combat_events"]==n,"decision mismatch")
        perf=dict(collect_s=sample_end-t,train_s=end-t,combat_sps=n/(end-t),
                  eligible_sps=data["eligible"]/(end-t),gpu=peak(torch,learner.device),
                  telemetry=brief(monitor.points[begin_telemetry:]))
        dump(out/"batches"/f"batch-{run_tag:03}.json",dict(epoch=run_tag,start_index=snapshot,
             performance=perf,summary=data,optimization=info,rows=rows))
        learner.save(state)
        log("batch",epoch=run_tag,total_events=learner.accepted,free=learner.eligible,
            teams=len(rows),wins=data["first_wins"],hp=round(data["end_team_hp"],1),
            sps=round(perf["combat_sps"],1),learn=round(info["update_s"],3),
            kl=round(info["approx_kl"],6),grad=round(info["grad_actor"],4),
            **perf["gpu"])
        del trialset,ep
        if run_tag%cfg["dev_every"]==0 or run_tag==cfg["updates"]:
            label=checkpoint_name(run_tag)
            learner.export(out/(label+".pt"))
            eval_set(env,learner.deploy(ema=True),panel,cfg,"preview","greedy",label,out)
    learner.export(out/"last-raw.pt",ema=False)
    learner.export(out/"final-ema.pt")
    return True


def evaluate(env, panel, cfg, out):
    from learner import load_actor
    ret = {}
    for mode in ("greedy","sample"):
        data=[]
        for tag in ("init","final-ema"):
            actor,checkpoint = load_actor(out/(tag+".pt"))
            require(checkpoint["cfg"]==cfg,"evaluation checkpoint mismatch")
            data.append(eval_set(env,actor,panel,cfg,"heldout",mode,tag,out))
        d = compare(*data)
        ret[mode]=dict(before=data[0]["summary"],after=data[1]["summary"],pair=d)
        log("heldout",method=mode,**d)
    dump(out/"matched.json",ret)


def main(args):
    out=args.out.resolve()
    if args.resume or args.evaluate_only:
        cfg=load(out/"config.json")
        panel=verify_panel(load(out/"panel.json"))
        meta=load(out/"run.json")
        require(panel==panel_for(cfg) and meta["interface"]==interface() and meta["config_hash"]==digest(cfg),
                "incompatible run")
    else:
        cfg=load(args.config)
        if args.init is not None: cfg["init"]=args.init
        if args.updates is not None: cfg["updates"]=args.updates
        panel=panel_for(cfg)
    validate_cfg(cfg)
    dev=args.device
    before=cuda_guard() if dev=="cuda" else sample(gpu())
    host=verify_host()
    from battle import FirstFight
    from learner import PPO
    from model import runtime,torch
    import numpy as np
    runtime()
    if dev=="cuda":
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.cuda.set_per_process_memory_fraction(.10)
    if not (args.resume or args.evaluate_only):
        out.mkdir(parents=True,exist_ok=False)
        for d in ("batches","eval","sessions"): (out/d).mkdir()
        dump(out/"config.json",cfg)
        dump(out/"panel.json",panel)
        dump(out/"run.json",dict(config_hash=digest(cfg),panel=panel["sha256"],interface=interface(),
             sources={x.name:sha(x) for x in HERE.glob("*.py")},host=host))
    tag=str(time.time_ns())
    session=out/"sessions"/tag
    session.mkdir()
    meta=dict(initial=before,device=dev,torch=torch.__version__,python=sys.version.split()[0],
              numpy=np.__version__,platform=platform.system(),start=time.time(),evaluate_only=args.evaluate_only,
              gpu=torch.cuda.get_device_name(0) if dev=="cuda" else None,
              driver_cuda=torch.version.cuda,source_hashes={p.name:sha(p) for p in HERE.glob("*.py")})
    dump(session/"start.json",meta)
    env=FirstFight(session/"host.log")
    monitor=None
    log("begin",init=cfg["init"],device=dev,torch=torch.__version__,run=out.name,headroom=before)
    try:
        with env, Monitor(env.child) as monitor:
            if not args.evaluate_only:
                learner=PPO(cfg,dev)
                log("model",**learner.counts)
                meta["params"]=learner.counts
                ready=train_loop(env,monitor,learner,cfg,panel,out,args,torch)
                meta.update(epoch=learner.epoch,episodes=learner.episodes,events=learner.accepted,
                            eligible=learner.eligible,training_finished=ready)
                if not ready: return
            if args.evaluate_only or not args.no_eval:
                evaluate(env,panel,cfg,out)
        meta["clean"]=True
    except BaseException as exc:
        fault=dict(when=time.time(),last=env.last,problem=repr(exc),traceback=traceback.format_exc())
        dump(session/"fault.json",fault)
        raise
    finally:
        meta["finish"]=time.time()
        if monitor:
            meta["telemetry"]=brief(monitor.points)
            dump(session/"resources.json",monitor.points)
        dump(session/"finish.json",meta)
    log("done",run=out.name,elapsed_s=round(meta["finish"]-meta["start"],2))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--config",type=Path,default=HERE/"config.json")
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--init",type=int)
    a.add_argument("--updates",type=int)
    a.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a.add_argument("--no-eval",action="store_true",help="postpone the fixed final holdout comparison")
    exclusive=a.add_mutually_exclusive_group()
    exclusive.add_argument("--resume",action="store_true")
    exclusive.add_argument("--evaluate-only",action="store_true")
    main(a.parse_args())
