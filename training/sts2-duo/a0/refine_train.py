"""Single-stream robustness study, separate results tree and optimizer states."""
from refine0 import *
from arena import Arenas,RunJob
from visible import project0
from agent0 import counters,fingerprint,sealed,torch
from learner0 import Learner
from restricted import restrict,Restricted
from experiment import Meter
from pilot import sample
from types import SimpleNamespace
from baseline import compare
import gc
import time


def credit_copy(trials,multiplier):
    """Transform only the credit passed to the original 1.6 term. Never edit raw action receipts."""
    require(multiplier in PARAM.values(),"unknown guard multiplier")
    if multiplier==1.6:
        return trials
    feed=[]
    for game in trials:
        effects=[[hit,guard*(multiplier/1.6),lost,gold,relic,hp]
                 for hit,guard,lost,gold,relic,hp in game.row["effects"]]
        feed.append(SimpleNamespace(row=dict(game.row,effects=effects),steps=game.steps))
    return feed


class ScopeLearner(Learner):
    def __init__(self,variant,interface,old):
        cfg=parameter_r(variant)
        super().__init__(cfg,REP,interface,old)
        # Restore the identical architecture at rollout, gradient, EMA and deployment time.
        restrict(self.net)
        restrict(self.ema)
        trainable=self.net.econ.train().requires_grad_(True)
        self.mopt=torch.optim.AdamW(trainable.parameters(),lr=cfg["lr_resources"],
                                    weight_decay=0.,eps=1.e-5,foreach=False)
        require(isinstance(self.net.econ,Restricted) and isinstance(self.ema.econ,Restricted) and
                all(p.requires_grad for p in trainable.parameters()) and
                not any(p.requires_grad for p in self.ema.parameters()),"optimizer not bound to branch")
        require({id(p) for p in trainable.parameters()}=={id(p) for g in self.mopt.param_groups
                for p in g["params"]},"stale optimizer parameters")

    def learn(self,trials,total):
        return super().learn(credit_copy(trials,self.cfg["guard_multiplier"]),total)


def train_r(variant,dest,main,token,panels,old,workers,ck):
    parent=main/"train"/MAIN
    root=model_dir(dest,variant)
    if (root/"final.json").is_file():
        policy_r(variant,token,dest,main,dest.parent)
        return
    tr=ScopeLearner(variant,token,old)
    root.mkdir(exist_ok=True,parents=True)
    init=dict(combat=fingerprint(tr.net.combat),resources=fingerprint(tr.net.econ),
              actor=fingerprint(tr.net),counts=counters(tr.net))
    require(init==load(parent/"init.json"),"supplement and main start with different weights")
    if not (root/"init.json").exists():
        dump(root/"init.json",init)
    require(init==load(root/"init.json"),"initial weights changed")
    print(now(),"TRAIN",variant,COUNT,"paired",flush=True)
    for start in groups():
        block=root/f"block-{start:02}"
        if block.exists():
            doc=read_chunk(block,token)
            tr.restore(block/"resume.pt")
            require(tr.epoch==start+GROUP and fingerprint(tr.ema)==doc["fingerprint"] and doc["variant"]==variant,
                    "resume mismatch")
            continue
        require(tr.epoch==start,"incorrect version")
        block.mkdir()
        begin=time.perf_counter()
        with Arenas(block/"native",workers,project0) as env,Meter(env) as meter:
            for e in epochs(start):
                indices=list(train_range(REP,e))
                jobs=[RunJob(panels["train"][i],i,"train","sample",CFG["sample_stream"],REP,0,e)
                      for i in indices]
                tasks,speed=sample(env,jobs,tr)
                rows=[t.row for t in tasks]
                require([r["index"] for r in rows]==indices and all(r["result"] in ("win","loss") for r in rows),
                        "invalid paired sample")
                if e==0:
                    compare(rows,read_rows(parent/"block-00/e00.jsonl.gz"))
                write_rows(block/f"e{e:02}.jsonl.gz",rows)
                desc=brief(rows)
                old_receipts=digest([x["effects"] for x in rows])
                stats=tr.learn(tasks,EP)
                require(old_receipts==digest([x["effects"] for x in rows]),"modified training records")
                dump(block/f"e{e:02}.json",dict(utc=now(),stats=stats,timing=speed,brief=desc,
                                              original_effects=old_receipts,variant=variant))
                print(now()[11:19],variant,e+1,tr.teams,tr.steps,desc["clears"],"W",round(desc["mean_wins"],2),
                      "F4",desc["four"],"elite",desc["elite"],"A2",desc["act2"],
                      "rate",round(speed["events_s"]),"update",round(stats["seconds"],2),flush=True)
                del tasks,rows
            jobs=[RunJob(label(QA[192+i]),i,"qa","greedy",0,REP,0,tr.epoch) for i in range(CFG["monitor"])]
            pi=tr.deploy(True)
            monitor,m_speed=env.collect(jobs,lambda qs:[pi([q])[0] for q in qs])
            preview=[g.row for g in monitor]
            write_rows(block/"monitor.jsonl.gz",preview)
        sealed(old)
        tr.save(block/"resume.pt")
        tr.save_ema(block/"monitor.pt")
        allrows=[r for i in epochs(start) for r in read_rows(block/f"e{i:02}.jsonl.gz")]+preview
        host=host_counts(block/"native",allrows)
        require(not torch.cuda.is_initialized(),"unexpected GPU")
        hashes={f.relative_to(block).as_posix():sha(f) for f in block.rglob("*") if f.is_file()}
        dump(block/"done.json",dict(interface=token,utc=now(),arm="focus",variant=variant,rep=REP,epoch=tr.epoch,
                checksum=ck,files=hashes,native=host,monitor=brief(preview),preview_speed=m_speed,
                fingerprint=fingerprint(tr.ema),hardware=meter.summary(),seconds=time.perf_counter()-begin))
        del allrows,preview,monitor
        gc.collect()
    require(tr.teams==COUNT and tr.epoch==EP,"training budget")
    post=dict(combat=fingerprint(tr.net.combat),resources=fingerprint(tr.net.econ))
    require(all(post[k]!=init[k] for k in post),"missing policy update")
    final=tr.save_ema(root/"final-ema.pt")
    dump(root/"final.json",dict(utc=now(),ema=final,interface=token,arm="focus",variant=variant,rep=REP,
                  epoch=tr.epoch,teams=tr.teams,steps=tr.steps,updates=tr.updates,post=post))
    print(now(),"FINISH",variant,final["fingerprint"],flush=True)
