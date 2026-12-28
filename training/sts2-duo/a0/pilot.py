"""Small implementation & optimisation trial on the reserved QA split. Never a benchmark."""
from common0 import *
from arena import RunJob,Arenas
from visible import project0
from objectives import Receipts
from agent0 import runtime,prior,counters,fingerprint,sealed
from learner0 import Learner
from checks import checksum
import psutil
import argparse

BASE=dict(combat=True,powers=True,resources=True,focus=True,aux=True,
          lr_encoder=.000025,lr_state=.0009,lr_readout=.002,lr_resources=.004,kl=.025,
          grad_clip=.5,clip=.20,entropy=.001,ema=.70,batch=384,micro=64,menu_batch=128,
          passes=2,menu_passes=3)


def sample(env,jobs,tr):
    rec=Receipts()
    games,time=env.collect(jobs,tr.deploy(),keep=True,audit=rec)
    rec.attach(games)
    return games,time


def test(path,workers,epochs,teams,native_path,cfg):
    runtime()
    old=prior()
    tr=Learner(cfg,9110,"QA",old)
    print(counters(tr.net),flush=True)
    with checksum(native_path) as ck,Arenas(path/"hosts",workers,project0) as env:
        for epoch in range(epochs):
            jobs=[RunJob(label(QA[192+(epoch*teams+k)%64]),k+epoch*teams,"qa","sample",7344,0,0,epoch)
                 for k in range(teams)]
            games,speed=sample(env,jobs,tr)
            stats=tr.learn(games,epochs)
            rows=[r.row for r in games]
            write_rows(path/f"train{epoch:02}.jsonl.gz",rows)
            dump(path/f"learn{epoch:02}.json",dict(**stats,speed=speed))
            print("epoch",epoch+1,brief(rows),"flow",round(speed["events_s"],1),
                  "update",round(stats["seconds"],2),stats["combat"]["steps"],stats["menu"]["steps"],
                  "KL",round(stats["combat"]["kl"],4),round(stats["menu"]["kl"],4),
                  "mem",psutil.virtual_memory().available//2**20,flush=True)
        tr.save(path/"train.pt")
        dump(path/"ema.json",tr.save_ema(path/"ema.pt"))
        test=[RunJob(label(QA[192+i]),i,"qa","greedy",0) for i in range(20)]
        games,speed=env.collect(test,tr.deploy(True))
        rows=[r.row for r in games]
        print("diagnostic",brief(rows))
        write_rows(path/"diagnostic.jsonl.gz",rows)
    sealed(old)


if __name__=="__main__":
    x=argparse.ArgumentParser()
    x.add_argument("out",type=Path)
    x.add_argument("--workers",type=int,default=3)
    x.add_argument("--teams",type=int,default=12)
    x.add_argument("--epochs",type=int,default=6)
    x.add_argument("--native",type=Path)
    x.add_argument("--cfg",type=Path)
    a=x.parse_args()
    test(a.out,a.workers,a.epochs,a.teams,a.native,BASE if not a.cfg else load(a.cfg))
