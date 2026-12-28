"""Pipelined process pool. Single writer per game. No speculative actions."""
from boot import require, dump
from rollout import Lane, Request
from contextlib import ExitStack
from time import perf_counter as clock
from collections import Counter
from pathlib import Path
import sys
import gc


class Pool:
    def __init__(self,out,workers):
        self.out=Path(out)
        require(1<=workers<=12,"host count")
        self.hosts=[Lane(self.out/f"host-{i}.log",i) for i in range(workers)]
        self.stack=ExitStack()
        self.active=[]
        self.summaries=[]

    def __enter__(self):
        self.out.mkdir(parents=True,exist_ok=False)
        try:
            for h in self.hosts:
                self.stack.enter_context(h)
            return self
        except BaseException:
            self.stack.__exit__(*sys.exc_info())
            raise

    def __exit__(self,typ,exc,tb):
        if typ is not None:
            dump(self.out/"incident.json",dict(reason=repr(exc),last=[h.last for h in self.hosts]))
        self.stack.__exit__(typ,exc,tb)
        if typ is None:
            self.summaries=[h.reconcile() for h in self.hosts]
            dump(self.out/"counters.json",self.summaries)

    def collect(self,jobs,policy,*,keep=False,audit=None,at_least=None):
        """Run either an exact list, or start new teams until a complete-event threshold.
        Updates are forbidden until the last live team is finished."""
        queue=iter(jobs)
        active={}
        done=[]
        read_s=host_send_s=infer_s=0.
        batches=Counter()
        tic=clock()
        finished=0
        def send(i,cmd):
            nonlocal host_send_s
            tick=clock()
            self.hosts[i].send(cmd)
            host_send_s+=clock()-tick
        def start(i):
            if at_least is not None and finished>=at_least:
                return
            task=next(queue,None)
            if task is not None:
                lane=self.hosts[i].play(task,keep=keep,audit=audit)
                active[i]=lane
                send(i,next(lane))
        for i in range(len(self.hosts)):
            start(i)
        while active:
            ready,queries=[],[]
            for i,lane in tuple(active.items()):
                tick=clock()
                f=self.hosts[i].receive()
                read_s+=clock()-tick
                try:
                    nxt=lane.send(f)
                except StopIteration as stop:
                    trial=stop.value
                    done.append(trial)
                    finished+=trial.row["accepted"]
                    del active[i]
                    start(i)
                    continue
                if isinstance(nxt,Request):
                    ready.append(i)
                    queries.append(nxt)
                else:
                    send(i,nxt)  # same frozen opening for all methods
            if queries:
                tick=clock()
                scores=policy(queries)
                infer_s+=clock()-tick
                batches[len(queries)]+=1
                for i,z in zip(ready,scores,strict=True):
                    send(i,active[i].send(z))
        elapsed=clock()-tic
        done.sort(key=lambda e:e.row["index"])
        require((at_least is None or finished>=at_least) and finished>0
                and finished==sum(k*v for k,v in batches.items()),"actor call count")
        eligible=sum(sum(map(sum,x.row["choices"])) for x in done)
        stats=dict(episodes=len(done),events=finished,eligible=eligible,
                   with_prefix=finished+sum(e.row["prefix_actions"] for e in done),
                   wall_s=elapsed,events_s=finished/elapsed,eligible_s=eligible/elapsed,
                   host_read_and_verify_s=read_s,host_send_s=host_send_s,infer_s=infer_s,
                   batches=batches)
        return done,stats
