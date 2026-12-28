"""Compare independent local policies against a single-process reference on reserved seeds only."""
from campaign import *
from platform_duo import HIDE
from shared_duo import project,prior,runtime,np
from venue import Arenas,RunJob
from analyze import check
from seat_worker import WIRE,LIMIT,pack,unpack,answer
from evaluate_duo import actor,policy_id
from checks import checksum
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
import json,subprocess,sys,argparse,uuid


class Client:
    def __init__(self,d,run,seat,key,identity,policy,scripts):
        self.d,self.seat,self.seq=d,seat,0
        self.cmd=[sys.executable,"-B","-u",str(BASE/"seat_worker.py"),"--seat",str(seat),
                  "--model",key,"--out",str(run),"--identity",identity]
        self.hello=dict(protocol=WIRE,seat=seat,policy=policy,scripts=digest(scripts))
        self.latency=[]
        self.bytes=0

    def __enter__(self):
        self.errors=(self.d/f"agent-{self.seat}.log").open("xb")
        self.reader=ThreadPoolExecutor(max_workers=1)
        self.proc=None
        try:
            self.proc=subprocess.Popen(self.cmd,stdout=subprocess.PIPE,stdin=subprocess.PIPE,
                                       stderr=self.errors,creationflags=HIDE)
            require(self.read(150)==self.hello,"different model or incompatible fork")
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def read(self,seconds):
        line=self.reader.submit(self.proc.stdout.readline,4097).result(timeout=seconds)
        require(len(line)<=4096 and line.endswith(b"\n"),"missing or oversized worker reply")
        return json.loads(line)

    def decide(self,q):
        require(q.seat==self.seat,"wrong seat")
        t=perf_counter_ns()
        local=pack(q)
        d=dict(protocol=WIRE,seat=q.seat,seq=self.seq,local=local)
        if not self.seq:
            # Fail before reaching an actor on stale, misrouted or oversized inputs.
            for bad in (dict(d,seq=1),dict(d,seat=1-q.seat),dict(d,local=dict(local,seed=0))):
                try:
                    answer(bad,None,self.seat,self.seq)
                except RuntimeError:
                    continue
                raise RuntimeError("unexpected request accepted")
        line=json.dumps(d,separators=(",",":"),allow_nan=False).encode()+b"\n"
        require(len(line)<=LIMIT,"projection exceeds protocol")
        self.bytes+=len(line)
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        x=self.read(30)
        require(set(x)=={"index","seat","seq"} and type(x["index"]) is type(x["seat"]) is type(x["seq"]) is int
                and x["seq"]==self.seq and x["seat"]==q.seat and 0<=x["index"]<q.view.n,"stale reply")
        self.seq+=1
        self.latency.append((perf_counter_ns()-t)/1.e6)
        # Only transport an already-chosen local index through the native greedy adapter.
        # This indicator vector is never a policy distribution or stored as training data.
        decision=np.zeros(q.view.n,np.float32)
        decision[x["index"]]=1.
        return decision

    def __exit__(self,typ,exc,tb):
        p=self.proc
        try:
            if p:
                if not typ and p.poll() is None:
                    p.stdin.close()
                    require(p.wait(timeout=15)==0,"worker failed")
                elif not typ:
                    require(p.returncode==0,"worker stopped")
        finally:
            if p:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stdout.close()
                p.stdin.close()
            self.reader.shutdown(wait=True)
            self.errors.close()

    def summary(self):
        require(self.seq>0,"seat not exercised")
        return dict(seat=self.seat,calls=self.seq,projection_bytes=self.bytes,
                    latency_ms_p50_p95_p99=np.percentile(self.latency,[50,95,99]).tolist())


def compact(t):
    r=t.row
    check(r)
    require(not t.steps and r["split"]=="qa" and not r["retry"],"QA only")
    return {k:r[k] for k in ("index","seed","mode","trace","steps","actions","reason","highest_floor",
                              "highest_act","fights_won","elites_won","bosses_won","prompts")}


def probe(run,key,n,native):
    parse(key)
    identity,spec,build=contract()
    old=prior()
    original=actor(run,key,identity,old)
    policy=policy_id(run,key,identity,old)
    dest=run/("twin-"+key+"-"+uuid.uuid4().hex[:10])
    dest.mkdir(exist_ok=False,parents=True)
    jobs=[RunJob(QA_SEEDS[i],i,"qa","greedy",0) for i in range(n)]
    modes={}
    print("Diagnostic only",dest,flush=True)
    with checksum(native),ExitStack() as stack:
        clients=[stack.enter_context(Client(dest,run,i,key,identity,policy,spec["scripts"])) for i in range(2)]
        def two(qs):
            return [clients[q.seat].decide(q) for q in qs]
        for m in MODES:
            runs=[]
            for label,pi in (("reference",original),("two_process",two)):
                with Arenas(dest/(m+"-"+label),1,project,m) as env:
                    games,stats=env.collect(jobs,pi)
                runs.append(dict(label=label,rows=[compact(g) for g in games],native=env.summaries,
                                 timing=stats))
            require(runs[0]["rows"]==runs[1]["rows"] and runs[0]["native"]==runs[1]["native"],
                    "two processes diverged from the reference")
            modes[m]=runs
            print(m,len(jobs),"matching full traces",runs[1]["timing"]["events"],"decisions",flush=True)
    clients=[c.summary() for c in clients]
    require(sum(c["calls"] for c in clients)==sum(r[1]["timing"]["events"] for r in modes.values()),
            "client call count")
    dump(dest/"proof.json",dict(schema=WIRE,utc=now(),key=key,policy=policy,campaign=identity,
         clients=clients,results=modes,checks=["misrouted","stale","extra_field"],
         live=False,steam=False,transport="local stdio with a single native host",games_per_mode=n))
    print("PASS two isolated actors, same frozen policy. Offline only.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default="prior")
    p.add_argument("--runs",type=int,choices=range(1,81),default=4)
    p.add_argument("--native",type=Path)
    a=p.parse_args()
    runtime()
    probe(a.out.resolve(),a.model,a.runs,a.native)
