"""Auxiliary registered intervention on card ranks only. No optimizer or search."""
from base import (OUT,HOME,REPS,PLAN,E,Path,require,load,dump,digest,sha,cases,validated,PICK)
from audit import eval_dir,session,row_ids,timing
from assign import same_prefix,first_divergence
from stats_two import count
from effects import contrast,score,table
from datetime import datetime,timezone
from contextlib import contextmanager
import argparse
import time
from collections import Counter

ARMS = ("paired_h","mc_h")
SPEC = dict(schema="silent-rank-probe/1",arms=list(ARMS),replicas=REPS,modes=E["modes"],
            reference="Final EMA, all first-pass dev jobs. No new training or selection.",
            source="Frozen prior plus the same inherited seat-local exact revisit coefficient",
            treatment="Keep all non-card scores. Reassign the multiset of trained card scores by frozen card rank.",
            coupling="Legal card Gumbel variates follow their original score, independently of their new identity.",
            inference="Single forward, single action, no outcome-dependent choices.",
            target="Original learned rank minus prior-order intervention. First divergence must be pick vs pick.",
            interval="Exploratory. Pair within team seed across three replicas. Never a blind test.",
            first=PLAN["preview"],last_exclusive=PLAN["dev"])


def declared(out):
    return dict(parent=load(out/"registration.json")["interface"],plan=SPEC,source=sha(__file__))


def register(out):
    validated(out,live=False)
    where = out/"rank"
    require(not list((out/"eval").glob("*/*/done.json")),"register before primary eval")
    where.mkdir(parents=True,exist_ok=False)
    obj = declared(out)
    dump(where/"registration.json",dict(utc=datetime.now(timezone.utc).isoformat(),
                                      identity=obj,interface=digest(obj)))
    print("Registered supplementary order intervention",digest(obj))


def validate(out):
    doc = load(out/"rank/registration.json")
    require(doc["identity"]==declared(out) and digest(doc["identity"])==doc["interface"],
            "ranking intervention drift")
    return doc


def order(z,prior,active):
    import numpy as np
    cards = np.flatnonzero(active)
    orig = cards[np.argsort(-z[cards],kind="stable")]
    base = cards[np.argsort(-prior[cards],kind="stable")]
    perm = np.arange(len(z))
    perm[base] = orig
    require(np.array_equal(np.sort(z),np.sort(z[perm])) and
            np.array_equal(z[~active],z[perm][~active]),"changed card score mass")
    return perm


class Reorder:
    def __init__(self,actor):
        self.actor = actor
        self.probes = Counter()

    @property
    def calls(self):
        return self.actor.calls

    def __call__(self,qs):
        import numpy as np
        scores = self.actor(qs)
        for i,q in enumerate(qs):
            if q.family!=1:
                continue
            z = scores[i]
            p = order(z,q.frozen,q.active)
            q.cached = (*q.cached,p,z.copy())
            scores[i] = z[p]
            self.probes["prompts"]+=1
            self.probes["permuted"]+=int(not np.array_equal(z,z[p]))
        return scores


@contextmanager
def rank_coupling(probes):
    """This separate evaluation process changes the sampler class only inside
    the context. The original adapter, logs and main experiments stay immutable."""
    import streams
    import numpy as np
    original = streams.Noise

    class Coupled(original):
        def draw(self,q):
            u = super().draw(q)
            if q.family!=1:
                return u
            p,z = q.cached[-2:]
            up = u[p] if self.t.method=="sample" else 0.
            # Same candidate-score and shock pairs. Only their card names change.
            a = z.astype(np.float64)+u
            b = z[p].astype(np.float64)+up
            ix,iy = int(a.argmax()),int(b.argmax())
            require(np.array_equal(b,a[p]) and q.active[ix]==q.active[iy] and
                    (q.active[ix] or ix==iy),"card take/skip status changed on identical screen")
            probes["mass_checked"]+=1
            probes["picks"]+=int(q.active[ix])
            probes["choice_changed"]+=int(ix!=iy)
            return up

    streams.Noise = Coupled
    try:
        yield
    finally:
        streams.Noise = original


def toy():
    import numpy as np
    from types import SimpleNamespace
    from streams import Noise
    import streams
    rng = np.random.default_rng(899)
    tests = Counter()
    with rank_coupling(tests):
        for n in (2,3,4,9):
            for method in ("greedy","sample"):
                for i in range(128):
                    task = SimpleNamespace(method=method,cell=0,split="qa",root=222,index=i)
                    active = rng.random(n)>.4
                    active[-1] = True
                    active[0] = False
                    z,prior = rng.standard_normal((2,n))
                    perm = order(z,prior,active)
                    q = SimpleNamespace(family=1,seat=i%2,view=SimpleNamespace(n=n),
                                        active=active,cached=(perm,z))
                    u = streams.Noise(task).draw(q)
                    u0 = Noise(task).draw(q)
                    require(np.allclose((z+u0)[perm],z[perm]+u),"Gumbel permutation")
    require(Noise is streams.Noise and tests["mass_checked"]==1024 and tests["choice_changed"]>0,
            "rank sampler scope")
    print("PASS",dict(tests))


def comparisons(a,b):
    diff = 0
    for x,y in zip(a,b,strict=True):
        same_prefix(x,y)
        require(any(t[1]==1 for t in x["targets"])==any(t[1]==1 for t in y["targets"]),
                "different chance to encounter first card offer")
        if first_divergence(x,y) is not None:
            m,n = next((m,n) for m,n in zip(x["menu"],y["menu"]) if m!=n)
            require(m["kind"]=="CARD_REWARD" and all(
                    s["choices"][s["selected"]].startswith(PICK) for s in (m,n)),
                    "not a change of card identity")
            diff+=1
    return diff


def run(out,workers,native):
    from experiment import deployment,collect,Meter,jobs
    from residual import runtime,frozen,fixed,fingerprint
    from streams import Hosts
    from checks import checksum
    from audit_two import reconcile
    interface,panels = validated(out)
    reg = validate(out)
    runtime()
    prior = frozen()
    with checksum(native) as ck:
        for method in E["modes"]:
            for case in cases():
                name,arm,rep,variant = case
                if arm not in ARMS or name!=f"{arm}-{rep}":
                    continue
                original = eval_dir(out,name,method)
                folder = out/"rank"/method/name
                if (folder/"done.json").exists():
                    continue
                actor,ema = deployment(out,case,prior,interface)
                src = load(original/"done.json")
                require(src["ema"]==ema and src["rows_sha256"]==sha(original/"rows.json"),
                        "original checkpoint or logs changed")
                pi = Reorder(actor)
                req = jobs("dev",panels["dev"],PLAN["preview"],PLAN["dev"],method)
                tic = time.perf_counter()
                print("START",method,name,flush=True)
                with rank_coupling(pi.probes),Hosts(folder/"hosts",workers) as pool, Meter(pool) as meter:
                    trials,speed = collect(pool,req,pi)
                fixed(prior)
                rows = [t.row for t in trials]
                n = comparisons(rows,load(original/"rows.json"))
                probes = pi.probes
                require(probes["prompts"]==probes["mass_checked"]==sum(
                        t[1]==1 for r in rows for t in r["targets"]),"unchecked card menu")
                dump(folder/"rows.json",rows)
                log = dict(interface=reg["interface"],name=name,method=method,ema=ema,
                           prior=fingerprint(prior.net),checksum=ck,timing=speed,probes=dict(probes),
                           wall_s=time.perf_counter()-tic,telemetry=meter.summary(),changed=n,
                           rows_sha256=sha(folder/"rows.json"),summary=count(rows),
                           utc=datetime.now(timezone.utc).isoformat(),counters=reconcile(folder/"hosts",rows))
                dump(folder/"done.json",log)
                print("DONE",method,name,n,"changed",log["summary"]["wins"],"wins",dict(probes),flush=True)


def summarize(out,dest=None):
    interface,panels = validated(out,live=False)
    reg = validate(out)
    totals = Counter()
    data = {}
    for method in E["modes"]:
        for arm in ARMS:
            groups,metrics,probes = [],[],Counter()
            for rep in REPS:
                name = f"{arm}-{rep}"
                d = out/"rank"/method/name
                ref = eval_dir(out,name,method)
                doc,prior = load(d/"done.json"),load(ref/"done.json")
                require(doc["interface"]==reg["interface"] and doc["prior"]==PLAN["prior_actor"]
                        and doc["ema"]==prior["ema"] and doc["name"]==name and doc["method"]==method
                        and sha(d/"rows.json")==doc["rows_sha256"] and sha(ref/"rows.json")==prior["rows_sha256"]
                        and prior["interface"]==interface,"probe identity")
                rows,original = load(d/"rows.json"),load(ref/"rows.json")
                row_ids(rows,panels["dev"],PLAN["preview"],PLAN["dev"]-PLAN["preview"],"dev",method)
                timing(doc["timing"],rows)
                totals.update(session(d,doc,rows,reg["interface"]))
                n = comparisons(rows,original)
                p = Counter(doc["probes"])
                require(n==doc["changed"] and digest(count(rows))==digest(doc["summary"]) and
                        p["prompts"]==p["mass_checked"]==sum(
                        t[1]==1 for r in rows for t in r["targets"]) and
                        p["choice_changed"]>=n,"probe mismatch")
                groups.append((rep,rows,original))
                probes.update(p)
                metrics.append(dict(rep=rep,wins=doc["summary"]["wins"],changed=n,probes=dict(p)))
            stat,examples = contrast(groups,"pick")
            data[method+"_"+arm]=dict(stat=stat,probes=dict(probes),replicas=metrics,examples=examples)
    result = dict(interface=reg["interface"],conditions=data,native=dict(totals))
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"rank.json",result)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","test","run","audit"))
    p.add_argument("--native",type=Path)
    p.add_argument("--workers",type=int,default=4,choices=range(1,9))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--dest",type=Path)
    a = p.parse_args()
    if a.action=="register":
        register(a.out)
    if a.action=="test":
        toy()
    if a.action=="run":
        run(a.out,a.workers,a.native)
    if a.action=="audit":
        result = summarize(a.out,a.dest)
        print(result["native"])
        for k,v in result["conditions"].items():
            print(k,v["stat"]["delta"],v["stat"]["types"])
