"""Continue all unaffected registered conditions without writing to the rejected
host directory. Re-check its separate reproduction before combining any results."""
from rank_probe import (ARMS,E,PLAN,REPS,OUT,Path,Reorder,rank_coupling,validate,
                        eval_dir,cases,validated,require,load,sha,dump,comparisons,
                        count,datetime,timezone,time,digest,row_ids,timing,session,
                        Counter,contrast,same_prefix,first_divergence)
import argparse
from audit_two import reconcile


def special(method,name):
    return method=="greedy" and name=="paired_h-4803"


def directory(out,method,name):
    d = out/"rank"/method/name
    if special(method,name) and not (d/"done.json").exists():
        return out/"rank-check"
    return d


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
                if special(method,name) or (folder/"done.json").exists():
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


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--native",type=Path)
    args = parser.parse_args()
    require((args.out/"rank/greedy/paired_h-4803/hosts").is_dir(),"no interrupted group")
    run(args.out,4,args.native)
