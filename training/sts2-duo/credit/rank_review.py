"""Audit rank experiments. Admit only one independently certified physical-card
tie. Retain both hashes and both host sessions. Do not count diagnostic games twice."""
from rank_probe import (ARMS,E,PLAN,REPS,OUT,Path,validate,eval_dir,validated,require,load,sha,
                        dump,comparisons,count,digest,row_ids,timing,session,Counter,contrast,same_prefix)
from rank_remaining import directory
from trace_guard import verify,verify_marks,equal,OMIT
from audit_two import reconcile
import argparse


def proof(out,d,rows,original,doc):
    check,known = verify(out)
    require(sha(d/"marks.json")==doc["marks_sha256"]==
            "a1528dd50341b9f17717e85beb8262e28d7f0d95800da175e2686e8456107de0" and
            sha(d/"rows.json")=="44a2c40fcc16169d8fafc6f80acb4642defb28007727a0450cb96956192fb13e",
            "unrecognized rank replay")
    require(reconcile(out/"rank/greedy/paired_h-4803/hosts",rows)==doc["counters"]==
            doc["rejected_counts"],"rejected run did not have the same per-host counters")
    marks = load(d/"marks.json")
    prior = load(out/"numeric/greedy-77/paired_h-4803/replay.json")
    details = verify_marks(marks,prior["marks"])
    idx = 77-PLAN["preview"]
    a,b = rows[idx],original[idx]
    same_prefix(a,b)
    require(check["traces"]==[a["trace"],b["trace"]] and
            doc["discrepancies"]==[[77,*check["traces"],"two_wins","two_wins"]] and
            equal(a,b,OMIT|{"trace","targets"}) and equal(b,known[b["trace"]],OMIT) and
            all((x,y,w)==(v,j,k) and abs(p-q)<1.e-6
                for (x,y,p,w),(v,j,q,k) in zip(a["targets"],b["targets"],strict=True)),
            "not the independently reproduced equivalent Strike")
    def certify(x,y):
        require(x is a and y is b,"unrecognized trace difference")
    n = comparisons(rows[:idx]+rows[idx+1:],original[:idx]+original[idx+1:])
    return n,certify,dict(index=77,seed=check["seed"],end_hp=b["end_hp"],traces=check["traces"],
                       result=b["result"],changed=n,rejected_native=doc["rejected_counts"],
                       reason="one equal-card tie in identical frames, same outcome",**details)


def summarize(out,dest=None):
    interface,panels = validated(out,live=False)
    reg = validate(out)
    totals = Counter()
    data = {}
    diagnostics = []
    for method in E["modes"]:
        for arm in ARMS:
            certify = None
            groups,metrics,probes = [],[],Counter()
            for rep in REPS:
                name = f"{arm}-{rep}"
                d = directory(out,method,name)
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
                if d==out/"rank-check":
                    n,certify,incident = proof(out,d,rows,original,doc)
                    diagnostics.append(incident)
                    expected = incident["changed"]
                else:
                    n = comparisons(rows,original)
                    expected = doc["changed"]
                p = Counter(doc["probes"])
                require(n==expected and digest(count(rows))==digest(doc["summary"]) and
                        p["prompts"]==p["mass_checked"]==sum(
                        t[1]==1 for r in rows for t in r["targets"]) and
                        p["choice_changed"]>=n,"probe mismatch")
                groups.append((rep,rows,original))
                probes.update(p)
                metrics.append(dict(rep=rep,wins=doc["summary"]["wins"],changed=n,probes=dict(p)))
            stat,examples = contrast(groups,"pick",out,certify=certify)
            data[method+"_"+arm]=dict(stat=stat,probes=dict(probes),replicas=metrics,examples=examples)
    result = dict(interface=reg["interface"],conditions=data,native=dict(totals),diagnostics=diagnostics)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"rank.json",result)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("audit",))
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--dest",type=Path)
    args = parser.parse_args()
    result = summarize(args.out,args.dest)
    print(result["native"])
    for k,v in result["conditions"].items():
        print(k,v["stat"]["delta"],v["stat"]["types"])
