"""Counterfactual audit of the last menu of ONE already-recorded A0 training loss.

Read the training tape, including the original terminal, then vary only the last local
choice. No test or dev runs, inference calls, weights, return labels or replay buffers
are updated. Stop if an alternative opens another decision: the narrow conclusion
'all legal last choices end the run' would no longer be supported.
"""
from registry import OUT0, require, Path, dump, load, native, wire_id, FLAGS, read_rows
from arena import (sane, History, Diary, decision, record_observation, proto, A, S, G, T, Verb)
from checks import checksum
from battle import FirstFight
from rollout import decode
import hashlib
import argparse
import numpy as np


def branch(host, r, case, choice):
    host.n += 1
    f = decode(host.exchange(proto.encode_reset(proto.ResetCmd(
        (host.silent,host.silent),0,wire_id(r["seed"]),flags=FLAGS))))
    sane(f,host)
    h = History(host.vocab)
    diary = Diary()
    priority = r["index"] % 2
    ep = int(f.episode_id)
    trace = hashlib.sha256()
    for i,(ac,seat,verb,together,n) in enumerate(r["moves"]):
        require(f.is_obs and f.step_id==i and f.episode_id==ep, "prefix")
        record_observation(trace,f)
        point = h.arrive(f)
        q,b,key,options,joint = decision(f,priority,diary,host.mend,host.vocab)
        require(q.seat==seat and joint==together and len(b)==n and ac in b and
                int(f.actions[ac,A.VERB])==verb, "changed action tape")
        if joint:
            priority = 1-seat
        if i == len(r["moves"])-1:
            prefix = trace.hexdigest()
            require(b.index(ac)==case["sampled"] and len(b)==3 and options is None and
                    i==case["observation"]["step"] and q.view.n==n, "unexpected action set")
            legal = [Verb(int(f.actions[x,A.VERB])).name for x in b]
            require(legal==["END_TURN","PLAY_CARD","PLAY_CARD"] and
                    all(int(f.actions[x,A.SEAT])==seat for x in b), "local options")
            ac = int(b[choice])
        j = b.index(ac)
        trace.update(int(ac).to_bytes(4,"little"))
        g = decode(host.exchange(proto.encode_step(i,ac)))
        require(g.episode_id==ep and g.step_id==i+1, "no STEP receipt")
        if options is not None:
            diary.ack(seat,key,j,options[j])
        h.accept(f,g,q,b,j,key,options,joint,np.zeros(n),point)
        f = g
    require(f.is_terminal and f.gvals[G.POLICY_DECISIONS]==f.step_id,
            "alternative has a continuation: do not infer inevitability")
    record_observation(trace,f)
    info = h.finish(f)
    require(info["result"]=="loss" and info["reason"]=="DEATH", "different terminal outcome")
    if choice == case["sampled"]:
        require(trace.hexdigest()==r["trace"] and info["final_action"]==r["final_action"], "control replay")
    result = dict(local_index=choice,action=legal[choice],receipt=info["reason"],
                  hp=[int(x[S.HP]) for x in f.table(T.SEATS)],prefix=prefix,
                  trace=trace.hexdigest(),steps=int(f.step_id))
    return result,dict(episode=ep,result=info["result"],steps=info["steps"])


def run(out,where,library):
    data = load(out/"risk/cases.json")
    case, = data["cases"]
    require(case["source"]=="focus-6201" and case["thorns"] and case["sampled"]==1,"new case requires review")
    root = out/"train"/case["source"]
    r, = (row for f in sorted(root.glob("block-*/e??.jsonl.gz"))
          for row in read_rows(f) if row["trace"]==case["trace"])
    require(r["seed"]==case["seed"] and r["split"]=="train" and r["index"]==case["index"] and
            r["result"]=="loss" and r["mode"]=="Standard" and r["ascension"]==0, "training only")
    where.mkdir(parents=True,exist_ok=False)
    h = FirstFight(where/"host.log")
    with checksum(library),h:
        pairs = [branch(h,r,case,k) for k in (1,0,2)]
    rows,receipts = zip(*pairs)
    counts = native(where/"host.log",list(receipts))
    require(len({x["prefix"] for x in rows})==1 and len({x["trace"] for x in rows})==3, "prefix parity")
    obs=case["observation"]
    report=dict(schema="duo-a0-final-choice/1",scope="one training loss, fixed prefix, no scoring",source=case["source"],
                seed=case["seed"],original=case["trace"],step=obs["step"],floor=obs["floor"],act=obs["act"],
                hp=obs["hp"],block=obs["block"],seat=obs["seat"],stacks=case["thorns"][0]["targets"]["1"]["stacks"],
                sampled=case["sampled"],outcomes=rows,counters=counts,receipts=receipts)
    dump(where/"choice.json",report)
    print("PASS",case["seed"],[(x["local_index"],x["action"],x["hp"],x["receipt"]) for x in rows])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--main",type=Path,default=OUT0)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--native",type=Path)
    a=p.parse_args()
    run(a.main,a.dest,a.native)
