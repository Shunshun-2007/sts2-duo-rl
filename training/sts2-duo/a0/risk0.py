"""Identify rare natural end states in *training* data. Audits only; never change the outcome.
Replay the recorded action tape, validate the complete observation digest, then evaluate frozen logits
on the same pre-terminal local view. This is a fixed-state diagnostic, not another game score.
"""
from registry import *
from evaluate0 import deploy,eval_signature,MAIN
from arena import sane,History,Diary,decision,record_observation,proto,A,S,T,Verb,G
from visible import project0
from inspection import Inspector
from checks import checksum
from battle import FirstFight
from rollout import decode
from agent0 import runtime,prior
from score_replay import observe
from refine0 import PARAM,verified_r,deploy_r,model_dir
from only_thorns import without_enemy_thorns
from types import SimpleNamespace
import argparse
import hashlib
import numpy as np


def chosen(root,extra=None):
    folders=[(key(arm,rep),root/"train"/key(arm,rep)) for arm,rep in combos()]
    if extra:
        folders.extend((name,model_dir(extra,name)) for name in PARAM)
    for name,path in folders:
        for f in sorted(path.glob("block-*/e??.jsonl.gz")):
            for r in read_rows(f):
                last=r["final_action"]
                if r["result"]=="loss" and last["combat"] and last["move"].startswith("PLAY_CARD/"):
                    yield name,r


def repeat(h,r):
    token=r["seed"]
    task=SimpleNamespace(seed=token,index=r["index"])
    h.n+=1
    last=len(r["moves"])-1
    f=decode(h.exchange(proto.encode_reset(proto.ResetCmd((h.silent,h.silent),0,wire_id(token),flags=FLAGS))))
    sane(f,h)
    ep=int(f.episode_id)
    preferred=r["index"]%2
    diary=Diary()
    tracker=History(h.vocab)
    audit=Inspector()
    trace=hashlib.sha256()
    payload=None
    for i,(ac,seat,verb,together,n) in enumerate(r["moves"]):
        require(f.is_obs and f.step_id==i and f.episode_id==ep,"bad prefix")
        record_observation(trace,f)
        p=tracker.arrive(f)
        q,b,k,choices,joint=decision(f,preferred,diary,h.mend,h.vocab)
        if joint:
            preferred=1-q.seat
        require(q.seat==seat and joint==together and len(b)==n and ac in b and
                int(f.actions[ac,A.VERB])==verb,"action tape mismatch")
        pick=b.index(ac)
        trace.update(int(ac).to_bytes(4,"little"))
        g=decode(h.exchange(proto.encode_step(i,ac)))
        require(g.step_id==i+1 and g.episode_id==ep,"step refused")
        if choices is not None:
            diary.ack(seat,k,pick,choices[pick])
        tracker.accept(f,g,q,b,pick,k,choices,joint,np.zeros(n),p)
        if i==last:
            local=project0(f,q,b,choices,h.vocab)
            audit(task,f,g,local,b,pick,None,choices,tracker,h.vocab)
            payload=f,local,pick
        f=g
    record_observation(trace,f)
    require(f.is_terminal and f.gvals[G.POLICY_DECISIONS]==f.step_id and
            trace.hexdigest()==r["trace"] and tracker.finish(f)["final_action"]==r["final_action"],
            "original training history does not reproduce")
    receipt=dict(episode=ep,result=r["result"],steps=r["steps"])
    return receipt,payload,audit.states


def diagnose(out,root,proof,library,small):
    interface,_=verified0(root,out,proof,True)
    folder=root/("risk-first" if small else "risk")
    folder.mkdir(exist_ok=False)
    runtime()
    old=prior()
    policies={n:deploy(n,old,interface,root,out) for n in ("baseline",MAIN,"mask_status")}
    extra=None if small else out/"refine"
    if extra:
        token=verified_r(extra,root,out)
        policies.update({k:deploy_r(k,token,old,extra,root,out) for k in PARAM})
    data=[]
    receipts=[]
    host=FirstFight(folder/"host.log")
    with checksum(library),host:
        for name,r in chosen(root,extra):
            if small and name!=MAIN:
                continue
            receipt,(f,q,pick),states=repeat(host,r)
            receipts.append(receipt)
            scores={}
            for n,pi in policies.items():
                z=pi([q])[0]
                scores[n]=dict(selected=int(z.argmax()),logits=z.tolist())
            obs=observe(f,q,np.asarray(scores[MAIN]["logits"]),host.vocab)
            hidden=None
            if states:
                masked=without_enemy_thorns(f,q,host.vocab)
                z=policies[MAIN]([masked])[0]
                hidden=dict(selected=int(z.argmax()),logits=z.tolist())
            data.append(dict(source=name,seed=r["seed"],index=r["index"],trace=r["trace"],version=r["version"],
                    sampled=pick,receipt=receipt,thorns=states,scores=scores,observation=obs,without_thorns=hidden))
            print(name,r["index"],"taken",pick,"thorns",states,"greedy",
                  {k:v["selected"] for k,v in scores.items()},flush=True)
    stats=native(folder/"host.log",receipts)
    dump(folder/"cases.json",dict(utc=now(),interface=interface,evaluation=eval_signature(root),
          mode="A0 training frame audit",native=stats,cases=data))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--native",type=Path)
    ap.add_argument("--out",type=Path,default=EVID)
    ap.add_argument("--proof",type=Path,default=PROOF)
    ap.add_argument("--main",type=Path,default=OUT0)
    ap.add_argument("--first",action="store_true")
    a=ap.parse_args()
    diagnose(a.out,a.main,a.proof,a.native,a.first)
