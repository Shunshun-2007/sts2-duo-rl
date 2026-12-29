"""Reproduce the cross-game display-cache regression on training actions only."""
import argparse
import hashlib
from pathlib import Path
import uuid
from act_base import ROOT, MODE, load, read_rows, token, atomic, require, normalized
from act_host import Lane, FIXED
from venue import RunLane, sane, wire_id, FLAGS, proto, record_observation, A
from checks import checksum


def source(root):
    d = root/"learn/9901/climb"
    block = load(d/"done-003.json")
    rs = list(read_rows(d/block["dir"]/"games.jsonl.gz"))[:28]
    require([r["index"] for r in rs]==list(range(1168,1196)) and
            all(r["split"]=="train" and r["seed"]==token("train",r["index"]) for r in rs),
            "expected the original 9901 training block")
    return rs


def replay(lane,r):
    trace = hashlib.sha256()
    frames = []
    lane.n += 1
    lane.send(proto.encode_reset(proto.ResetCmd((lane.silent,lane.silent),10,wire_id(r["seed"]),flags=FLAGS)))
    f = lane.receive()
    sane(f,lane)
    ep = f.episode_id
    for j,(n,seat,verb,_,_) in enumerate(r["moves"]):
        require(f.is_obs and f.step_id==j and f.episode_id==ep and
                int(f.actions[n,A.SEAT])==seat and int(f.actions[n,A.VERB])==verb,
                "changed scheduler or accepted action")
        h = hashlib.sha256()
        record_observation(h,f)
        frames.append(h.digest())
        record_observation(trace,f)
        trace.update(int(n).to_bytes(4,"little"))
        lane.send(proto.encode_step(j,n))
        f = lane.receive()
    require(f.is_terminal and f.episode_id==ep,"missing terminal")
    record_observation(trace,f)
    h = hashlib.sha256()
    record_observation(h,f)
    frames.append(h.digest())
    lane.receipts.append(dict(episode=int(ep),steps=len(r["moves"]),result=r["result"]))
    return frames,trace.hexdigest()


def run(logs,rows):
    report = {}
    for name,kind in (("original",RunLane),("corrected",Lane)):
        runs = {}
        for label,games in (("cold",rows[-1:]),("warm",rows)):
            with kind(logs/(name+"-"+label+".log"),0,None,MODE) as lane:
                for r in games:
                    frames,trace = replay(lane,r)
            runs[label] = dict(trace=trace,native=lane.reconcile())
            if label=="cold":
                first = frames
            print(name,label,trace,flush=True)
        diff = [j for j,(x,y) in enumerate(zip(first,frames,strict=True)) if x!=y]
        report[name] = dict(**runs,changed=len(diff),first=min(diff,default=None),last=max(diff,default=None))
    old,new = report["original"],report["corrected"]
    require((old["first"],old["last"],old["changed"])==(188,220,33) and
            old["cold"]["trace"]!=old["warm"]["trace"] and new["changed"]==0 and
            new["cold"]["trace"]==new["warm"]["trace"]==old["cold"]["trace"],
            "regression could not be isolated")
    return dict(schema="acts-cache/1",source=normalized(Path(__file__)),template=FIXED,
                split="train",target=1195,prelude=[1168,1194],actions=len(rows[-1]["moves"]),**report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--native",type=Path)
    a = p.parse_args()
    folder = a.out/("order-"+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    with checksum(a.native):
        result = run(folder,source(a.out))
    atomic(folder/"receipt.json",result)
    print(folder/"receipt.json")
