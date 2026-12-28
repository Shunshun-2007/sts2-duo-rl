"""Replay selected development rows with the saved actor. No test-set access or optimizer."""
import argparse
from pathlib import Path
import tempfile
import json
from project import require,verify_host,load,digest,interface
from duo_eval import verify_panel


def replay(run, indices, modes, out):
    import torch
    from model import runtime
    from learner import load_actor
    from survey import Survey
    runtime()
    verify_host()
    cfg=load(run/"config.json")
    panel=verify_panel(load(run/"panel.json"))
    evidence=[]
    with tempfile.TemporaryDirectory(prefix="duo-replay-") as td:
        with Survey(Path(td)/"host.log") as env:
            for label in ("init","final-ema"):
                model,info=load_actor(run/(label+".pt"))
                require(info["cfg"]==cfg, "wrong checkpoint")
                for mode in modes:
                    d=load(run/"eval"/f"heldout-{label}-{mode}.json")
                    require(d["weights"]==info["actor_sha256"] and d["interface"]==digest(interface())
                            and d["panel"]==panel["sha256"],"incorrect experiment")
                    for i in indices:
                        require(cfg["dev_preview"]<=i<cfg["dev_size"],"not a held-out pilot index")
                        token=panel["partitions"]["dev"][i]
                        ref=d["rows"][i-cfg["dev_preview"]]
                        actual=env.run(token,i,"dev",model,mode=="greedy",d["sampling_root"],keep=False).row
                        for k in ref:
                            if not k.endswith("_s"):
                                require(ref[k]==actual[k],f"{i}: divergent {k}")
                        record=dict(index=i,checkpoint=label,method=mode,seed=token,
                                    trace=actual["trace"],result=actual["result"],
                                    end_hp=actual["end_hp"],seats=actual["seats"])
                        evidence.append(record)
                        print(record,flush=True)
    if out:
        with out.open("x",encoding="utf-8") as f:
            json.dump(dict(matched=len(evidence),records=evidence),f,indent=2)
    print("PASS: fresh-process matches",len(evidence))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--index",type=int,nargs="+",default=[32])
    p.add_argument("--modes",choices=["greedy","sample"],nargs="+",default=["greedy","sample"])
    p.add_argument("--out",type=Path)
    p.add_argument("--baseline",type=Path,help="also compare behavior on the frozen uniform-policy observations")
    a=p.parse_args()
    replay(a.run,a.index,a.modes,a.out)
    if a.baseline:
        from behavior import inspect
        inspect(a.run,a.baseline,configure=False)
