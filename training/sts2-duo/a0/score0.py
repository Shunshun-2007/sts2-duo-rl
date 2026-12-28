"""A0-specific strict greedy scorer, parallel to the skill's A10 contract. No difficulty substitution."""
from common0 import (PLAN,require,verify_panel,wire_id,wilson,Path,Counter,load,dump)
from duo_eval import DIGEST,read_rows
import argparse

KEYS=("game_sha256","host_sha256","interface_sha256","policy_sha256")
SETTINGS=dict(mode="Standard",ascension=0,characters=["SILENT","SILENT"],method="greedy@1",
              scope="seat_local",search=False,forced_hp=False,auto_gold=False,auto_single=False,
              team_votes=False,fallback=False,hidden=False,trained=True,shared_policy=True,n_actors=2,
              undo_end_turn=False,diagnostic=False,scheduler="alternate_on_joint_combat",trial=0,
              sampling_pair=None)


def make(r,partition,digests):
    require(r["ascension"]==0 and r["mode"]=="Standard" and r["characters"]==SETTINGS["characters"] and
            r["method"]=="greedy" and r["split"] in ("dev","test") and r["prefix_actions"]==0,
            "not an A0 rollout")
    return dict(**SETTINGS,seed=r["seed"],index=r["index"],first_priority=r["priority"],
                split=r["split"],panel_sha256=partition["sha256"],result=r["result"],reason=r["reason"],
                trace=r["trace"],steps=r["steps"],**digests)


def score(rows,partition,split):
    verify_panel(partition)
    require(split in ("dev","test"),"score requires evaluation partition")
    seeds=partition["partitions"][split]
    spec=dict(**SETTINGS,split=split,panel_sha256=partition["sha256"])
    sig=None
    samples={}
    counts=Counter()
    for j,r in enumerate(rows):
        for key,x in spec.items():
            require(key in r and type(r[key]) is type(x) and r[key]==x,f"row {j} mismatch {key}")
        dev=tuple(r[k] for k in KEYS)
        require(all(isinstance(x,str) and DIGEST.fullmatch(x) for x in dev+(r["trace"],)),
                "invalid identity")
        if sig is None:
            sig=dev
        require(dev==sig,"mixed model or host")
        token,index=r["seed"],r["index"]
        wire_id(token)
        require(type(index) is int and 0<=index<len(seeds) and seeds[index]==token and index not in samples
                and type(r["first_priority"]) is int and r["first_priority"]==index%2 and
                type(r["steps"]) is int and r["steps"]>0,"seed, schedule or duplicate")
        require((r["result"],r["reason"]) in (("win","WIN"),("loss","DEATH")),
                "capped, aborted or unknown result; score withheld")
        samples[index]=(r["result"]=="win")
        counts[r["result"]]+=1
    n=len(samples)
    require(n==len(seeds) and n>0,"incomplete panel")
    return {**dict(zip(KEYS,sig,strict=True)),**spec,"attempt_results":dict(counts),
            "independent_seeds":n,"team_attempts":n,"wins":counts["win"],
            "rate":counts["win"]/n,"wilson95":wilson(counts["win"],n)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--rows",type=Path,required=True)
    parser.add_argument("--split",choices=("dev","test"),required=True)
    a=parser.parse_args()
    print(score(read_rows(a.rows),load(a.panel),a.split))
