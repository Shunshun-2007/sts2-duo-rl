"""Portable, data-only evaluation shards. No checkpoint or untrusted code is opened during a merge."""
from campaign import *
from duo_eval import score,wilson
from platform_duo import GAME
from statistics import mean
import argparse,re


def slice_ids(split,part,parts):
    require(split in ("dev","test") and type(parts) is int and type(part) is int
            and 1<=parts<=PLAN[split]//2 and 0<=part<parts,"bad evaluation shard")
    return [i for i in range(PLAN[split]) if (i//2)%parts==part]


def signature(identity,host,key,policy,mode,split,lock):
    parse(key)
    require(mode in MODES and split in ("dev","test") and (split=="dev" or
            (key in HOLDOUT and (key!="act1-9101" or mode=="Standard") and lock)),"not in holdout")
    interface=digest(dict(training=identity,score=normalized(BASE/"merge_duo.py"),
                          runner=normalized(BASE/"evaluate_duo.py")))
    return dict(schema="duo-shard/2",mode=mode,ascension=10,characters=PLAN["seats"],method="greedy@1",
                split=split,panel_sha256=panel()["sha256"],scope="seat_local",search=False,forced_hp=False,
                auto_gold=False,auto_single=False,team_votes=False,fallback=False,hidden=False,trained=True,
                shared_policy=True,n_actors=2,undo_end_turn=False,diagnostic=False,scheduler=PLAN["scheduler"],
                game_sha256=GAME,host_sha256=host,policy_sha256=policy,interface_sha256=interface,
                campaign=identity,key=key,lock=lock)


def portable(row):
    selected=("index","seed","result","reason","trace","highest_act","highest_floor","fights_won",
              "elites_won","bosses_won","steps","free","domains_seen")
    out={k:row[k] for k in selected}
    end=row["final_action"]
    return dict(**out,first_priority=row["priority"],trial=0,sampling_pair=None,
                final_room=end["room"],final_kind=end["kind"],end_in_battle=bool(end["combat"]),
                final_fight=len(row["fights"]),
                final_encounter=row["fights"][-1]["enemies"] if row["fights"] and end["combat"] else [],
                joint_actions=sum(
                    s[3] for s in row["moves"]),seat_steps=[sum(t[j] for t in row["actions"]) for j in range(2)])


def validate(d):
    obj=d["data"]
    require(digest(obj)==d["sha256"],"corrupt shard")
    s=obj["identity"]
    require(signature(s["campaign"],s["host_sha256"],s["key"],s["policy_sha256"],s["mode"],s["split"],
                      s["lock"])==s,"wrong scoring contract or code version")
    for k in (s["host_sha256"],s["policy_sha256"],s["campaign"],obj["build"]):
        require(re.fullmatch("[a-f0-9]{64}",k),"digest required")
    if s["split"]=="test":
        require(re.fullmatch("[a-f0-9]{64}",s["lock"]),"test lock required")
    else:
        require(s["lock"] is None,"unexpected holdout identifier")
    ids=slice_ids(s["split"],obj["part"],obj["parts"])
    rows=obj["rows"]
    require([r["index"] for r in rows]==ids,"missing or duplicate seed index")
    seeds=panel()["partitions"][s["split"]]
    for i,r in zip(ids,rows,strict=True):
        require(not set(r).intersection(s) and r["seed"]==seeds[i] and r["first_priority"]==i%2
                and r["trial"]==0 and r["sampling_pair"] is None and re.fullmatch("[a-f0-9]{64}",r["trace"])
                and (r["result"],r["reason"]) in (("win","WIN"),("loss","DEATH"))
                and r["highest_act"] in (1,2,3) and r["highest_floor"]>=0 and 0<=r["free"]<=r["steps"]
                and len(r["seat_steps"])==2 and sum(r["seat_steps"])==r["steps"]>0
                and r["final_fight"]>=r["fights_won"]>=r["elites_won"]+r["bosses_won"]>=0,
                "invalid team record")
    counts=obj["counts"]
    require(counts["teams"]==len(rows) and counts["wins"]==sum(r["result"]=="win" for r in rows)
            and counts["deaths"]==len(rows)-counts["wins"] and counts["decisions"]==sum(r["steps"] for r in rows)
            and all(counts[k]==0 for k in ("caps","aborts","abandoned","errors","debug","refused","order",
                                          "choice_order","unmapped","overflows","unknown")),"native counters")
    return obj


def shard(s,part,parts,build,allrows,totals):
    obj=dict(identity=s,part=part,parts=parts,build=build,counts=totals,rows=[portable(r) for r in allrows])
    d=dict(data=obj,sha256=digest(obj))
    validate(d)
    return d


def aggregate(docs):
    require(docs,"missing parts")
    items=sorted(map(validate,docs),key=lambda d:d["part"])
    n=items[0]["parts"]
    s=items[0]["identity"]
    require(len(items)==n and all(d["part"]==i and d["parts"]==n and d["identity"]==s
            for i,d in enumerate(items)),"missing, repeated or incompatible parts")
    rows=sorted([r for d in items for r in d["rows"]],key=lambda r:r["index"])
    report,vector=score([{**s,**r} for r in rows],panel(),s["split"],s["mode"],s["method"])
    require(vector==[int(r["result"]=="win") for r in rows],"skill score alignment")
    def metric(k):
        return [r[k] for r in rows]
    counts=Counter()
    for d in items:
        counts.update(d["counts"])
    measures={}
    for k,target in (("two","fights_won"),("four","fights_won"),("elite","elites_won"),
                     ("boss","bosses_won"),("act2","highest_act"),("act3","highest_act")):
        threshold=dict(two=2,four=4,act2=2,act3=3).get(k,1)
        hits=sum(v>=threshold for v in metric(target))
        measures[k]=dict(n=hits,rate=hits/len(rows),wilson95=wilson(hits,len(rows)))
    failures=Counter((r["final_room"] if r["end_in_battle"] else "outside/"+r["final_kind"])
                     for r in rows if r["result"]=="loss")
    report.update(mean_floor=mean(metric("highest_floor")),best_floor=max(metric("highest_floor")),
                  mean_wins=mean(metric("fights_won")),events=sum(metric("steps")),
                  eligible=sum(metric("free")),failures=dict(failures),progress=measures)
    return dict(identity=s,report=report,native=dict(counts),rows=rows,builds=[d["build"] for d in items],
                sources=sorted(d["sha256"] for d in docs),trace_set=digest([r["trace"] for r in rows]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    require(not args.out.exists(),"choose a new output file")
    obj=aggregate([load(f) for f in args.inputs])
    args.out.parent.mkdir(exist_ok=True,parents=True)
    dump(args.out,obj)
    print("PASS",obj["identity"]["key"],obj["report"]["mode"],obj["report"]["independent_seed_groups"],
          "teams",obj["report"]["successful_seeds"],"wins, best floor",obj["report"]["best_floor"])


if __name__=="__main__":
    main()
