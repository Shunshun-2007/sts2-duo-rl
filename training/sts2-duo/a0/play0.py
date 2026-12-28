"""Play arbitrary standard A0 pairs locally, separated from all published panels."""
from replay0 import Trace,verify_record
from evaluate0 import *
from scope0 import FIX,verified as scope_checked,config as scope_config
from refine0 import PARAM,verified_r,deploy_r,policy_r
from metrics0 import showgame,csv_file


def play(a):
    from agent0 import runtime,prior,sealed
    from visible import project0
    from checks import checksum
    serial=[(token,i+a.start,"diagnostic") for i,token in enumerate(a.seeds)]
    for seed,_,_ in serial:
        require(label(wire_id(seed))==seed,"seed codec")
    interface,_=verified0(a.main,a.out,a.proof,True)
    runtime()
    old=prior()
    actor_name=a.model
    if actor_name in PARAM:
        tree=a.out/"refine"
        token=verified_r(tree,a.main,a.out)
        actor=deploy_r(actor_name,token,old,tree,a.main,a.out)
        ids=policy_r(actor_name,token,tree,a.main,a.out)
    elif actor_name in FIX:
        from restricted import restrict
        scope=a.out/"scope"
        scope_checked(scope,a.main)
        ref,ids,_=scope_config(actor_name,scope,a.main,a.out,"dev")
        actor=deploy(ref,old,interface,a.main,a.out)
        restrict(actor.net)
    else:
        ids=digests(actor_name,a.main,a.out)
        actor=deploy(actor_name,old,interface,a.main,a.out)
    target=a.dest
    target.mkdir(parents=True,exist_ok=False)
    observer=Trace(actor_name!="baseline")
    with checksum(a.native):
        rows=run(target/"games",serial,actor,ids["interface_sha256"],ids["policy_sha256"],1,
                  project0 if actor_name!="baseline" else None,observer)
    sealed(old)
    items=[]
    for game in rows:
        steps=observer.data[game["index"]]
        verify_record(game,steps)
        items.append(dict(split="diagnostic",model=actor_name,game=showgame(game),tags=["diagnostic"],steps=steps))
        print(game["seed"],game["reason"],"act",game["highest_act"],"floor",game["highest_floor"],
              "won",game["fights_won"],"elite",game["elites_won"],"steps",len(steps),game["trace"])
    write_rows(target/"choices.jsonl.gz",items)
    csv_file(target/"games.csv",[x["game"] for x in items])
    dump(target/"run.json",dict(utc=now(),model=actor_name,contract=ids,stat=brief(rows),
        diagnostic_only=True,sha256=sha(target/"choices.jsonl.gz")))
    if (HOME0/"labels.json").is_file() and (HOME0/"timeline.html").is_file():
        from displays0 import timeline
        timeline(target/"replay.html",items,load(HOME0/"labels.json")["names"],single=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=EVID)
    parser.add_argument("--main",type=Path,default=OUT0)
    parser.add_argument("--proof",type=Path,default=PROOF)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--model",choices=["baseline",*ALL,*OFF,*FIX,*PARAM],default=MAIN)
    parser.add_argument("--seeds",nargs="+",required=True,help="Canonical 12-character base-34 labels, uppercase, no I/O")
    parser.add_argument("--start",type=int,default=0,help="First seed index, starting seat = index mod 2")
    parser.add_argument("--dest",type=Path,required=True,help="Use a new output directory for each diagnostic run")
    play(parser.parse_args())
