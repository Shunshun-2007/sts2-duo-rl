"""Additional read-only diagnostics for exact, independent native replays.

The deployed actor is called once. Only after its return are the visible
current alternatives, raw scores, and public HP attached to the audit.
The live policy receives no reference to the earlier original trajectory.
"""
from protocol import (HOME,OUT,PLAN,require,load,dump,sha,digest,Path,verified,now)
from runner import review,blocks,clean_game,native
from collections import Counter
import argparse
import math
import gzip
import json
import time


def validate_steps(game,steps):
    require(len(steps)==len(game["moves"])==game["steps"],"dropped decision")
    menus={m["step"]:m for m in game["menu"]}
    for idx,(s,receipt) in enumerate(zip(steps,game["moves"],strict=True)):
        a,seat,v,joint,count=receipt
        opts=s["options"]
        sel=s["selected"]
        require(s["step"]==idx and s["seat"]==seat and len(opts)==count and
                len({o["native"] for o in opts})==count and all(math.isfinite(o["score"]) for o in opts) and
                sel==max(range(count),key=lambda j:opts[j]["score"]) and opts[sel]["native"]==a
                and opts[sel]["verb_id"]==v and s["combat"]==(idx not in menus),"wrong greedy choice")
        require(all(o["active"] or o["score"]==o["base"] for o in opts),"change outside residual head")
        if idx in menus:
            m=menus[idx]
            require(s["kind"]==m["kind"] and s["family"]==m["family"] and s["selected"]==m["selected"]
                    and opts[sel]["label"]==m["move"] and s["hp"][seat]==m["hp"] and s["floor"]==m["floor"]
                    and (not m["options"] or [o["label"] for o in opts]==m["options"]),"menu diagnostic mismatch")
        else:
            require(s["family"]==-1 and all(not o["active"] and o["base"]==o["score"] for o in opts),
                    "combat affected by head")
    end=game["final_action"]
    require(steps[-1]["hp"]==end["hp"] and steps[-1]["block"]==end["block"] and
            steps[-1]["options"][steps[-1]["selected"]]["label"]==end["move"],"terminal diagnostic")
    for b in game["fights"]:
        require(steps[b["step"]]["hp"]==b["hp"] and
                all(x["combat"] for x in steps[b["step"]:b["end"]]),"combat timeline")
    return True


def verify_scores(folder,rows,doc,indices):
    info=load(folder/"done.json")
    data=load(folder/"scores.json")
    require(info["scores_sha256"]==sha(folder/"scores.json") and data["interface"]==doc["interface"]
            and [e["index"] for e in data["runs"]]==indices and
            info["counts"]["decisions"]==sum(len(e["steps"]) for e in data["runs"]),"diagnostic source drift")
    for item in data["runs"]:
        game=rows[item["index"]]
        require(item["seed"]==game["seed"] and item["trace"]==game["trace"],"diagnostic seed drift")
        validate_steps(game,item["steps"])
    return data


def rare_endings(data,rows):
    """Describe the final STEP with observed alternative actions. Visibility masks
    were applied in the observer. This function is never called during gameplay."""
    cases=[]
    for item in data["runs"]:
        s=item["steps"][-1]
        r=rows[item["index"]]
        if r["result"]!="loss" or not s["combat"]:
            continue
        a=s["options"][s["selected"]]
        if a["verb"]=="END_TURN" and len(s["options"])==1:
            continue
        t=a.get("target",{})
        foe=[e for e in s["enemies"] if t.get("foe") and e["pos"]==t["pos"] and
             e["id"]==t["id"] and e["hp"]==t["hp"]]
        thorns=sum(x for k,x in foe[0]["powers"] if k=="THORNS_POWER") if len(foe)==1 else None
        seat=s["seat"]
        hp,guard=s["hp"][seat],s["block"][seat]
        likely=bool(a["label"] in ("PLAY_CARD/STRIKE_SILENT","PLAY_CARD/NEUTRALIZE") and thorns is not None and
                    thorns>=hp+guard>0 and r["hp"][seat]==0)
        cases.append(dict(index=r["index"],seed=r["seed"],floor=s["floor"],seat=seat+1,
                 hp=hp,block=guard,visible_powers=s["own_powers"],legal=len(s["options"]),move=a["label"],
                 target=t.get("id"),target_hp=t.get("hp"),visible_thorns=thorns,lethal_thorns_consistent=likely,
                 step=s["step"],score=a["score"]))
    return cases


def observe(f,q,scores,vocab):
    from episode import fields,latest_action,hp,describe
    from spire.schema import (SeatCol as S,CreatureCol as E,Table as T,ActionCol as A,Verb,
                               CreatureKind,Kind,G,CardCol as C,PotionCol as P,IntentCol as I,PowerCol as W,Zone)
    seat=q.seat
    ids=[i for i,a in enumerate(f.actions) if int(a[A.SEAT])==seat]
    require(len(ids)==len(scores),"different candidate list")
    options=[]
    combat=q.stage==0
    labels=([latest_action(f,f.actions[i],vocab) for i in ids] if combat
            else describe(f,seat,ids,0,vocab)["choices"])
    creatures=f.table(T.CREATURES)
    # These are diagnostic annotations only. Do not feed status tables back
    # into the frozen actor. Apply the host's per-seat visibility mask.
    def powers(owner):
        if not combat:
            return []
        return [[vocab.name("power",int(p[W.POWER_ID])),int(p[W.AMOUNT])] for p in f.table(T.POWERS)
                if int(p[W.OWNER_ROW])==owner and int(p[W.VISIBLE_MASK]) & (1<<seat)]
    hand=[[vocab.name("card",int(x[C.CARD_ID])),int(x[C.UPGRADE_LEVEL])]
          for x in f.table(T.CARDS) if x[C.SEAT]==seat and x[C.ZONE]==Zone.HAND] if combat else []
    for j,n in enumerate(ids):
        a=f.actions[n]
        t,r=int(a[A.SRC_TABLE]),int(a[A.SRC_ROW])
        v=int(a[A.VERB])
        active=bool(q.family>=0 and q.active[j])
        base=float(q.frozen[j]) if q.family>=0 else float(scores[j])
        one=dict(native=n,verb=Verb(v).name,verb_id=v,label=labels[j],score=float(scores[j]),base=base,active=active)
        if t==T.CARDS:
            card=f.table(t)[r]
            require(int(card[C.SEAT])==seat,"replay private source")
            one.update(card=vocab.name("card",int(card[C.CARD_ID])),upgrade=int(card[C.UPGRADE_LEVEL]))
        if t==T.POTIONS:
            p=f.table(t)[r]
            require(int(p[P.SEAT])==seat,"replay private potion")
            one["potion"]=vocab.name("potion",int(p[P.POTION_ID]))
        target=int(a[A.TGT_ROW])
        if target>=0:
            x=creatures[target]
            one["target"]=dict(foe=x[E.KIND].item()==CreatureKind.ENEMY,seat=int(x[E.SEAT]),
                          pos=int(x[E.POS]),hp=int(x[E.HP]),block=int(x[E.BLOCK]),
                          id=vocab.name("monster",int(x[E.MODEL_ID])) if x[E.KIND]==CreatureKind.ENEMY else None)
        options.append(one)
    enemies=[]
    for i,x in enumerate(creatures):
        if x[E.KIND]!=CreatureKind.ENEMY or not x[E.ALIVE]:
            continue
        intents=[dict(hits=int(z[I.HITS]),per_hit=int(z[I.DMG_SEAT0+seat]))
               for z in f.table(T.INTENTS) if int(z[I.OWNER_ROW])==i and z[I.HITS]>0]
        enemies.append(dict(id=vocab.name("monster",int(x[E.MODEL_ID])),hp=int(x[E.HP]),
                       block=int(x[E.BLOCK]),pos=int(x[E.POS]),attacks=intents,powers=powers(i)))
    return dict(step=int(f.step_id),floor=int(f.gvals[G.TOTAL_FLOOR]),act=1+int(f.gvals[G.ACT_INDEX]),
                seat=seat,kind=Kind(f.kind).name,combat=combat,family=q.family,
                round=int(f.gvals[G.COMBAT_ROUND]),hp=hp(f),block=fields(f,S.BLOCK),gold=fields(f,S.GOLD),
                energy=fields(f,S.ENERGY)[seat],enemies=enemies,selected=int(scores.argmax()),options=options,
                own_powers=powers(int(f.table(T.SEATS)[seat,S.CREATURE_ROW])),own_hand=hand)


def record(out,dest,indices,library):
    from episode import FullHost,model,check
    from checks import checksum
    class TraceHost(FullHost):
        def exchange(self,cmd):
            f=super().exchange(cmd)
            self.last_observed=f
            return f
    class LogPolicy:
        def __init__(self,actor,host):
            self.actor,self.host=actor,host
            self.steps=[]
        @property
        def calls(self):
            return self.actor.calls
        def __call__(self,req):
            zs=self.actor(req)
            require(len(req)==len(zs)==1,"expected one unpadded inference")
            self.steps.append(observe(self.host.last_observed,req[0],zs[0],self.host.vocab))
            return zs

    doc,p=verified(out,live=True)
    require(indices and len(set(indices))==len(indices) and all(0<=i<PLAN["n"] for i in indices),"invalid sample")
    jobs=[(p["partitions"]["dev"][i],i,"dev") for i in indices]
    original={}
    for name,tasks in blocks(p):
        if any(j in indices for _,j,_ in tasks):
            rows,_=review(out/"games"/name,doc["interface"],tasks)
            original.update({r["index"]:r for r in rows if r["index"] in indices})
    dest.mkdir(parents=True,exist_ok=False)
    pi=model()
    runs,rows=[],[]
    latency=Counter()
    file=dest/"games.jsonl.gz"
    start=time.perf_counter()
    with checksum(library) as ck, TraceHost(dest/"host.log") as host, gzip.open(file,"wt",encoding="utf-8") as fp:
        for seed,index,part in jobs:
            capture=LogPolicy(pi,host)
            r=host.game(seed,index,capture,latency,part)
            require(clean_game(r)==clean_game(original[index]),"full game diverged")
            validate_steps(r,capture.steps)
            fp.write(json.dumps(r,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
            rows.append(r)
            runs.append(dict(index=index,seed=seed,trace=r["trace"],steps=capture.steps))
            print("MATCH",index,seed,r["highest_floor"],r["steps"],r["trace"],flush=True)
    check(pi)
    stats=native(dest/"host.log",rows)
    require(pi.calls==sum(latency.values())==stats["decisions"],"not one forward per action")
    dump(dest/"scores.json",dict(interface=doc["interface"],runs=runs))
    dump(dest/"done.json",dict(interface=doc["interface"],utc=now(),counts=stats,checksum=ck,
         latency_us=dict(sorted(latency.items())),wall_s=time.perf_counter()-start,games_sha256=sha(file),
         log_sha256=sha(dest/"host.log"),scores_sha256=sha(dest/"scores.json")))
    review(dest,doc["interface"],jobs)
    verify_scores(dest,original,doc,indices)
    print("Verified",stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--dest",type=Path,required=True)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--indices",type=int,nargs="+",required=True)
    a=parser.parse_args()
    record(a.out,a.dest,a.indices,a.native)
