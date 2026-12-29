"""Synthetic optimizer checks and native QA on an isolated, naturally reached boss."""
from argparse import ArgumentParser
from pathlib import Path
from act_base import ROOT,require,batch,headroom,bind,digest
from act_mirror_math import (RANGE,SEEDS,EPOCHS,WIDTH,initial_state,direction,group,shuffled,
                             objective,advance,perturbed,pack,verify,summary,difference)
from act_proof import signature
from act_continue import original
from act_plan import training
from mode_probe import ZERO


def offline():
    ids = shuffled(list(range(RANGE[0],RANGE[0]+19)))
    require(shuffled(ids[::-1])==ids and all(len(set(group(ids,t)))==SEEDS for t in range(EPOCHS)),
            "unstable schedule")
    net = pack(dict(weights=[0.]*WIDTH,card=[0.]*1024),[0.]*WIDTH)
    state = initial_state()
    trial = dict(won=1,left=0,open=510,hp=15,hmax=135)
    loss = dict(trial,won=0,hp=0,left=200)
    require(objective(trial)>objective(loss)>objective(dict(loss,left=511))==0,"wrong objective")
    hidden = dict(loss,left=-1)
    require(difference(loss,hidden)==difference(hidden,loss)==0 and difference(trial,hidden)==2 and
            difference(hidden,trial)==-2 and difference(dict(trial,open=-1),dict(loss,open=-1))==2,
            "unreadable enemy HP must not confer a partial advantage")
    i = ids[0]
    new = advance(state,[(i,trial,loss)])
    neg = advance(state,[(i,loss,trial)])
    require(all(a==-b and u*a>0 for a,b,u in zip(new["ema"],neg["ema"],direction(0,i),strict=True))
            and advance(state,[(i,loss,loss)])["ema"]==state["ema"] and state==initial_state(),
            "wrong gradient sign, tie or resume")
    try:
        advance(state,[(i,trial,dict(loss,open=515))])
    except RuntimeError:
        pass
    else:
        raise RuntimeError("mismatched starting HP accepted")
    require(all(a==-b for a,b in zip(perturbed(net,state,i,0)["weights"],
                                     perturbed(net,state,i,1)["weights"],strict=True)),"directions")
    print("PASS paired ascent, matched reset guard, ties and exact signs")


def reconstruction():
    from collections import Counter
    reg = {"identity":digest("test")}
    net = pack(dict(weights=[0.]*WIDTH,card=[0.]*1024),[0.]*WIDTH)
    w = dict(arm="merged",heads={"boss":net})
    ids = shuffled(list(range(RANGE[0],RANGE[0]+31)))
    state,count,curve,proof = initial_state(),Counter(),[],[]
    for t in range(EPOCHS):
        part = []
        for i in group(ids,t):
            pair = [i]
            for j in (0,1):
                win = int(i%3==j)
                pair.append(dict(head=perturbed(net,state,i,j)["model"],start=digest(i),
                    trace=digest([i,j,t]),prefix=100,steps=176,seats=[12,12],open=400,hmax=140,
                    left=0 if win else 75+j,hp=23 if win else 0,won=win))
            part.append(pair)
        stats = summary(part)
        curve.append(dict(pairs=part,before=digest(state)))
        count.update(stats)
        state = advance(state,part)
        native = dict(teams=stats["teams"],mode="Standard",decisions=stats["steps"],wins=0,
                      deaths=stats["teams"],**dict.fromkeys(ZERO,0))
        proof.append([digest([x["trace"] for _,a,b in part for x in (a,b)]),native,digest(state)])
    data = dict(study=reg["identity"],ids=ids,pool=digest(ids),seconds=1.,reference=signature(w),
                actor=pack(net,state["ema"]),curve=curve,totals=dict(count),active=EPOCHS,proof=proof)
    require(verify(data,reg,w)==data["actor"],"numeric reconstruction failed")
    data["curve"][0]["pairs"][0][1]["head"]=digest("wrong")
    try:
        verify(data,reg,w)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("forged weight accepted")
    print("PASS full numeric training ledger and bad weight rejection")


def panel():
    # Exercise the real batch layout, resume path and STOP guard without touching a training directory.
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from act_base import atomic,BATCH
    from act_mirror import score_panel,KEY
    from act_scores import clean
    from test_act_scores import example
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        study = dict(identity=digest("fixture"),design=dict(split="qa",teams=BATCH,models={KEY:None}))
        scores = [example(i) for i in range(BATCH)]
        folder = out/"mirror"/f"qa-{BATCH}"/KEY
        folder.mkdir(parents=True)
        atomic(folder/"done-000.json",dict(id=study["identity"],key=KEY,offset=0,seconds=1.))
        with patch("act_eval.read_block",return_value=(scores,clean(scores))),patch("act_eval.score",lambda r:r):
            require(score_panel(out,study,None,None,None)==scores,"mirror panel")
            require((folder.parent/"share"/(KEY+".json")).is_file(),"missing panel export")
            (out/"STOP").touch()
            try:
                score_panel(out,study,None,None,None)
            except RuntimeError as ex:
                require("STOP" in str(ex),"different guard error")
            else:
                raise RuntimeError("STOP ignored")
    print("PASS isolated evaluation resume and top-level STOP")


def live(a):
    from act_merged import Fused
    from act_mirror_train import block_at,source,schedule,generate,checked
    from checks import checksum
    lock,bank = training()
    bind(a.out,bank)
    headroom(a.out)
    w = original(lock)
    base = Fused(a.parent,bank)
    tmp = block_at(a.out/"qa-mirror",0)
    with checksum(a.native):
        rows,_,_ = batch(a.out/"smoke",0,bank,base,"qa",2)
        s = source(rows[0],"boss","qa")
        require(s is not None,"missing QA boss")
        sources = {s.index:s}
        jobs = schedule(sources,0)
        state = initial_state()
        mark = generate(tmp,{},base,w,state,jobs,sources)
        answer = checked(tmp,{},mark,w,state,jobs,sources)
        require(answer==checked(tmp,{},mark,w,state,jobs,sources),"replay or optimizer changed")
        _,line,c,_ = answer
        require(c["teams"]==2 and c["prefix"]==2*s.step and min(c["seat0"],c["seat1"])>0,
                "unmatched or uncovered mirror rollouts")
        print("PASS paired QA",c,[x["left"] for x in line["pairs"][0][1:]])


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    a = p.parse_args()
    offline()
    if a.live:
        live(a)
    else:
        panel()
        reconstruction()
