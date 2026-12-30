"""Standard-library tests for the matched combat curriculum. No process or game startup."""
from copy import deepcopy
from act_base import digest,require,MODE,BATCH
from act_proof import ZERO,signature
from act_adapt import (training,continued,prep,weights,menu,preparation,FIRST,COUNT,KEYS,REF,GOALS,
                       allocation,variant,summarize,matched,check_bank)
from act_audit import ACTORS,comparisons,pair_batches
from act_journey import change
from act_adapt_report import training_pairs


def reject(f):
    try:
        f()
    except RuntimeError:
        return
    raise AssertionError("accepted invalid adaptation evidence")


def example(i,stage):
    fights = [dict(step=1,act=1,room="Monster"),dict(step=2,act=1,room="Boss"),
              dict(step=4,act=2,room="Monster"),dict(step=6,act=2,room="Monster")][:stage]
    starts = [dict(step=f["step"],prefix=digest([i,t])) for t,f in enumerate(fights)]
    return summarize(dict(index=i,trace=digest([i,stage]),steps=8,starts=starts,fights=fights,
                          highest_act=1+int(stage>2),result="loss"))


def bank(study,w,x,goal):
    rows = [example(i,1+i%4) for i in range(FIRST,FIRST+COUNT)]
    native = dict.fromkeys(ZERO,0)
    native.update(teams=BATCH,wins=0,deaths=BATCH,decisions=BATCH*8,mode=MODE)
    return dict(study=study["identity"],goal=goal,controller=preparation(w,x,REF),rows=rows,
                seconds=[1.]*(COUNT//BATCH),
                proof=[[digest(rows[k:k+BATCH]),dict(native)] for k in range(0,COUNT,BATCH)])


def test():
    def trials(states):
        return [dict(index=i,seed=str(i),priority=i%2,boss=int(v>=1),enter=int(v==2))
                for i,v in enumerate(states)]
    left,right = trials([0,1,2,2,2,1]),trials([2,2,1,0,2,0])
    flips = change(left,right,"enter")
    require(len(flips)==6 and all(x==1 for x in flips.values()),"incomplete transition accounting")
    right[0]["seed"] = "changed"
    reject(lambda:change(left,right,"enter"))
    keys = [k for k in ACTORS if k!="L-9901"]
    for order in (keys,keys[::-1],keys[1::2]+keys[::2],["merged"]):
        pairs = comparisons(order)
        live,seen = set(),set()
        for k,jobs,retire in pair_batches(order,pairs):
            live.add(k)
            if order==keys:
                require(len(live)<=5,"too many simultaneous raw blocks")
            for p in jobs:
                require(set(p)<=live and p not in seen,"missing or duplicate comparison")
                seen.add(p)
            for v in retire:
                live.remove(v)
        require(not live and seen==set(pairs),"lost audit comparisons")
    lock,bank0 = training()
    reg,_ = continued(lock,bank0)
    ready = prep(reg)
    w,x = weights(lock,reg),menu(lock,reg,ready)
    require(allocation(lock)["offset"]==4224 and FIRST+COUNT==4992,"training range")
    # Substitute two existing, distinct heads just to check the wiring. No optimizer, no scores.
    fake = {"boss":w["heads"]["climb"],"early":w["heads"]["boss"]}
    sig = signature(w)
    b = variant(w,fake,KEYS[0])
    e = variant(w,fake,KEYS[1])
    for src,dst,goal in ((w,b,"boss"),(b,e,"early")):
        changed = {k for k in src["heads"] if src["heads"][k]!=dst["heads"][k]}
        require(changed=={goal} and src["arm"]==dst["arm"],"wrong component")
    require(signature(w)==sig and preparation(w,x,REF)["enabled"]==["offer"],"parent or menu altered")
    require(comparisons(ACTORS)[REF,KEYS[0]]=="boss" and comparisons(ACTORS)[KEYS]=="early","audit scope")
    reject(lambda:variant(w,fake,"unknown"))
    study = dict(identity=digest(["fixture"]))
    first = bank(study,w,x,GOALS[0])
    later = bank(study,b,x,GOALS[1])
    require(len(check_bank(first,study,w,x,"boss"))==COUNT*3//4 and
            len(check_bank(later,study,b,x,"early",first))==COUNT//2,"exposure")
    a,c = first["rows"],deepcopy(later["rows"])
    require(c[0][3:5]==[[],[]] and c[1][4]==[] and c[3][4][1]==4,"first encounter selection")
    c[1] = example(FIRST+1,3)
    matched(c,a)   # The same boss opening can lead to a different outcome.
    counts = training_pairs(a,c,{FIRST+1})
    require(counts["trained"]==dict(n=1,old=0,new=1,gain=1,loss=0) and
            counts["other"]["n"]==COUNT*3//4-1 and counts["all"]["gain"]==1,"unmatched training shift")
    reject(lambda:training_pairs(a,c,{FIRST}))
    c[1][3][2] = digest("changed state")
    reject(lambda:matched(c,a))
    c[1] = a[1]
    c[0][1] = digest("changed off scope")
    reject(lambda:matched(c,a))
    for i,j,wrong in ((1,0,FIRST),(1,1,"bad"),(1,2,0),(0,5,1),(0,4,a[2][4]),(2,4,a[2][3])):
        bad = deepcopy(first)
        bad["rows"][i][j] = wrong
        bad["proof"][0][0] = digest(bad["rows"][:BATCH])
        reject(lambda:check_bank(bad,study,w,x,"boss"))
    reject(lambda:check_bank(later,study,w,x,"early",first))
    reject(lambda:check_bank(later,study,b,x,"early"))
    later["proof"][0][1]["decisions"] -= 1
    reject(lambda:check_bank(later,study,b,x,"early",first))
    print("PASS matched exposure, component scope, training range, bank evidence and negative cases")


if __name__=="__main__":
    test()
