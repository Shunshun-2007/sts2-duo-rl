"""Synthetic diagnostics with no host, game, or torch dependency."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from act_base import atomic,digest,require
from act_custom import DEFAULT,KEYS,TOPICS,header,parameters,reader,verify
from act_custom_twin import DEPLOY,case,match,reference
from test_act_choice import reject


def test():
    seed = "000DU0LAB001"
    keys = ["no-extra",DEFAULT]
    h = header("test",keys,seed,1)
    require(h["models"]==keys and h["mode"]=="Standard" and h["ascension"]==10 and
            h["priority"]==1 and h["seats"]==["SILENT","SILENT"] and h["split"]=="diagnostic" and
            h["live"] is False and h["scored"] is False and h["workers"]==1 and
            DEFAULT=="rest-combat","unsafe defaults")
    for k in KEYS:
        require(TOPICS[k] and header("v",[k],seed,0)["priority"]==0,"missing deployment")
    for other in ([],[DEFAULT,DEFAULT],keys+["joint"],["unknown"],["../test"],[None],keys[0]):
        reject(lambda:parameters(other,seed,1))
    for s in (seed.lower(),seed.replace("0","O"),seed.replace("1","I"),seed+" ",seed[1:],None):
        reject(lambda:parameters(keys,s,1))
    for i in (True,-1,1<<31,0.1,None):
        reject(lambda:parameters(keys,seed,i))
    for group in (keys,[DEFAULT]):
        items = [dict(model=k,split="diagnostic",title=TOPICS[k],game=dict(seed=seed,index=1)) for k in group]
        page = reader(items,{"cards":{"X":"</script><tag>"}},"diagnostic",1)
        payload = page.split('<script type="application/json" id="data">')[1].split("</script>",1)[0]
        v = json.loads(payload)
        require(v["runs"]==items and v["single"]==(len(group)==1) and "不计入正式成绩" in page and
                "猎手乙优先" in page and not any(t in page for t in
                ("开发集","独立留出","step-list.html","</script><tag>")),"leak, broken link or wrong cohort")
    with TemporaryDirectory() as d:
        data = dict(settings=dict(h,scored=True),receipts=[],hashes={})
        data["digest"] = digest(data)
        atomic(Path(d)/"inspection.json",data)
        reject(lambda:verify(d,"test"))
    print("PASS custom mode, frozen policy selection, seed codec, scheduler, viewer and score isolation")


def workers():
    seed = "000DU0LAB001"
    require(set(DEPLOY)=={"joint","rest-combat","vs-early"} and DEFAULT in DEPLOY,"unexpected worker")
    with TemporaryDirectory() as d:
        out = Path(d).resolve()
        folder = out/"custom"/"one"
        folder.mkdir(parents=True)
        require(case(out,folder,DEFAULT)==folder/"workers"/DEFAULT,"wrong private destination")
        reject(lambda:case(out,out,DEFAULT))
        reject(lambda:case(out,folder,"../bad"))
    configs = ["no-extra",DEFAULT]
    worker = dict(model=DEFAULT,schema="wire",live=False,code="check",weights="frozen")
    score = dict(seed=seed,index=1)
    doc = dict(settings=header("test",configs,seed,1),digest="local",
               receipts=[{},dict(key=DEFAULT,score=score)])
    tag,r,i = reference(doc,DEFAULT,worker)
    require(r==score and i==1 and tag["indices"]==[1] and tag["source"]=="local" and
            tag["scored"] is False and "test" not in tag,"wrong diagnostic binding")
    reject(lambda:reference(doc,"joint",worker))
    reject(lambda:reference(doc,DEFAULT,dict(worker,live=True)))
    reject(lambda:reference(dict(doc,settings=dict(doc["settings"],scored=True)),DEFAULT,worker))
    reject(lambda:reference(dict(doc,settings=dict(doc["settings"],seed="wrong")),DEFAULT,worker))
    row = dict(seed=seed,index=1,priority=1,initial="open",moves=[[10,0],[11,1],[10,0]],trace="done",
               confirmed_use=[],result="loss",hp=[0,0],highest_floor=7,highest_act=1)
    receipt = dict(games=[dict(seats=[2,1])])
    require(match(row,row,receipt)==[2,1],"seat totals")
    reject(lambda:match(dict(row,moves=[[1,0],[11,1],[10,0]]),row,receipt))
    reject(lambda:match(row,row,dict(games=[dict(seats=[1,2])])))
    print("PASS custom worker checks cover model, priority, scope and every action")


if __name__=="__main__":
    test()
    workers()
