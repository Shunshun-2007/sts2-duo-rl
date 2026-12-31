"""Synthetic diagnostics with no host, game, or torch dependency."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from act_base import atomic,digest,require
from act_custom import DEFAULT,KEYS,TOPICS,header,parameters,reader,verify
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


if __name__=="__main__":
    test()
