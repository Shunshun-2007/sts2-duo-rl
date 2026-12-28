"""Recompute the published resume control summaries without loading game files or pickled weights."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training/sts2-duo/route"))
from campaign import digest, load, require

PROOF = ROOT/"docs/evidence"
ACTORS = ROOT/"models/a10"


def receipt(name, schema):
    obj=load(PROOF/(name+".json"))
    h=obj.pop("sha256")
    require(h==digest(obj) and obj["schema"]==schema, "invalid receipt or digest")
    return obj


def counts(obj, first, size, fields):
    rows, sums = obj["epochs"],obj["totals"]
    require(list(range(first,17))==[r["epoch"] for r in rows] and first>=1 and first<=16, "invalid epoch order")
    names = ("teams","identical",*fields)
    for r in rows:
        same,left,right = (r[k] for k in fields)
        require(set(r)==set((*names,"epoch")) and all(type(r[k]) is int and r[k]>=0 for k in names) and
                r["teams"]==size and 0<=r["identical"]<=size and
                r["identical"]<=same<=min(left,right) and left>=size and right>=size and
                (r["identical"]<size or left==right==same),"inconsistent epoch")
    require({k:sum(t[k] for t in rows) for k in names}==sums,"incorrect summary counts")


def crn(name, matched):
    obj=receipt(name, "paired-crn/1")
    require(obj["contract"]==load(ACTORS/"index.json")["identity"], "study identity")
    counts(obj,1,12,("identical_steps","control_steps","treatment_steps"))
    a,b=obj["control"],obj["treatment"]
    for key,data,side,weight in (("crn0-9101",a,"control",0.),("rloo-9101",b,"treatment",.25)):
        meta=load(ACTORS/key/"final.json")
        ema=meta["ema"]
        require(data["key"]==key and data["alpha"]==weight and data["parent"]==data["init"]==ema["parent"]
                and data["events"]==obj["totals"][side+"_steps"] and
                data["model"]==data["blocks"][-1]["ema"] and len(data["blocks"])==4 and
                data["groups"]==dict(mixed=0,all_loss=48,all_win=0), "inconsistent terminal contrasts")
        if not matched or side=="treatment":
            require(data["model"]==ema["model"] and data["evidence"]==meta["evidence"] and
                    data["events"]==ema["steps"],"different reference model")
    require(a["parent"]==b["parent"] and obj["all_corrections_zero"] is True and
            obj["same_ema"]==(a["model"]==b["model"]) and
            obj["same_workers"]==matched==all(x["workers"]==y["workers"] for x,y in
                                              zip(a["blocks"],b["blocks"],strict=True)), "comparison mismatch")
    return obj


def resume(key,study,actor,size):
    obj=receipt("resume-"+key, "duo-continue/1")
    a,b=obj["original"],obj["resumed"]
    require(obj["model"]==key and a["identity"]==b["identity"]==study and
            obj["shared_epochs"]==4 and a["model"]==actor and obj["same_ema"]==(a["model"]==b["model"]),
            "unexpected checkpoint or model")
    counts(obj,5,size,("matching_steps","original_steps","resumed_steps"))
    drift=obj["drift"]
    require(drift["parameters"]==(2144 if size==24 else 1049) and
            0<=drift["changed"]<=drift["parameters"] and 0<=drift["max_abs"]<200 and
            (drift["max_abs"]==0)==(drift["changed"]==0)==obj["same_ema"], "inconsistent weight drift")
    for side in (a,b):
        pieces=side["blocks"]
        require([x["start"] for x in pieces]==[0,4,8,12] and side["model"]==pieces[-1]["ema"] and
                all(re.fullmatch("[a-f0-9]{64}",x[k]) for k in ("stamp","ema") for x in pieces),
                "unrecognized block identity")
    require(a["blocks"][0]==b["blocks"][0] and
            all(x["stamp"]!=y["stamp"] for x,y in zip(a["blocks"][1:],b["blocks"][1:],strict=True))
            and [x["workers"] for x in b["blocks"]]==[2,1,1,1], "not an independent continuation")
    return obj


def verify():
    orig=crn("crn-original",False)
    match=crn("crn-matched",True)
    require(match["treatment"]==orig["treatment"] and
            match["control"]["blocks"][0]==orig["control"]["blocks"][0], "different checkpoint")
    for key,asset,n in [("team-9702",load(ROOT/"models/stock/team-9702.json")["final"],24),
                        ("across-9801",load(ROOT/"docs/results-pick-dev/evidence.json")["deltas"]["across-9801"],32)]:
        record=resume(key,asset["identity"],asset["actor"]["model"],n)
        print("PASS",key,record["totals"]["identical"],"of",record["totals"]["teams"],"same traces")
    print("PASS terminal-credit paired controls, counts and model identities")


if __name__=="__main__":
    verify()
