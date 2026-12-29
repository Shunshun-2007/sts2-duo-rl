"""Check the shipped models, training summaries, scores and offline seat receipts using Python only."""
from pathlib import Path
from collections import Counter
import argparse
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ROUTE = ROOT/"training/sts2-duo/route"
MODELS = ROOT/"models/a10"
DOCS = ROOT/"docs"
PROOF = DOCS/"evidence"
sys.path.insert(0,str(ROUTE))

from campaign import digest, load, verify_ema, require, MODES
from twin_verify import check_proof
from report_duo import TRAIN, verify as verify_campaign


def check_model(folder,record,key,contract,expected):
    meta=verify_ema(folder,key,contract)
    stamp=load(folder/"final.json")
    require(expected==meta["sha256"] and record["complete"] is True and record["identity"]==contract
            and record["key"]==key and record["evidence"]==stamp["evidence"],"actor index or evidence differs")
    for left,right in (("epoch","epochs"),("teams","teams"),("steps","environment_steps"),
                       ("retry_steps","retry_steps"),("eligible","eligible"),("updates","updates"),("model","model")):
        require(meta[left]==record[right],f"{key} metadata mismatch on {left}")
    require(record["events"]==record["environment_steps"]+record["retry_steps"] and
            sum(m["n"] for m in record["modes"].values())==record["teams"] and
            sum(m["steps"] for m in record["modes"].values())==record["environment_steps"] and
            record["teams"]==meta["cfg"]["teams"]*meta["epoch"],f"{key} simulation accounting")
    return meta


def actors():
    index=load(MODELS/"index.json")
    contract=index["identity"]
    entries=index["sha256"]
    require(index["schema"]=="duo-a10-bundle/1" and entries and set(entries)<=set(TRAIN)
            and set(entries)=={f.name for f in MODELS.iterdir() if f.is_dir()}, "unexpected bundle layout")
    ids={}
    records={}
    nets={}
    stable=None
    for key,expected in entries.items():
        card=load(PROOF/(key+"-training.json"))
        meta=check_model(MODELS/key,card,key,contract,expected)
        records[key]=card
        nets[key]=meta
        basis=dict(menu=meta["prior"],head=meta["head"],prior=contract)
        if stable is None:
            stable=basis
            ids["prior"]=digest(stable)
        require(stable==basis,"different initial policy")
        ids[key]=digest(dict(**basis,model=meta["model"],gate=meta["cfg"]["gate"]))
    for key,m in nets.items():
        parent=m["cfg"]["parent"]
        expected=nets[f"{parent}-{m['rep']}"]["model"] if parent else None
        require(m["parent"]==expected,key+" parent differs")
    print("PASS",len(nets),"EMA files with matching parents, training counts and policy identities.",flush=True)
    return contract,ids,records


def seats(contract,ids):
    official={}
    count=Counter()
    for file in sorted(PROOF.glob("twin-*.json")):
        proof=load(file)
        key=proof["key"]
        if file.name=="twin-smoke.json":
            # The initial wiring test is separate and its temporary parameters are not distributed.
            require(key=="smoke-9101" and proof["campaign"]==contract,"unexpected smoke configuration")
            check_proof(proof)
            continue
        result=check_proof(proof,MODELS)
        require(proof["campaign"]==contract and proof["policy"]==ids[key],"two-process policy mismatch")
        for mode in MODES:
            d=result["modes"][mode]
            k=(key,mode)
            require(official.setdefault(k,d["digest"])==d["digest"],"inconsistent independent build")
            if file.name=="twin-"+key+".json":
                count["teams"]+=d["teams"]
                count["steps"]+=d["decisions"]
    require(set(official)=={(k,m) for k in ("full-9101","dread-9101","mixed-9101") for m in MODES}
            and count["teams"]==96,"published offline suite incomplete")
    print("PASS",count["teams"],"offline trajectories,",count["steps"],"actions. Rebuild counted only once.",flush=True)


def core(contract,ids,records,complete):
    folder=DOCS/"results-a10"
    text=(folder/"index.html").read_text(encoding="utf-8")
    data=json.loads(text.split('<script id="payload" type="application/json">',1)[1].split("</script>",1)[0])
    require(data["campaign"]==contract and (not complete or data["complete"] is True),"wrong or partial results")
    for key,record in data["training"].items():
        require(record==records[key],"training evidence mismatch on "+key)
    for label,cell in data["sets"].items():
        for key in cell["models"]:
            sig=load(folder/"scores"/label/(key+".json"))["identity"]
            require(sig["policy_sha256"]==ids[key],"published actor does not match score for "+key)
    verify_campaign(folder)


def extra():
    from stock_bundle import verify as verify_stock_bundle
    verify_stock_bundle(check_scores=True)
    subprocess.run([sys.executable,"-B","-S",str(ROOT/"tools/battles.py"),"--check"],check=True)
    def check(script,flag,folder):
        subprocess.run([sys.executable,"-B","-S",str(script),flag,str(DOCS/folder)],check=True)
    check(ROOT/"tools/a0_summary.py","--folder","results-a0")
    check(ROUTE/"rest_compare.py","--verify","results-rest")
    for split in ("dev","test"):
        check(ROUTE/"pick_report.py","--verify","results-pick-"+split)
        check(ROUTE/"stock_portable.py","--folder","results-stock-"+split)
    for item in ("card_prompts.py","continuity.py","matched_workers.py"):
        subprocess.run([sys.executable,"-B","-S",str(ROOT/"tools"/item)],check=True)
    requirements={"convert-9701":96,"within-9801":96,"within-9803":1}
    for name,size in requirements.items():
        path=PROOF/("seats-"+name+".json")
        packet=load(path)
        require(packet["key"]==name and len(packet["games"])==size,"incomplete adjusted policy verification")
        subprocess.run([sys.executable,"-B","-S",str(ROOT/"tools/twin_extras.py"),"check",str(path)],check=True)
    subprocess.run([sys.executable,"-B","-S",str(ROOT/"tools/mode_probe.py"),"check","--result",
                    str(DOCS/"results-transfer")],check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all",action="store_true",help="also verify supplemental studies, training controls and two-seat reproductions")
    args=p.parse_args()
    campaign,ids,records=actors()
    seats(campaign,ids)
    core(campaign,ids,records,args.all)
    if args.all:
        extra()
    print("PASS offline release. No game was started and no checkpoint was deserialized.")
