"""Two local seat processes, identical weights, independent observations. No online session."""
import argparse
from pathlib import Path

from act_base import (ROOT,BATCH,PARENT,STOCK_FILE,load,require,digest,card_state)
from act_choice import written
from act_choice_twin import source,replay
from act_seat_panel import blocks,checked,read_block,welcome
from act_twin import WIRE
from act_encounter import N,TARGET,ROOTDIR,study,deploy,validate

OUTPUT = TARGET/"seats.json"
SCHEMA = "encounter-seats/1"


def binding():
    reg,(bank,route,menu,policies) = study()
    ref,coeff,experts = deploy(reg)
    doc = load(TARGET/"test.json")
    rows = validate(doc,ref)["vs-early"]
    packet = dict(campaign=load(ROOT/"models/a10/index.json")["identity"],parent=bank["design"]["models"][PARENT],
                  stock=load(STOCK_FILE)["final"]["actor"],cards=card_state(),heads=policies["deck-E"]["heads"],
                  route=route,prep=menu,coeff=coeff,experts=experts)
    tag = dict(schema=WIRE,model="vs-early",live=False,test=ref,source=doc["digest"],
               code=source(True),weights=digest(packet))
    return tag,packet,rows,bank


def verify(doc,tag,rows):
    require(tag["model"]=="vs-early" and tag["live"] is False and set(doc)=={"schema","panels"} and
            doc["schema"]==SCHEMA and len(rows)==N and len(doc["panels"])==N//BATCH,"incomplete panel")
    counts = [0,0]
    for i,t,group in blocks(tag,rows,N):
        checked(doc["panels"][i],t,group)
        for seat,client in enumerate(doc["panels"][i]["clients"]):
            counts[seat] += client["calls"]
    require(sum(counts)==sum(x["steps"] for x in rows),"missing decisions")
    return counts


def main(a):
    tag,packet,rows,bank = binding()
    require(a.action=="run" or not a.until,"verify all runs")
    if a.action=="verify":
        counts = verify(load(OUTPUT),tag,rows)
    else:
        if a.action=="run":
            from checks import checksum
            from shared_duo import runtime
            from stock_spec import design
            runtime()
            require(digest(design(a.parent)[0])==bank["design"]["stock_digest"],"base identity")
        panels = []
        for i,t,group in blocks(tag,rows,a.until or N):
            folder = a.out/ROOTDIR/"seats"/f"block-{i:03}"
            if a.action=="run" and not any(folder.glob("twin-*/proof.json")):
                welcome(a.out)
                with checksum(a.native):
                    replay(a,folder,t,packet,group)
            panels.append(read_block(folder,t,group))
            print("Verified offline vs-early",(i+1)*BATCH,"/",N,flush=True)
        if a.action=="run":
            return
        doc = dict(schema=SCHEMA,panels=panels)
        counts = verify(doc,tag,rows)
        written(OUTPUT,doc,True)
    print("PASS",N,"vs-early teams",counts,"decisions by seat")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("verify","export","run"))
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--native",type=Path)
    main(p.parse_args())
