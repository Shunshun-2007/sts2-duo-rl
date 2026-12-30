"""Re-run the predeclared rest-combat arm without a learned change to travel votes."""
from pathlib import Path

import act_cross as x
from act_base import ROOT,PARENT,STOCK_FILE,card_state,load,digest,normalized
from act_twin import WIRE
from act_choice_fit import WIDTH
from act_choice_twin import source
from act_encounter_twin import args,run_panel

MODEL = "rest-combat"
SCHEMA = "cross-seats/1"


def coefficients(menu):
    # The fixed-width worker keeps its original legal winner on a zero tie.
    return {"route":[0.]*WIDTH["route"],"rest":menu["rest"]}


def binding():
    identity,previous,(bank,route,menu,policies),coeff,experts = x.binding()
    doc = load(x.TARGET/"test.json")
    rows = x.validate(doc,identity,previous)[MODEL]
    packet = dict(campaign=load(ROOT/"models/a10/index.json")["identity"],parent=bank["design"]["models"][PARENT],
                  stock=load(STOCK_FILE)["final"]["actor"],cards=card_state(),heads=policies["deck-E"]["heads"],
                  route=route,prep=menu,coeff=coefficients(coeff),experts=experts)
    tag = dict(schema=WIRE,model=MODEL,live=False,test=identity,source=doc["digest"],builder=normalized(Path(__file__)),
               code=source(True),weights=digest(packet))
    return tag,packet,rows,bank


if __name__=="__main__":
    run_panel(args(__doc__),binding(),x.LOCAL,x.TARGET/"seats.json",SCHEMA,MODEL)
