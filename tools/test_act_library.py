"""Portable checks for a local review index. All data in this test are synthetic."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from act_base import require
from act_library import action,preview,render
from act_followup_steps import reader
from test_act_choice import reject


def test():
    def step(i,j):
        return dict(step=i,seat=0,floor=3,act=1,hp=[15,19],hp_after=[23,19],block=[0,0],gold=[8,8],
                    energy=3,kind="REST",combat=False,round=0,enemies=[],selected=j,
                    options=[dict(native=t,verb="CHOOSE_OPTION",label="CHOOSE_OPTION/REST_OPTION/"+k)
                             for t,k in enumerate(("HEAL","SMITH"))])
    a,b = [step(0,j) for j in (0,1)]
    sx = dict(step(1,0),kind="CARD_SELECT",options=[dict(verb="SELECT_CARD",card="MASK")])
    cx = dict(step(2,0),kind="CARD_SELECT",options=[dict(verb="CONFIRM_SELECTION")])
    names = {"cards":{"MASK":"<example>"}}
    require(action([b,sx,cx],0,names)=="升级「<example>」" and action([b,sx],0,names)=="升级" and
            action([b,sx,dict(cx,seat=1)],0,names)=="升级","unsupported smith claim")
    def game(k,v):
        g = dict(index=0,floor=7,seed="DEMO",wins=1,act=1,trace=k,clear=0,steps=len(v))
        return dict(model=k,split="test",game=g,steps=v)
    x,y = "joined","new-rest"
    runs = [game(x,[a]),game(y,[b,sx,cx])]
    groups = {r["model"]:[dict(r["game"],battles=1,enter=0,act3=0,win=0,both2=0,boss=0,last_enemy="")]
              for r in runs}
    def build(items):
        page = reader(items,names,"choices",0)
        require("location.hash==='#fork'" in page,"no deep link")
        return preview(page,"choices",0,x,y,groups,["test"])
    card = build(runs)
    with TemporaryDirectory() as tmp:
        out = render([card],Path(tmp))
        require("<example>" not in out and "&lt;example&gt;" in out and "恢复 8 点" in out and
                'href="choices/steps-0-joined-new-rest.html#fork"' in out,"lost or unescaped comparison")
    for attr,val in (("seat",1),("floor",2),("gold",[4,4])):
        wrong = deepcopy(runs)
        wrong[0]["steps"][0][attr] = val
        reject(lambda:build(wrong))
    bad = deepcopy(runs)
    bad[1]["game"]["trace"] = "altered"
    reject(lambda:build(bad))
    print("PASS local review pair, same openings, upgrade confirmation, escaping and deep links")


if __name__=="__main__":
    test()
