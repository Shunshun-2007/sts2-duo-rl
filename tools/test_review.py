"""Small stdlib checks of inspection parameters, candidate order, transitions and HTML embedding."""
from pathlib import Path
from copy import deepcopy
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"training/sts2-duo/route"))
from local_review import parameters, validate_steps, render, require


def reject(action):
    try:
        action()
    except RuntimeError:
        return
    raise AssertionError("invalid diagnostic accepted")


def main():
    args=["Standard",["prior","full-9101"],["000DU0LAB001","000DU0LAB002"],0]
    parameters(*args)
    for field,value in ((0,"Standard/A0"),(1,[]),(1,["prior","prior"]),(2,["OOOOOO000111"]),
                        (2,["000DU0LAB002"]*2),(2,["000DU0LAB00"]),(3,-1)):
        trial=deepcopy(args)
        trial[field]=value
        reject(lambda:parameters(*trial))

    choices=[dict(native=i,label=letter,score=z,verb_id=1) for i,letter,z in [(5,"A",-0.5),(9,"B",0.4)]]
    steps=[dict(step=0,seat=1,combat=False,options=choices,hp_after=[6,7],selected=1)]
    row=dict(steps=1,moves=[[9,1,1,0,2]],menu=[dict(step=0,options=["A","B"],move="B",selected=1)],hp=[6,7])
    validate_steps(row,steps)
    for field,value in (("step",1),("hp_after",[7,7]),("seat",0),("selected",0),("combat",True)):
        reject(lambda:validate_steps(row,[dict(steps[0],**{field:value})]))
    for field,value in (("native",5),("score",float("inf")),("score",-0.5),("verb_id",2),("label","A")):
        trial=deepcopy(steps)
        trial[0]["options"][1][field]=value
        reject(lambda:validate_steps(row,trial))
    special="</script><script>alert(42)</script>"
    items=[dict(model="prior",title=special)]
    html=render(items,{},"Dread",True)
    require(special not in html and "恐惧 A10" in html and "STANDARD A0" not in html,"unsafe local rendering")
    packed=html.split('id="data">',1)[1].split("</script>",1)[0]
    require(json.loads(packed)["runs"]==items,"escaped data changed")
    print("PASS A10 inspection parameters, 17 invalid cases, diagnostic HTML")


if __name__=="__main__":
    main()
