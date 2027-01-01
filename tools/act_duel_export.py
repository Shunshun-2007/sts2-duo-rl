"""Export inference-only policy adjustments selected on dev. No test outcomes are used."""
import argparse
import json

import act_duel_bank as bank
import act_duel_eval as first
import act_duel_twin as twin
import act_relative as rel
import act_relative_eval as second
from act_base import MODE,PARENT,ROOT,require,digest,load
from campaign import verify_ema

DEST = bank.PUBLIC/"deploy"


def check_packet(actual,expected,identifier):
    require(actual==expected and digest(actual)==identifier and set(actual["duel"])==set(bank.ROOMS),
            "deployment differs from frozen weights")
    return actual


def validate_custom(study,key):
    """Load a packet for an unscored custom replay and compare every adjustment to the frozen source."""
    label = study[5]["winner"] if key=="selected" else rel.ABS
    require(key in ("selected","duo"),"unknown deployment")
    _,_,_,_,models,selection,_ = study
    tag,expected,_ = twin.deployment(study[:6],None,(label,*second.policy(label,models,selection)))
    return check_packet(load(DEST/(key+".json")),expected,tag["weights"])


def payload(value):
    return (json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode("utf8")


def file(name,value,write):
    path = DEST/(name+".json")
    data = payload(value)
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    require(path.read_bytes().replace(b"\r\n",b"\n")==data,"different inference file "+name)
    return len(data)


def verify(write=False,check_scores=False):
    original = first.design("test")
    other = second.design("test")
    require(original[5]==other[5][rel.ABS],"different original deployment")
    label = other[5]["winner"]
    a,b = twin.deployment(original,None),twin.deployment(
        other[:6],None,(label,*second.policy(label,other[4],other[5])))
    base = ROOT/"models/a10"/PARENT
    ema = verify_ema(base,PARENT,a[1]["campaign"])
    info = dict(schema="silent-a10-deployments/1",seats=["SILENT","SILENT"],mode=MODE,ascension=10,
                live=False,base=PARENT,ema_sha256=ema["sha256"],artifacts={})
    if write:
        DEST.mkdir(exist_ok=True,parents=True)
    for key,(tag,packet,_) in zip(("duo","selected"),(a,b),strict=True):
        require(packet["parent"]==ema["model"] and a[1]["campaign"]==packet["campaign"] and
                tag["source"] is None and not tag["live"],"unexpected parent or outcome dependency")
        size = file(key,packet,write)
        validate_custom(other,key)
        if check_scores:
            actual,copy,_,_ = twin.binding(key=="selected")
            require(actual==dict(tag,source=actual["source"]) and copy==packet,"different tested weights")
        info["artifacts"][key] = dict(model=tag["model"],formula=packet["relative"],contract=tag["test"],
            code=tag["code"],weights=tag["weights"],bytes=size,
            rooms={k:v["model"] for k,v in packet["duel"].items()})
        print(key,tag["model"],size,"bytes",tag["weights"],flush=True)
    file("index",info,write)
    print("PASS inference-only packets, base EMA and frozen deployments")
    return info


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check-scores",action="store_true")
    opts = parser.parse_args()
    verify(opts.write,opts.check_scores)
