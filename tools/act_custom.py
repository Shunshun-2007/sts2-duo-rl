"""Inspect one custom Standard A10 start with the frozen double-Silent policy or an ablation pair."""
import argparse
import json
from pathlib import Path
import re
import uuid

import act_factor as f
import act_encounter as e
import act_confirm as c
from act_base import (ROOT,MODE,PLAN,bind,require,headroom,atomic,load,digest,sha,read_rows,write_rows)
from act_followup_steps import capture,reader
from act_library import divergence,TOPICS
from act_replay import episode
from local_review import label,wire_id,summarize,validate_steps

SCHEMA = "double-silent-custom/1"
DEFAULT = "rest-combat"
KEYS = tuple(dict.fromkeys((*f.ARMS,*e.TIERS)))
FILES = ("games.jsonl.gz","timeline.html")


def parameters(keys,seed,index):
    require(type(keys) is list and 1<=len(keys)<=2 and all(type(k) is str for k in keys)
            and len(set(keys))==len(keys)
            and set(keys)<=set(KEYS),"choose one or two different frozen agents")
    require(type(seed) is str and re.fullmatch("[0-9A-HJ-NP-Z]{12}",seed) and
            label(wire_id(seed))==seed,"12 uppercase base-34 symbols, no I or O")
    require(type(index) is int and 0<=index<=2147483647,"invalid start index")


def agent(base,assets,folder,key,menus,nets):
    if key in f.ARMS:
        return f.policy(base,assets,folder,key,menus,nets)
    from act_encounter_actor import policy
    return policy(base,assets,folder,key,menus,nets)


def header(identity,keys,seed,index):
    parameters(keys,seed,index)
    return dict(schema=SCHEMA,study=identity,models=keys,seed=seed,index=index,mode=MODE,ascension=10,
                seats=PLAN["seats"],split="diagnostic",scored=False,live=False,workers=1,
                scheduler=PLAN["scheduler"],priority=index%2)


def verify(folder,identity):
    root = Path(folder)
    data = load(root/"inspection.json")
    require(set(data)=={"settings","receipts","hashes","digest"} and
            data["digest"]==digest({k:v for k,v in data.items() if k!="digest"}),"invalid inspection")
    d = data["settings"]
    keys,seed,index = d["models"],d["seed"],d["index"]
    require(digest(d)==digest(header(identity,keys,seed,index)),"different policy, seed, priority or scope")
    require(data["hashes"]=={name:sha(root/name) for name in FILES},"modified run or viewer")
    page = (root/"timeline.html").read_text(encoding="utf8")
    mark = '<script type="application/json" id="data">'
    require(page.count(mark)==1,"unknown step viewer")
    info = json.loads(page.split(mark)[1].split("</script>",1)[0])
    items = info["runs"]
    require(len(items)==len(keys)==len(data["receipts"]),"missing inspection or extra model")
    records = read_rows(root/"games.jsonl.gz")
    for k,r,it,source in zip(keys,records,items,data["receipts"],strict=True):
        g = summarize(r,MODE,seed,index)
        c.verify_native(root/k,[r],source["native"])
        require(source==dict(key=k,trace=g["trace"],steps=g["steps"],native=source["native"],
                             score=c.game(r,index,seed,"diagnostic")) and
                it==dict(model=k,title=TOPICS[k]+"（"+k+"）",split="diagnostic",game=episode(r),
                         tags=[f"第 {g['floor']} 层",f"{g['steps']} 步"],steps=it["steps"]) and
                source["native"]==[c.clean([source["score"]])],"unmatched inspection")
        validate_steps(r,it["steps"])
        require(g["initial"]==records[0]["initial"],"different resets")
        print(k,"floor",g["floor"],"act",g["act"],"wins",g["wins"],"steps",g["steps"],
              "seats",g["seat0"],g["seat1"],"trace",g["trace"],flush=True)
    if len(items)==2:
        j = divergence(items[0]["steps"],items[1]["steps"])
        require((j is None)==(records[0]["trace"]==records[1]["trace"]),"unexplained divergence")
        print("First change (1-based)",j+1 if j is not None else "none")
    require(page==reader(items,info["names"],"diagnostic",index),"inconsistent timeline")
    print("PASS custom only, unscored, offline",root/"timeline.html")
    return data


def run(a):
    parameters(a.keys,a.seed,a.index)
    require(a.pck.is_file() and a.pck.name.lower()=="slaythespire2.pck","game package required")
    headroom(a.out)
    identity,assets,menus,nets = f.study()
    settings = header(identity,a.keys,a.seed,a.index)
    from act_merged import Fused
    from act_model import torch
    from checks import checksum
    from names0 import build_names
    from act_story import segment_titles
    bind(a.out,assets[0])
    base = Fused(a.parent,assets[0])
    root = a.out/"custom"/f"{a.seed}-{a.index}-{uuid.uuid4().hex[:10]}"
    root.mkdir(exist_ok=False,parents=True)
    records,items,receipts = [],[],[]
    with checksum(a.native):
        for k in a.keys:
            headroom(a.out)
            pi = agent(base,assets,a.out,k,menus,nets)
            r,it,source = capture(root,pi,"diagnostic",k,a.index,a.seed,None)
            source["score"] = c.game(r,a.index,a.seed,"diagnostic")
            it["title"] = TOPICS[k]+"（"+k+"）"
            records.append(r)
            items.append(it)
            receipts.append(source)
            del pi
    require(not torch.cuda.is_initialized(),"unexpected GPU load")
    names = segment_titles(a.pck,build_names(a.pck,items,[],records))
    write_rows(root/"games.jsonl.gz",records)
    page = reader(items,names["names"],"diagnostic",a.index)
    (root/"timeline.html").write_text(page,encoding="utf8",newline="\n")
    data = dict(settings=settings,receipts=receipts,hashes={name:sha(root/name) for name in FILES})
    data["digest"] = digest(data)
    atomic(root/"inspection.json",data)
    verify(root,identity)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    play = sub.add_parser("run")
    play.add_argument("--seed",required=True)
    play.add_argument("--keys",nargs="+",choices=KEYS,default=[DEFAULT])
    play.add_argument("--index",type=int,default=0)
    play.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    play.add_argument("--parent",type=Path,default=ROOT/".local/published")
    play.add_argument("--pck",type=Path,required=True)
    play.add_argument("--native",type=Path)
    sub.add_parser("verify").add_argument("--folder",type=Path,required=True)
    args = p.parse_args()
    if args.action=="run":
        run(args)
    else:
        verify(args.folder,f.study()[0])
