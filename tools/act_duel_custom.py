"""Compare one or two frozen Act 1 policies on an unscored, explicitly supplied start."""
import argparse
import json
import uuid
from pathlib import Path

import act_custom as old
import act_duel_bank as d
import act_duel_eval as ev
import act_duel_book as book
import act_duel_protocol as p
import act_relative as rel
import act_relative_eval as second
from act_base import ROOT,MODE,PLAN,require,headroom,bind,load,digest,sha,atomic,read_rows,write_rows
from act_replay import episode
from act_story import segment_titles
from local_review import validate_steps

KEYS = (*d.ARMS,*rel.ARMS[1:],"selected")


def resolve(keys,winner,seed,index):
    old.parameters([d.PARENT],seed,index)
    require(type(keys) is list and 1<=len(keys)<=2 and winner in rel.ARMS[1:] and
            all(type(k) is str and k in KEYS for k in keys),"choose one or two registered deployments")
    result = [winner if k=="selected" else k for k in keys]
    require(len({rel.ABS if k=="duo" else k for k in result})==len(keys),
            "duplicate deployment after resolving aliases")
    return result


def policy(key,models,chosen):
    if key in rel.ARMS:
        return second.policy(key,models,chosen)
    require(key in d.ARMS,"unknown deployment")
    return ev.heads(key,models[rel.ABS],chosen[rel.ABS]),()


def header(identity,keys,chosen,seed,index):
    return dict(schema="act-one-inspection/1",study=identity,requested=keys,
                models=resolve(keys,chosen["winner"],seed,index),seed=seed,index=index,priority=index%2,
                mode=MODE,ascension=10,seats=PLAN["seats"],scored=False,live=False,split="diagnostic")


def check_pair(records,items,traces):
    if len(records)==1:
        return None
    a,b = records
    first = next((i for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),None)
    room = items[0]["steps"][first]["room"] if first is not None else "Elite"
    require(room in d.ROOMS,"unexpected first change")
    at = p.fork(a,b,*traces,room)
    require((None if at is None else at[0])==first,"wrong first change")
    return first


def verify(root,study=None):
    if study is None:
        study = second.design("test")
    identity,_,_,_,_,chosen,_ = study
    data = load(root/"inspection.json")
    meta = data["settings"]
    require(set(data)=={"settings","traces","files","digest"} and
            data["digest"]==digest({k:v for k,v in data.items() if k!="digest"}) and
            meta==header(identity,meta["requested"],chosen,meta["seed"],meta["index"]) and
            data["files"]=={name:sha(root/name) for name in old.FILES},"invalid diagnostic")
    page = (root/"timeline.html").read_text(encoding="utf8")
    marker = '<script type="application/json" id="data">'
    require(page.count(marker)==1,"invalid timeline")
    info = json.loads(page.split(marker)[1].split("</script>",1)[0])
    items = info["runs"]
    records = read_rows(root/"games.jsonl.gz")
    for key,r,it,tr in zip(meta["models"],records,items,data["traces"],strict=True):
        result = d.c.game(r,meta["index"],meta["seed"],"diagnostic")
        d.c.verify_native(root/key,[r],[d.c.clean([result])])
        p.summarize(r,result,tr)
        validate_steps(r,it["steps"])
        require(it==dict(model=key,title=book.NAMES[key],split="diagnostic",game=episode(r),
                         tags=[f"第 {r['highest_floor']} 层",f"{r['steps']} 步"],steps=it["steps"]),
                "unexpected trajectory")
        print(key,"floor",r["highest_floor"],"act",r["highest_act"],"wins",r["fights_won"],
              "steps",r["steps"],r["trace"],flush=True)
    first = check_pair(records,items,data["traces"])
    require(page==book.detail(items,info["names"],meta["index"],diagnostic=True),"inconsistent timeline")
    if len(items)==2:
        print("First change (1-based)",first+1 if first is not None else "none")
    print("PASS unscored, offline",root/"timeline.html")


def run(a):
    require(a.pck.is_file() and a.pck.name.lower()=="slaythespire2.pck","game label package required")
    headroom(a.out)
    study = second.design("test")
    identity,assets,menu,nets,models,chosen,_ = study
    settings = header(identity,a.keys,chosen,a.seed,a.index)
    from act_merged import Fused
    from act_relative_model import Combined
    from act_model import torch
    from checks import checksum
    from names0 import build_names
    bind(a.out,assets[0])
    home = a.out/d.LOCAL
    headroom(home)
    root = home/"custom"/f"{a.seed}-{a.index}-{uuid.uuid4().hex[:10]}"
    root.mkdir(parents=True)
    base = Fused(a.parent,assets[0])
    records,items,traces = [],[],[]
    from act_duel_export import validate_custom
    with checksum(a.native):
        for requested,k in zip(settings["requested"],settings["models"],strict=True):
            headroom(a.out)
            headroom(home)
            base_pi = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
            weights,split = policy(k,models,chosen)
            if requested in ("duo","selected"):
                packet = validate_custom(study,requested)
                require((weights,tuple(split))==(packet["duel"],tuple(packet["relative"])),
                        "mismatched policy alias")
                weights,split = packet["duel"],tuple(packet["relative"])
            pi = Combined(book.Tap(base_pi),weights,split)
            r,item,trace = book.capture(root,pi,k,a.index,None,seed=a.seed)
            records.append(r)
            items.append(item)
            traces.append(trace)
            del pi,base_pi
    base.fixed()
    require(not torch.cuda.is_initialized(),"unexpected GPU load")
    check_pair(records,items,traces)
    names = segment_titles(a.pck,build_names(a.pck,items,[],records))
    write_rows(root/"games.jsonl.gz",records)
    page = book.detail(items,names["names"],a.index,diagnostic=True)
    (root/"timeline.html").write_text(page,encoding="utf8",newline="\n")
    data = dict(settings=settings,traces=traces,files={name:sha(root/name) for name in old.FILES})
    data["digest"] = digest(data)
    atomic(root/"inspection.json",data)
    verify(root,study)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    play = sub.add_parser("run")
    play.add_argument("--seed",required=True)
    play.add_argument("--index",type=int,default=0)
    play.add_argument("--keys",nargs="+",choices=KEYS,default=[d.PARENT,"selected"])
    play.add_argument("--parent",type=Path,default=ROOT/".local/published")
    play.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    play.add_argument("--pck",type=Path,required=True)
    play.add_argument("--native",type=Path)
    sub.add_parser("verify").add_argument("--folder",type=Path,required=True)
    args = cli.parse_args()
    if args.action=="run":
        run(args)
    else:
        verify(args.folder)
