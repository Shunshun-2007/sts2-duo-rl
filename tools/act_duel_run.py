"""Play the validation or pre-registered 2x2 test. One live host, one policy forward per accepted step."""
import uuid

import act_base as b
import act_duel as u
import act_duel_bank as d
import act_duel_protocol as p
from act_base import (BATCH,MODE,now,require,load,atomic,agreement,digest,write_rows,read_rows,headroom)
from act_duel_eval import heads,design,compact,content
from act_duel_model import Agent,torch
from act_merged import Fused
from stock_cli import files
from checks import checksum
from venue import reconcile


def combine(raw,values,entries):
    rows = []
    for r,s,entry in zip(raw,values,entries,strict=True):
        require(set(entry)=={"index","trace","entries"} and
                (entry["index"],entry["trace"])==(r["index"],r["trace"]),"wrong monitor record")
        rows.append(p.summarize(r,s,entry["entries"]))
    return rows


def trial(folder,key,identity,i,tokens,split,agent):
    folder.mkdir(parents=True,exist_ok=True)
    stamp = folder/f"done-{i//BATCH:03}.json"
    if not stamp.exists():
        require(agent is not None,"missing audited block")
        home = folder/f"batch-{i//BATCH:03}-{uuid.uuid4().hex[:10]}"
        home.mkdir()
        meta = d.c.generate(home,agent,i,tokens,split)
        raw = read_rows(home/"games.jsonl.gz")
        values = [d.c.game(r,j,s,split) for j,(s,r) in enumerate(zip(tokens,raw,strict=True),i)]
        native = reconcile(home/"native/host-0.log",raw,MODE)
        d.c.verify_native(home,raw,[native])
        require(native==d.c.clean(values) and meta["calls"]==native["decisions"],"native count mismatch")
        entries = [dict(index=r["index"],trace=r["trace"],entries=t)
                   for r,t in zip(raw,agent.records,strict=True)]
        combine(raw,values,entries)
        write_rows(home/"public.jsonl.gz",entries)
        meta.update(id=identity,key=key,offset=i,seeds=digest(list(tokens)),split=split,files=files(home))
        atomic(stamp,meta)
    else:
        raw,values,native,_ = d.c.block(folder,key,identity,i,tokens,split,None)
        meta = load(stamp)
        home = agreement(folder,meta)
    records = read_rows(home/"public.jsonl.gz")
    v = combine(raw,values,records)
    return raw,v,[native,meta["seconds"]],[r["entries"] for r in records]


def smoke(home):
    study,assets,menu,nets,_ = u.study(qa=True)
    eligible = sorted((p for p in home.glob("qa-*") if (p/"joint/done-000.json").is_file() and
                       load(p/"lock.json")==dict(id=study["identity"])),key=lambda v:v.stat().st_mtime)
    require(eligible,"run duel-qa first")
    trained = eligible[-1]
    heads = {}
    for room in d.ROOMS:
        folder = trained/room
        mark = load(folder/"done-000.json")
        saved = load(agreement(folder,mark)/"state.json")
        require(mark["after"]==digest(saved) and saved["epoch"]==u.BLOCK and
                u.model_id(saved["ema"])==mark["updates"][-1]["ppo"]["ema"],"wrong smoke model")
        heads[room] = {"qa":saved["ema"]}
    return "qa-"+study["identity"],assets,menu,nets,heads,dict.fromkeys(d.ROOMS,"qa")


def evaluate(a):
    qa = a.action=="qa"
    split = "train" if qa else a.action
    home = a.out/d.LOCAL
    root = home/("eval-qa-"+uuid.uuid4().hex[:10] if qa else split)
    headroom(a.out)
    headroom(home)
    identity,assets,menu,nets,models,selected = smoke(home) if qa else design(split)
    protocol = "test" if qa else split
    n = 12 if qa else (a.until or d.SIZES[split])
    require((qa and not (a.audit or a.until)) or (not qa and 0<n<=d.SIZES[split] and n%BATCH==0 and
            (not a.audit or n==d.SIZES[split])),"incomplete evaluation budget")
    b.bind(a.out,assets[0])
    b.bind(root,dict(id=identity))
    base = None if a.audit else Fused(a.parent,assets[0])
    names = p.DEV if split=="dev" else d.ARMS
    doc = dict(id=identity,split=split,groups={k:dict(rows=[],batches=[]) for k in names},edges={})
    def play(i,keys,edges,skip=()):
        panel = d.tokens(split)[i:min(n,i+BATCH)]
        raw,public = {},{}
        for k in keys:
            for folder in (a.out,home,root):
                headroom(folder)
            actor = None
            if base is not None and k not in skip:
                parent = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
                actor = Agent(parent,heads(k,models,selected),capture=True)
            raw[k],rows,proof,public[k] = trial(root/k,k,identity,i,panel,split,actor)
            group = doc["groups"][k]
            if k in skip:
                require(group["rows"][i:i+len(panel)]==rows and group["batches"][i//BATCH]==proof,
                        "isolated deployment changed")
            else:
                group["rows"].extend(rows)
                group["batches"].append(proof)
        for x,y,room in edges:
            paired = zip(raw[x],raw[y],public[x],public[y],strict=True)
            differences = [p.fork(a,z,e,h,room) for a,z,e,h in paired]
            doc["edges"].setdefault(x+"|"+y,[]).extend(differences)
            groups = doc["groups"]
            for j,delta in enumerate(differences,i):
                p.check_difference(groups[x]["rows"][j],groups[y]["rows"][j],delta,room)
        if protocol=="test":
            p.check_square([doc["edges"][x+"|"+y][i:] for x,y,_ in edges])
        if not a.audit or i+len(panel)==n:
            print(now()[11:19],a.action,"matched",i+len(panel),"/",n,"new arms",len(keys)-len(skip),flush=True)

    with checksum(a.native):
        for i in range(0,n,BATCH):
            play(i,names[:-1] if split=="dev" else names,p.edges(protocol))
        if split=="dev" and n==d.SIZES[split]:
            selected = p.pick({k:v["rows"] for k,v in doc["groups"].items()})
            print("Frozen validation choice",selected,flush=True)
            used = tuple(p.chosen_key(k,selected) for k in d.ROOMS)
            for i in range(0,n,BATCH):
                play(i,(*used,"duo"),p.edges("dev",selected)[-2:],used)
    if base:
        base.fixed()
    require(not torch.cuda.is_initialized(),"unexpected GPU use")
    if qa:
        coverage = {k:sum(any(v is not None for v in doc["edges"][x+"|"+y])
                          for x,y,r in p.SQUARE if r==k) for k in d.ROOMS}
        require(all(coverage.values()),"QA needs at least one actual change per room")
        print("PASS unscored test harness on training seeds",coverage)
    elif n==d.SIZES[split]:
        doc["selected"] = selected
        doc["digest"] = digest(doc)
        p.validate(doc,identity,split,selected)
        local = root/"verified.json"
        if not a.audit:
            compact(local,doc)
        else:
            require(load(local)==doc,"raw audit differs")
            dest = d.OUT/(split+".json")
            if dest.exists():
                original = load(dest)
                p.validate(original,identity,split,selected)
                require(content(doc)==content(original),"different deployment outcomes")
            else:
                compact(dest,doc)
            print("PASS published ledger verified",content(doc))
    print("PASS",a.action,n,"paired resets, scope and host checks")
