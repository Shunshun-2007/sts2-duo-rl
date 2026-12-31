"""Reproduce one unscored custom run with the existing pair of isolated policy processes."""
import argparse
from pathlib import Path

import act_choice_twin as menu
import act_encounter_twin as full
import act_cross_twin as recommended
import act_custom as local
from act_base import ROOT,require,digest,load,read_rows
from act_seat_panel import welcome,checked

DEPLOY = {"joint":menu,"vs-early":full,"rest-combat":recommended}


def case(out,folder,model):
    folder = folder.resolve(strict=True)
    require(model in DEPLOY and folder.parent==(out/"custom").resolve(strict=True) and folder.is_dir(),
            "use a local custom session and a supported shared deployment")
    work = folder/"workers"/model
    require(work.resolve()==work,"unexpected custom worker destination")
    return work


def reference(doc,model,worker):
    settings = doc["settings"]
    require(model in DEPLOY and model in settings["models"] and settings["split"]=="diagnostic"
            and settings["live"] is settings["scored"] is False and worker["model"]==model
            and worker["live"] is False,"no matching unscored run for this worker")
    index = settings["models"].index(model)
    src = doc["receipts"][index]
    require(src["key"]==model and src["score"]["seed"]==settings["seed"] and
            src["score"]["index"]==settings["index"],"different model or reset")
    # Only the approved parameter packet and seat projection go into the policy processes.
    tag = dict(schema=worker["schema"],model=model,live=False,scored=False,scope="custom-workers/1",
               source=doc["digest"],code=worker["code"],weights=worker["weights"],indices=[settings["index"]])
    return tag,src["score"],index


def match(row,expected,proof):
    seats = [sum(m[1]==i for m in expected["moves"]) for i in (0,1)]
    require(all(row[k]==expected[k] for k in ("initial","moves","trace","seed","index","priority",
            "confirmed_use","result","hp","highest_floor","highest_act")) and
            proof["games"][0]["seats"]==seats,"two-process action history disagrees")
    return seats


def check_run(work,tag,score,expected):
    files = list(work.glob("twin-*/proof.json"))
    require(len(files)==1,"expected one complete, local, two-seat verification")
    home = files[0].parent
    proof = checked(load(files[0]),tag,[score])
    require(digest(load(home/"weights.json"))==tag["weights"],"changed packet")
    game = home/"game"
    row, = read_rows(game/"games.jsonl.gz")
    local.c.verify_native(game,[row],proof["native"])
    # The frozen worker harness calls every replay 'test'. This row stays in the custom
    # directory only, scoped by an unscored receipt. It is never a panel input.
    require(local.c.game(row,score["index"],score["seed"],"test")==score,"different seat result")
    seats = match(row,expected,proof)
    print("PASS unscored offline workers",tag["model"],score["seed"],"index",score["index"],
          "decisions",*seats,"total",sum(seats),"trace",score["trace"],flush=True)
    return files[0]


def run(a):
    work = case(a.out,a.folder,a.model)
    doc = local.verify(a.folder,local.f.study()[0])
    binding,packet,_,bank = DEPLOY[a.model].binding()
    tag,score,index = reference(doc,a.model,binding)
    require(digest(packet)==tag["weights"],"unexpected policy packet")
    expected = read_rows(a.folder/"games.jsonl.gz")[index]
    if a.action=="run" and not any(work.glob("twin-*/proof.json")):
        from checks import checksum
        from shared_duo import runtime,torch
        from stock_spec import design
        runtime()
        require(digest(design(a.parent)[0])==bank["design"]["stock_digest"],"base identity")
        welcome(a.out)
        with checksum(a.native):
            menu.replay(a,work,tag,packet,[score])
        require(not torch.cuda.is_initialized(),"unexpected GPU load")
    else:
        print("Reading existing receipts. No new host or worker run.")
    print("Receipt",check_run(work,tag,score,expected))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","verify"))
    p.add_argument("--model",choices=tuple(DEPLOY),default=local.DEFAULT)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    run(p.parse_args())
