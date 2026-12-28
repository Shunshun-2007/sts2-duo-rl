"""Audit QA, direct-target responses, replay traces, and unselected training failures without PyTorch."""
from compare0 import *
from replay0 import read_cases
from refine0 import PARAM,model_dir
from baseline import compare as same
import math


def original_qa(out,proof):
    qa=load(proof/"summary.json")
    rows=read_rows(proof/"games.jsonl.gz")
    require(len(rows)==20 and len(qa["gradient"])==4 and qa["zero_reward"]["actor_updates"]==0,
            "QA support changed")
    require(qa["native"]==load(proof/"hosts"/"counters.json"),"QA counters")
    host_counts(proof/"hosts",rows)
    first=out/"baseline-qa"
    doc=load(out/"registration.json")
    def bundle(key,n):
        tasks=[(label(QA[192+i]),i,"qa") for i in range(n)]
        return receipts(first/key,tasks,doc["interface"],digest(doc["identity"]["init"]))
    base=bundle("first",12)
    same(base[:4],bundle("repeat",4))
    same(rows[:4],base[:4])
    return qa,rows


def fixed_proof(main,out,proof0,report):
    folder=main/"validation"
    doc=load(folder/"summary.json")
    require(doc["interface"]==report["core"] and doc["evaluation"]==report["eval"] and
            doc["scope"]==report["supplement"] and doc["shared"]==sha(folder/"shared.jsonl.gz")
            and doc["thorns"]==sha(folder/"thorns.json"),"evaluation audit signature")
    rows=read_rows(folder/"shared.jsonl.gz")
    host_counts(folder/"native",rows)
    same([{k:v for k,v in x.items() if k!="effects"} for x in proof0[4:]],rows)
    scores=load(folder/"thorns.json")
    candidates=dict(report["panels"]["dev"])
    candidates.update({k:report["panels"]["refine"][k] for k in PARAM})
    require(doc["refine"]==report["extra"]["identity"],"refinement identity")
    require(set(scores)==set(candidates) and set(doc["checks"])==set(candidates)-{"baseline"} and
            doc["tested"]+1==len(scores),"missing fixed model")
    total=0
    for name,item in doc["checks"].items():
        inv=item["invariance"]
        total+=inv["privacy"]
        require(item["signature"]==candidates[name]["policy"] and inv["max_padding_error"]<5.e-5
                and inv["privacy"]>0 and inv["privacy"]==2*sum(inv["tags"].values()),"visibility tests failed")
        origin=MAIN if name in OFF else name.replace("restricted-","focus-")
        final=load((model_dir(out/"refine",name) if name in PARAM else main/"train"/origin)/"final.json")
        use=bool(final["updates"]) and params(final["arm"])["combat"] and name!="off_combat"
        if use:
            require(all(item["changed_layers"].values()),"incomplete unfreezing")
        power=use and params(final["arm"])["powers"] and name!="mask_status"
        require((max(inv["power_controls"])>0)==power,"power sensitivity mismatch")
        if name in FIX or name in PARAM:
            require(all(v>0 for v in doc["restrictions"][name].values()),"no scope support")
    require(doc["mutations"]==total and scores[MAIN]==scores[FIX[0]]==scores["off_economy"]
            and scores["baseline"]==scores["off_combat"],"same-frame audit")
    baseline=scores["baseline"]
    keys=lambda seq:[(s["seed"],s["step"],s["seat"],s["hp"],s["block"]) for s in seq]
    require(baseline and len(set(keys(baseline)))==len(baseline),"repeated thorn cases")
    paired={}
    for name,seq in scores.items():
        require(keys(baseline)==keys(seq),"non-paired attack chances")
        gaps=[x["margin"] for x in seq if x["margin"] is not None]
        paired[name]=dict(n=len(seq),direct=sum(x["hit"] for x in seq),margin=mean(gaps) if gaps else None,
             hidden=sum(x["hidden_hit"] for x in seq),
             prevented=sum(x["hidden_hit"] and not x["hit"] for x in seq),
             induced=sum(x["hit"] and not x["hidden_hit"] for x in seq),
             gap_change=mean(x["margin"]-x["hidden_margin"] for x in seq if x["margin"] is not None) if gaps else None,
             danger=sum(x["danger"] for x in seq),chosen_danger=sum(x["unsafe"] for x in seq),
             attack_to_other=sum(a["hit"] and not b["hit"] for a,b in zip(baseline,seq)),
             other_to_attack=sum(b["hit"] and not a["hit"] for a,b in zip(baseline,seq)))
    doc["paired"]=paired
    return doc,scores


def scope_risk(main,out,report):
    folder=main/"risk"
    proof=load(folder/"cases.json")
    require(proof["interface"]==report["core"] and proof["evaluation"]==report["eval"],"risk identity")
    data=proof["cases"]
    native_receipts=[x["receipt"] for x in data]
    require(native(folder/"host.log",native_receipts)==proof["native"],"risk counters")
    population=[]
    for name in [*ALL,*PARAM]:
        source=model_dir(out/"refine",name) if name in PARAM else main/"train"/name
        for file in sorted(source.glob("block-*/e??.jsonl.gz")):
            for r in read_rows(file):
                f=r["final_action"]
                if r["result"]=="loss" and f["combat"] and f["move"].startswith("PLAY_CARD/"):
                    population.append((name,r))
    require(len(population)==len(data),"terminal cases missing")
    for (name,r),x in zip(population,data,strict=True):
        obs=x["observation"]
        last=r["final_action"]
        o=obs["options"][x["sampled"]]
        require(x["source"]==name and x["index"]==r["index"] and x["version"]==r["version"] and
                x["trace"]==r["trace"] and x["seed"]==r["seed"] and x["receipt"]["steps"]==r["steps"] and
                o["label"]==last["move"] and o["native"]==r["moves"][-1][0] and obs["hp"]==last["hp"]
                and obs["block"]==last["block"] and obs["step"]==r["steps"]-1,"risk binding")
        require(set(x["scores"])=={"baseline",MAIN,"mask_status",*PARAM},"wrong risk readouts")
        require(bool(x["thorns"])==(x["without_thorns"] is not None),"missing thorns intervention")
        for s in list(x["scores"].values())+([x["without_thorns"]] if x["without_thorns"] else []):
            z=s["logits"]
            require(len(z)==len(obs["options"]) and all(map(math.isfinite,z))
                    and max(range(len(z)),key=z.__getitem__)==s["selected"],"risk logits invalid")
        for s in x["thorns"]:
            require(s["seed"]==r["seed"] and s["step"]==obs["step"] and s["selected"]==x["sampled"]
                    and s["unsafe"]==(s["selected"] in s["danger"]),"bad danger flag")
    return proof


def check_replays(main,out,dest):
    runs=read_cases(main,out)
    grouped={}
    for s in runs:
        k=(s["split"],s["game"]["seed"])
        grouped.setdefault(k,{})[s["model"]]=s
    points=[]
    for (split,seed),pair in grouped.items():
        old,new=pair["baseline"],pair[MAIN]
        action=lambda s:(s["seat"],s["options"][s["selected"]]["native"])
        first=next((i for i,(a,b) in enumerate(zip(old["steps"],new["steps"])) if action(a)!=action(b)),None)
        def detail(field):
            return (old["steps"][first][field] if first is not None else None)
        if first is not None:
            a,b=old["steps"][first],new["steps"][first]
            require(all(a[k]==b[k] for k in ("floor","hp","gold","kind","seat","energy","block","own_hand","enemies"))
                    and [q["native"] for q in a["options"]]==[q["native"] for q in b["options"]],
                    "different observations before divergence")
        else:
            require(old["game"]["trace"]==new["game"]["trace"],"unexplained divergence")
        def pick(case):
            if first is not None:
                s=case["steps"][first]
                return s["options"][s["selected"]]["label"]
            return ""
        points.append(dict(split=split,seed=seed,index=new["game"]["index"],criteria=new["tags"],first=first,
               kind=detail("kind"),floor=detail("floor"),seat=detail("seat"),old_move=pick(old),new_move=pick(new),
               old_steps=len(old["steps"]),new_steps=len(new["steps"]),old_depth=old["game"]["floor"],
               new_depth=new["game"]["floor"],old_wins=old["game"]["wins"],new_wins=new["game"]["wins"]))
    csv_file(dest/"replays.csv",points)
    return runs,points


def risk_export(dest,risk):
    rows=[]
    for x in risk["cases"]:
        z=x["observation"]
        pill=x["thorns"][0] if x["thorns"] else {}
        rows.append(dict(model=x["source"],version=x["version"],seed=x["seed"],index=x["index"],step=z["step"],
              seat=z["seat"],floor=z["floor"],hp=z["hp"],block=z["block"],actual=x["sampled"],
              move=z["options"][x["sampled"]]["label"],enemies=z["enemies"],choices=z["options"],
              thorns=pill.get("targets"),danger=pill.get("danger"),unsafe=pill.get("unsafe",False),
              after=pill.get("after"),greedy={n:s["selected"] for n,s in x["scores"].items()},
              logits={n:s["logits"] for n,s in x["scores"].items()},without_thorns=x["without_thorns"]))
    csv_file(dest/"terminal-plays.csv",rows)


def collect_proof(report,main,out,proof,dest):
    qa,rows=original_qa(out,proof)
    checks,attacks=fixed_proof(main,out,rows,report)
    risk=scope_risk(main,out,report)
    risk_export(dest,risk)
    runs,points=check_replays(main,out,dest)
    csv_file(dest/"fixed-choices.csv",(dict(model=n,**v) for n,seq in attacks.items() for v in seq))
    csv_file(dest/"fixed-states.csv",(dict(model=n,kind=k,**x) for n,d in checks["checks"].items()
                                     for k,x in d["fixed_states"].items()))
    csv_file(dest/"status.csv",(dict(model=n,**v) for n,v in checks["paired"].items()))
    dump(dest/"integrity.json",dict(proof=sha(proof/"summary.json"),validation=checks,
        terminal=sha(main/"risk/cases.json"),replay=sha(main/"replays/summary.json"),
        replayed=len(runs),decisions=sum(len(x["steps"]) for x in runs)))
    return qa,checks,risk,runs,points
