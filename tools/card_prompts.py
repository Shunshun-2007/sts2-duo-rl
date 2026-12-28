"""Supplemental audit of repeated visible card offers, using completed games only."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training/sts2-duo/route"))
from pick_plan import STUDY, STREAMS, load, digest, sha, require, read_rows, paired, keys, atomic
from pick_report import verified_rows, score_row

OUTPUT=ROOT/"docs/evidence/card-prompts.json"
SKIP="CHOOSE_OPTION/CARD_REWARD_ALT/SKIP"


def classify(r):
    screens=defaultdict(list)
    for t in r["menu"]:
        if t["kind"]!="CARD_REWARD":
            continue
        require(t["move"]==t["options"][t["selected"]] and (t["move"]==SKIP or
                t["move"].startswith("PICK_OFFER_CARD/")), "unexpected card action")
        signature=(t["act"],t["floor"],t["seat"],tuple(sorted(t["options"])))
        screens[signature].append(t["move"]!=SKIP)
    # Equal visible menus are not proof of identity. Never merge across floors or seats.
    return [len(screens),sum(not any(v) for v in screens.values()),
            sum(len(v)>1 for v in screens.values()),
            sum(any(v[i+1:]) for v in screens.values() for i,x in enumerate(v) if not x),
            sum(max(sum(v)-1,0) for v in screens.values())]


def source(split):
    path=ROOT/"docs"/("results-pick-"+split)
    require(load(path/"files.json")["evidence.json"]==sha(path/"evidence.json"),"source checksum")
    return load(path/"evidence.json")


def collect(out,split):
    original=source(split)
    results={}
    for key in keys(split):
        ref=original["scores"][key]
        require(verified_rows(out,key,split,original["identity"])==ref,"wrong reference game")
        folder=out/"eval"/split/key
        summary=[]
        for i in range(0,STUDY[split],32):
            d=load(folder/f"done-{i:03}.json")
            batch=read_rows(folder/d["dir"]/"traces.jsonl.gz")
            require([score_row(r) for r in batch]==ref[i:i+32],"incorrect order or records")
            summary.extend(classify(r) for r in batch)
        results[key]=summary
    return dict(scores=digest(original),counts=results)


def verify(report):
    require(set(report)=={"dev","test"},"both panels required")
    for split,data in report.items():
        original=source(split)
        require(digest(original)==data["scores"] and set(data["counts"])==set(keys(split)),"wrong score panel")
        records={}
        for key in keys(split):
            rows=original["scores"][key]
            stats=[]
            for r,v in zip(rows,data["counts"][key],strict=True):
                n,empty,repeated,later,extra=v
                visits,taken,skipped=r["offers"],r["taken"],r["skips"]
                require(all(type(z) is int and z>=0 for z in v) and visits==taken+skipped
                        and taken==n-empty+extra and empty<=min(n,skipped) and repeated<=min(n,visits-n)
                        and later<=skipped-empty and (repeated>0)==(visits>n), "impossible grouped counts")
                stats.append(dict(index=r["index"],seed=r["seed"],priority=r["priority"],visits=visits,taken=taken,
                                  skip=skipped,sets=n,revisits=visits-n,empty=empty,repeated=repeated,later=later,
                                  extra=extra))
            records[key]=stats
            print(split,key,"offers taken skip sets revisits empty repeated later extra",
                  *(sum(x[k] for x in stats) for k in ("visits","taken","skip","sets","revisits","empty",
                                                       "repeated","later","extra")))
        reps=STREAMS if split=="test" else STREAMS[:1]
        left,right=([records[f"{side}-{r}"] for r in reps] for side in ("across","within"))
        for k,q in paired(left,right,("taken","skip","empty","revisits")).items():
            print(split,k,*(round(t,5) for t in (q["base"],q["treatment"],q["change"],*q["ci95"])))
    print("PASS prompt summary consistency. Raw menu grouping needs the original local records.")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--from-local",type=Path)
    cli.add_argument("--result",type=Path,default=OUTPUT)
    args=cli.parse_args()
    if args.from_local:
        data={s:collect(args.from_local,s) for s in ("dev","test")}
        verify(data)
        doc=dict(schema="visible-menu-review/1",fields=["unique","empty","repeated","skip_then_take","extra_pick"],
                 data=data,sha256=digest(data))
        if not args.result.exists():
            atomic(args.result,doc)
        require(load(args.result)==doc,"differs from published evidence")
    else:
        doc=load(args.result)
        require(doc["schema"]=="visible-menu-review/1" and doc["sha256"]==digest(doc["data"]) and
                doc["fields"]==["unique","empty","repeated","skip_then_take","extra_pick"], "wrong file")
        verify(doc["data"])
