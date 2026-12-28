"""Validate a local A10 inspection run and render an offline, seat-local action timeline."""
from campaign import load, sha, BASE, MODES, require, Path, parse, label
from platform_duo import wire_id, read_rows
from analyze import check
from collections import Counter
import json, argparse, math, re, csv, io

SCHEMA="silent-a10-diagnostic/1"


def parameters(mode,keys,seeds,start):
    require(mode in MODES and 1<=len(keys)<=2 and len(set(keys))==len(keys),"choose one mode and one or two distinct models")
    require(seeds and len(seeds)==len(set(seeds)) and type(start) is int and start>=0,"unique seeds and a non-negative index required")
    for key in keys:
        parse(key)
    for seed in seeds:
        require(re.fullmatch("[0-9A-HJ-NP-Z]{12}",seed) and label(wire_id(seed))==seed,"12 uppercase base-34 symbols, no I or O")


def csv_bytes(rows):
    out=io.StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def summarize(row,mode,seed,index):
    check(row)
    require(row["mode"]==mode and row["ascension"]==10 and row["characters"]==["SILENT","SILENT"] and
            row["index"]==index and row["seed"]==seed and row["split"]=="diagnostic" and
            row["priority"]==index%2 and row["method"]=="greedy" and not row["retry"] and not row["prefix_actions"]
            and row["reason"] in ("DEATH","WIN"),"expected natural A10 diagnostic game")
    counts=Counter(m[1] for m in row["moves"])
    require(counts[0]+counts[1]==row["accepted"]==row["steps"] and counts[0] and counts[1],"seat coverage")
    return dict(index=index,seed=seed,priority=index%2,region=row["terminal"]["region"],act=row["highest_act"],
                floor=row["highest_floor"],wins=row["fights_won"],elite_wins=row["elites_won"],
                boss_wins=row["bosses_won"],clear=int(row["result"]=="win"),reason=row["reason"],steps=row["steps"],
                seat0=counts[0],seat1=counts[1],initial=row["initial"],trace=row["trace"])


def validate_steps(row,steps):
    require(len(steps)==row["steps"]==len(row["moves"]),"wrong replay length")
    menu={m["step"]:m for m in row["menu"]}
    for i,(s,m) in enumerate(zip(steps,row["moves"],strict=True)):
        native,seat,verb,_,count=m
        opts=s["options"]
        j=s["selected"]
        require(s["seat"]==seat and s["step"]==i and count==len(opts)==len({o["native"] for o in opts}) and
                all(math.isfinite(o["score"]) and math.isfinite(o.get("before_resources",0)) for o in opts) and
                j==max(range(count),key=lambda k:opts[k]["score"]) and (opts[j]["native"],opts[j]["verb_id"])==(native,verb)
                and s["combat"]==(i not in menu),"invalid action or local scores")
        if i in menu:
            require([o["label"] for o in opts]==menu[i]["options"] and menu[i]["move"]==opts[j]["label"] and
                    menu[i]["selected"]==j,"candidate mismatch")
        nxt=steps[i+1]["hp"] if i+1<len(steps) else row["hp"]
        require(s["hp_after"]==nxt,"unacknowledged HP transition")


def render(items,names,mode,twin):
    data=dict(runs=items,names=names,single=len({x["model"] for x in items})==1,
              splits={"diagnostic":"自选种子"})
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    payload=payload.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    template=(BASE.parent/"a0"/"timeline.html").read_text(encoding="utf-8")
    require(template.count("<!--DATA-->")==1 and "STANDARD A0" in template and
            "if(single){$('home').remove();" in template,"unknown replay template")
    note=("已独立重跑双进程并核对全部动作。分数来自单进程参考对局，两个子进程各自只返回所选下标。"
          if twin else "仅运行单进程参考策略。")
    head=("标准" if mode=="Standard" else "恐惧")+" A10"
    return (template.replace("STANDARD A0",head).replace("双静默猎手 · 逐步复盘","双静默猎手 · "+head+" · 逐步复盘")
        .replace("if(single){$('home').remove();","$('home').remove();if(single){")
        .replace("每步只展示",note+"自选种子不计入正式成绩。每步只展示")
        .replace("<!--DATA-->",payload))


def verify(folder):
    folder=Path(folder)
    d=load(folder/"review.json")
    keys,seeds,start,mode=d["models"],d["seeds"],d["start"],d["mode"]
    parameters(mode,keys,seeds,start)
    require(d["schema"]==SCHEMA and d["diagnostic"] is True and d["live"] is False and
            type(d["twin"]) is bool and set(d["runs"])==set(keys),"wrong file or scope")
    files=d["files"]
    required={"replay.html","games.csv","names.json"}|{key+"/"+file for key in keys for file in
            (["reference.jsonl.gz","choices.jsonl.gz","two_process.jsonl.gz"] if d["twin"] else
             ["reference.jsonl.gz","choices.jsonl.gz"])}
    stages=["reference","two_process"] if d["twin"] else ["reference"]
    required.update(key+"/"+stage+"/host-0.log" for key in keys for stage in stages)
    require(required<=set(files) and all((folder/k).resolve().is_relative_to(folder.resolve()) and
            sha(folder/k)==v for k,v in files.items()),"missing or modified replay")
    items=[]
    starts=None
    for key in keys:
        info=d["runs"][key]
        cases=read_rows(folder/key/"choices.jsonl.gz")
        rows=read_rows(folder/key/"reference.jsonl.gz")
        games=[summarize(r,mode,seed,start+i) for i,(r,seed) in enumerate(zip(rows,seeds,strict=True))]
        require(games==info["games"] and info["reference"]["decisions"]==sum(g["steps"] for g in games)
                and info["reference"]["teams"]==len(seeds) and
                info["reference"]["mode"]==mode and
                info["reference"]["wins"]==sum(g["clear"] for g in games) and
                info["reference"]["deaths"]+info["reference"]["wins"]==len(seeds) and
                all(info["reference"][k]==0 for k in ("caps","aborts","abandoned","errors","debug","refused",
                        "order","choice_order","unmapped","overflows","unknown")) and
                re.fullmatch("[0-9a-f]{64}",info["policy"]),"reference totals")
        initial=[x["initial"] for x in games]
        if starts is None:
            starts=initial
        require(initial==starts,"different RESET frames for models")
        for case,r,g in zip(cases,rows,games,strict=True):
            require(case["game"]==g and case["model"]==key==case["title"] and case["split"]=="diagnostic"
                    and case["tags"]==["双进程对照一致" if d["twin"] else "单进程"],"unexpected case")
            validate_steps(r,case["steps"])
            items.append(case)
        if d["twin"]:
            two=read_rows(folder/key/"two_process.jsonl.gz")
            require(info["two_process"]==info["reference"] and len(info["clients"])==2,"native totals differ")
            for i,(a,b) in enumerate(zip(rows,two,strict=True)):
                require(a["moves"]==b["moves"] and summarize(b,mode,seeds[i],start+i)==games[i],
                        "isolated workers diverged")
            for i,client in enumerate(info["clients"]):
                require(client["seat"]==i and client["calls"]==sum(g["seat"+str(i)] for g in games),
                        "wrong call count")
        else:
            require("two_process" not in info and "clients" not in info,"unexpected dual-process claim")
    expected=[dict(model=k,mode=mode,**g) for k in keys for g in d["runs"][k]["games"]]
    require((folder/"games.csv").read_bytes()==csv_bytes(expected),"table differs from trace")
    doc=render(items,load(folder/"names.json"),mode,d["twin"])
    require(doc.encode()==(folder/"replay.html").read_bytes(),"timeline differs from local choices")
    print("PASS diagnostic only",mode,"A10",len(items),"traces",sum(len(x["steps"]) for x in items),
          "decisions","with independent two-process comparison" if d["twin"] else "single process")
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",required=True,type=Path)
    verify(p.parse_args().verify)
