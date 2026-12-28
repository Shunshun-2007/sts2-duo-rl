"""Make a portable, offline A10 report. The input is a complete local, unsharded run tree."""
from campaign import (PLAN,BASE,Path,HOLDOUT,panel,digest,require,load,normalized,parse,config,sha)
from audit_training import verify_plan,inspect
from audit_play import read_games,diagnostic,battle_rate
from compare_scores import confirmed,compare
import argparse,csv,json,io,math

CORE=("act1-9101","full-9101","act1-9102","full-9102","act1-9103","full-9103")
EXP=tuple(k+"-9101" for k in ("plain","gate","gauss","decouple","higher","crn0","rloo","retry0","sil"))
TRANSFER=("dread-9101","mixed-9101")
TRAIN=(*CORE,"pure-9101",*EXP,*TRANSFER)
DREAD=("prior","full-9101",*TRANSFER)
SETS={"dev-Standard":("prior",*TRAIN),"dev-Dread":DREAD,"test-Standard":HOLDOUT,"test-Dread":DREAD}
PAIRS=(("prior","act1"),("prior","full"),("act1","full"),("prior","pure"),("pure","act1"),
       ("plain","gate"),("plain","gauss"),("plain","decouple"),("decouple","higher"),
       ("crn0","rloo"),("retry0","sil"),("full","dread"),("full","mixed"),("dread","mixed"))
LABELS={"dev-Standard":"标准 A10 开发集","dev-Dread":"恐惧 A10 开发集",
        "test-Standard":"标准 A10 留出集","test-Dread":"恐惧 A10 留出集"}


def write(f,s):
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_bytes(s.encode("utf-8"))


def encode(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def tabular(f,rows):
    if not rows:
        return
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(f,"\ufeff"+s.getvalue())


def reported(obj):
    s=obj["report"]
    g=s["progress"]
    names=("two","four","elite","boss","act2","act3")
    rows=obj["rows"]
    deaths=[r for r in rows if r["result"]=="loss"]
    require(sum(s["failures"].values())==len(deaths),"unaccounted deaths")
    return dict(n=len(rows),clear=s["successful_seeds"],lower=s["wilson95"][0],upper=s["wilson95"][1],
        floor=s["mean_floor"],best=s["best_floor"],battles=s["mean_wins"],steps=s["events"],free=s["eligible"],
        **{key:g[key]["n"] for key in names},first=sum(r["fights_won"]>=1 for r in rows),
        three=sum(r["fights_won"]>=3 for r in rows),died_four=sum(
        r["final_fight"]==4 and r["end_in_battle"] for r in deaths),dom_frames=sum(r["domains_seen"] for r in rows),
        failures=s["failures"],best_seeds=[r["seed"] for r in rows if r["highest_floor"]==s["best_floor"]],
        trace_set=obj["trace_set"],policy=obj["identity"]["policy_sha256"])


def battle_path(rows):
    """Counts by team battle number, computed entirely from the published score rows."""
    stages=[]
    outside=0
    for r in rows:
        wins=r["fights_won"]
        require(type(wins) is int and 0<=wins<=r["steps"],"invalid battles won")
        lost=r["result"]=="loss" and r["end_in_battle"]
        if lost:
            require(r["final_fight"]==wins+1 and r["reason"]=="DEATH","out-of-order battle")
        elif r["result"]=="loss":
            outside+=1
        while len(stages)<wins+int(lost):
            stages.append(dict(won=0,lost=0,Monster=0,Elite=0,Boss=0,Other=0))
        for i in range(wins):
            stages[i]["won"]+=1
        if lost:
            s=stages[wins]
            s["lost"]+=1
            room=r["final_room"]
            s[room if room in ("Monster","Elite","Boss") else "Other"]+=1
    require(outside+sum(s["lost"] for s in stages)==sum(r["result"]=="loss" for r in rows),
            "missing deaths")
    return dict(stages=stages,outside=outside)


ROOMS=("Monster","Elite","Boss")
HP_BINS=((0,.30),(.30,.50),(.50,.70),(.70,2))


def by_health(fights):
    def group(g):
        cells={"all":battle_rate(g)}
        for kind in ROOMS:
            cells[kind]=battle_rate([b for b in g if b["room"]==kind])
        cells["Other"]=battle_rate([b for b in g if b["room"] not in ROOMS])
        for lo,hi in HP_BINS:
            cells[f"hp{round(100*lo)}"]=battle_rate([b for b in g if lo<=b["health"]<hi])
        return cells
    summary={str(i):group([b for b in fights if b["number"]==i]) for i in sorted({b["number"] for b in fights})}
    summary.update({k:group([b for b in fights if b["room"]==k]) for k in ("Elite","Boss")})
    return summary


def verify_health(play,path):
    breakdown=play["by_health"]
    ids=[str(i+1) for i in range(len(path["stages"]))]
    require(set(breakdown)==set(ids)|{"Elite","Boss"},"missing battles")
    for i,key in enumerate(ids):
        row=path["stages"][i]
        group=breakdown[key]
        require(group["all"]["wins"]==row["won"] and group["all"]["losses"]==row["lost"] and
                all(group[k]["losses"]==row[k] for k in (*ROOMS,"Other")),"battle counts")
        if "battle"+key in play["rates"]:
            require(group["all"]==play["rates"]["battle"+key],"independent fight summary")
    for key in ("Elite","Boss"):
        require(breakdown[key]["all"]==play["rates"][key],"room summary")
    for group in breakdown.values():
        all_games=group["all"]
        bins=["hp"+str(round(lo*100)) for lo,hi in HP_BINS]
        require(set(group)=={"all",*ROOMS,"Other",*bins},"unknown band")
        for cell in group.values():
            require(cell["n"]==cell["wins"]+cell["losses"] and
                    all(type(cell[k]) is int and cell[k]>=0 for k in ("wins","losses","potions")) and
                    (0<=cell["mean_hp"]<=1 and math.isfinite(cell["mean_net_loss"]) if cell["n"] else
                     cell["mean_hp"] is None and cell["mean_net_loss"] is None),"health counts")
        for parts in ((*ROOMS,"Other"),bins):
            for name in ("n","wins","losses","potions"):
                require(sum(group[k][name] for k in parts)==all_games[name],"health totals")
            for name in ("mean_hp","mean_net_loss"):
                total=sum((group[k][name] or 0)*group[k]["n"] for k in parts)
                require(math.isclose(total,(all_games[name] or 0)*all_games["n"],abs_tol=1.e-7),
                        "health averages")
        for k,(lo,hi) in zip(bins,HP_BINS,strict=True):
            cell=group[k]
            require(not cell["n"] or lo-1.e-9<=cell["mean_hp"]<hi+1.e-9,"health outside band")


def supplement(d):
    q=d["summary"]
    def v(k):
        return q.get(k,0)
    names=("take_gold","left_gold","take_relic","left_relic","pick","shop","shop_gold","rest","heal","mend",
           "smith","menu_use","menu_discard","bottle_battle","elite_reached","boss_reached","f4_reached",
           "early_loss","early_n","travel","take_potion","left_potion","buy_potion","treasure",
           "battle_discard","total_discard","boss_use","elite_use")
    return dict(**{k:v(k) for k in names},**dict(zip(("p50_us","p95_us","p99_us"),d["latency_us_p50_p95_p99"],strict=True)))


def compare_groups(items,group):
    def key(k,i):
        return f"{k}-{i}" if k!="prior" else k
    out={}
    for a,b in PAIRS:
        x,y=key(a,9101),key(b,9101)
        if x not in items or y not in items:
            continue
        out[x+"~"+y]=compare([items[x]],[items[y]])
        if group=="dev-Standard" and a in ("prior","act1") and b in ("act1","full"):
            one=[key(a,i) for i in (9101,9102,9103)]
            two=[key(b,i) for i in (9101,9102,9103)]
            if all(k in items for k in one+two):
                out[a+"~"+b+"-3rep"]=compare([items[k] for k in one],[items[k] for k in two])
    return out


def input_data(root,folder,partial):
    campaign=verify_plan(root)
    plan=load(root/"schedule.json")
    meta=dict(schema="duo-results/1",complete=not partial,campaign=campaign,plan=plan,panel=panel()["sha256"],
              labels=LABELS,training={},sets={},holdout=None)
    stable=None
    policies={}
    for key in TRAIN:
        home=root/"train"/key
        if not (home/"final.json").exists() and partial:
            continue
        t=inspect(root,key,campaign,True)
        em=load(home/"final.json")["ema"]
        basis=dict(menu=em["prior"],head=em["head"],prior=campaign)
        if stable is None:
            stable=basis
            policies["prior"]=digest(basis)
        require(stable==basis,"different historical checkpoint")
        policies[key]=digest(dict(**basis,model=em["model"],gate=em["cfg"]["gate"]))
        meta["training"][key]=t
        print("verified training",key,t["teams"],flush=True)
    require(stable,"need at least one complete registered training run")
    if (root/"holdout.json").is_file():
        h=load(root/"holdout.json")
        require(h==dict(policies={k:policies[k] for k in HOLDOUT},panel=panel()["sha256"],identity=campaign,
               scoring=[normalized(BASE/k) for k in ("merge_duo.py","evaluate_duo.py")]),"holdout drift")
        meta["holdout"]=h
    for section,models in SETS.items():
        split,mode=section.split("-")
        docs={}
        stats={}
        for key in models:
            path=root/"eval"/split/mode/key/"scores.json"
            if not path.exists() and partial:
                continue
            obj=confirmed(load(path))
            sig=obj["identity"]
            require(sig["policy_sha256"]==policies[key] and sig["campaign"]==campaign and
                sig["host_sha256"]==digest(plan["host"]) and (split=="dev" or
                (meta["holdout"] and sig["lock"]==digest(meta["holdout"]))),"wrong environment, policy or lock")
            info,teams,fights=diagnostic(read_games(root,key,mode,split))
            info["by_health"]=by_health(fights)
            verify_health(info,battle_path(obj["rows"]))
            result=reported(obj)
            q=info["summary"]
            require(info["n"]==result["n"] and q["win"]==result["clear"] and
                    q["f4_death"]==result["died_four"] and q["first_three"]==result["three"] and
                    q["steps"]==result["steps"] and q["four"]==result["four"] and
                    sum(info["last_encounter"].values())==result["n"]-result["clear"],"receipt metrics")
            docs[key]=obj
            stats[key]=dict(**result,**supplement(info),play=info)
            write(folder/"scores"/section/(key+".json"),encode(obj)+"\n")
            print("verified score",section,key,result["n"],flush=True)
        if docs:
            meta["sets"][section]=dict(models=stats,pairs=compare_groups(docs,section),
                                       battles={k:battle_path(o["rows"]) for k,o in docs.items()})
    require(meta["sets"],"no complete scores")
    return meta


def tables(folder,data):
    scores=[]
    pairs=[]
    training=[]
    for key,t in data["training"].items():
        for m,g in t["modes"].items():
            training.append(dict(model=key,mode=m,main_in_mode=g["n"],distinct_in_mode=g["unique_seeds"],
                floor=g["mean_floor"],best=g["best"],four=g["four"],elite=g["elite"],a2=g["act2"],a3=g["act3"],
                clear=g["clears"],**{k:t[k] for k in ("epochs","params","team_value","teams","attempts","events",
                 "environment_steps","retry_steps","eligible","updates","seconds","sample_s","update_s",
                 "sampling_rate","events_s","eligible_s","peak_rss_bound_mib","torch_cuda")},
                 **{k:t["statistics"].get(k,0) for k in ("all_win","all_loss","mixed","retry_wins",
                 "winning_sources","imitation_updates")}))
    for section,content in data["sets"].items():
        for k,d in content["models"].items():
            scores.append(dict(panel=section,model=k,**{name:value for name,value in d.items()
                         if name not in ("play","best_seeds","failures")},best_seeds=" ".join(d["best_seeds"]),
                         failure_count=encode(d["failures"])))
        for label,p in content["pairs"].items():
            for k,m in p["metrics"].items():
                pairs.append(dict(panel=section,pair=label,metric=k,base=" ".join(p["base"]),
                     treatment=" ".join(p["treated"]),seeds=p["seeds"],replicas=p["replicas"],
                     before=m["base"],after=m["treatment"],delta=m["change"],low=m["ci95"][0],high=m["ci95"][1],
                     improved=m["improved"],regressed=m["regressed"],changed_traces=encode(p["changed_traces"]),
                     per_replica=encode(m["per_replica"])))
    tabular(folder/"training.csv",training)
    tabular(folder/"greedy.csv",scores)
    tabular(folder/"paired.csv",pairs)


def interval(p,ratio=False):
    m=100 if ratio else 1
    unit=" pp" if ratio else ""
    d=p["change"]*m
    a,b=[v*m for v in p["ci95"]]
    return f"{d:+.2f} [{a:+.2f}, {b:+.2f}]{unit}"


def markdown(data):
    t=list(data["training"].values())
    tot=lambda k:sum(d[k] for d in t)
    q="已完成" if data["complete"] else "阶段快照"
    out=[f"# 双静默猎手 · A10 {q}","",
         "两席共享一份策略。每个原生决定只使用当前席的可见输入，按分数最高的合法动作出牌或选择菜单。一次队局为一个样本。标准与恐惧分开统计，均从第一步走到自然终点。主指标为整局通关。","",
         "[离线看板](index.html) · [训练](training.csv) · [贪心评测](greedy.csv) · [配对差](paired.csv) · [逐种子结果](scores/)","",
         "看板需下载后在浏览器打开。全部数据内嵌。","","## 结果口径","",
         "两战和四战列为战斗胜数达到 2 或 4 的队局数。精英列为至少赢过一场精英战的队局数。二幕和三幕按实际进入统计。最高层和均层取每局到达的最高层。所有比例分母均为相应行的队局数，进入战斗后的条件胜率在看板另列。","",
         "开发集在多个模型间复用，增强实验只有一次训练重复。留出集只比较预先指定的五份策略，恐惧模式省略第一幕模型。两种模式可用同一批种子，不叠加计算样本量。评测策略每种子只打一局，训练回放不会进入评测。",
         ""]
    for panel in ("test-Standard","test-Dread","dev-Standard","dev-Dread"):
        if panel not in data["sets"]:
            continue
        k=data["sets"][panel]
        out.extend(["## "+LABELS[panel],"",
           "| 模型 | 局 | 通关 | 二幕 | 三幕 | 均层 | 最高层 | 两战 | 四战 | 精英 | 死于第四战 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for key,d in k["models"].items():
            out.append(f'| [{key}](scores/{panel}/{key}.json) | {d["n"]} | {d["clear"]} | {d["act2"]} | {d["act3"]} | {d["floor"]:.2f} | {d["best"]} | {d["two"]} | {d["four"]} | {d["elite"]} | {d["died_four"]} |')
        if p:=k["pairs"]:
            out.extend(["","表内计算右侧减左侧。方括号为 95% 配对区间，pp 为百分点。","",
                "| 对照 → 处理 | 重复 | 均层差 | 四战率差 | 精英胜局率差 |",
                "|---|---:|---:|---:|---:|"])
            for label,r in p.items():
                m=r["metrics"]
                out.append(f'| {label.replace("~"," → ").replace("-3rep","")} | {r["replicas"]} | {interval(m["floor"])} | {interval(m["four"],True)} | {interval(m["elite"],True)} |')
        hit=next(iter(k["models"].values()))
        if all(not d["clear"] for d in k["models"].values()):
            out.extend(["",f'本组每个模型均为 0/{hit["n"]}。各自通关率的 Wilson 95% 上界为 {hit["upper"]*100:.2f}%。没有观察到通关，不能据此判定两份策略等效。'])
        out.append("")
    out.extend(["## 训练成本","",
        f'共 {len(t)} 个训练分支、{tot("teams"):,} 局主采样、{tot("attempts"):,} 局额外重试。环境决策 {tot("events"):,} 次，其中重试 {tot("retry_steps"):,} 次。主采样可更新决定 {tot("eligible"):,} 次。训练过程中未初始化 CUDA。',"",
        "| 训练 | 主局 | 重试 | 环境步 | 采样步/秒 | 总步/秒 | 可更新步/秒 | RSS 估计 MiB | 参数更新 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for a in t:
        out.append(f'| {a["key"]} | {a["teams"]} | {a["attempts"]} | {a["events"]:,} | {a["sampling_rate"]:.1f} | {a["events_s"]:.1f} | {a["eligible_s"]:.1f} | {a["peak_rss_bound_mib"]:.0f} | {a["updates"]} |')
    out.extend(["","采样步速只计采样阶段，总步速和可更新步速包括模型更新及批次开销。RSS 将采样所得的进程峰值相加，峰值未必同时发生。不同实验存在并发，硬件时间不宜直接相加。混训的训练 CSV 按模式各列一行，共用的分支成本只能计一次。","",
      "按种子进行 5,000 次配对 bootstrap，同一种子的所有训练重复一起重采样。区间未校正多重比较，也未涵盖另选训练随机种子的波动。三个重复使用相同评测种子，独立评测样本仍为 128。单项提升需结合区间、重复和后续独立验证判断。","",
      "四战与精英的难度会随路径改变。死亡遭遇、入战血量与道具使用量是描述统计，不能单独据此认定死因或训练机制。A10 恐惧模式中额外统计的状态帧只覆盖策略编码的三种可见 Dominion，不代表完整模式状态。","",
      f'实验指纹 `{data["campaign"]}`。种子表指纹 `{data["panel"]}`。'])
    return "\n".join(out)+"\n"


def render(folder,data):
    tables(folder,data)
    write(folder/"README.md",markdown(data))
    payload=encode(data).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    template=(BASE/"duo.html").read_text(encoding="utf-8")
    require(template.count("%%DUO_DATA%%")==1,"report template")
    write(folder/"index.html",template.replace("%%DUO_DATA%%",payload))
    files={f.relative_to(folder).as_posix():sha(f) for f in sorted(folder.rglob("*")) if f.is_file()}
    write(folder/"files.json",encode(files)+"\n")


def verify(folder):
    files=load(folder/"files.json")
    require(all((folder/k).resolve().is_relative_to(folder.resolve()) and sha(folder/k)==v
                for k,v in files.items()),"report file digest")
    html=(folder/"index.html").read_text(encoding="utf-8")
    result=json.loads(html.split('<script id="payload" type="application/json">',1)[1].split("</script>",1)[0])
    require(result["panel"]==result["plan"]["panel"]==panel()["sha256"] and
            result["campaign"]==digest(result["plan"]),"contract")
    if result["complete"]:
        require(set(result["training"])==set(TRAIN) and set(result["sets"])==set(SETS),"missing run")
    for label,cell in result["sets"].items():
        require(label in SETS and set(cell["models"])<=set(SETS[label]) and
                (not result["complete"] or set(cell["models"])==set(SETS[label])),"missing model")
        docs={}
        for key,d in cell["models"].items():
            obj=confirmed(load(folder/"scores"/label/(key+".json")))
            sig=obj["identity"]
            require(sig["campaign"]==result["campaign"] and sig["key"]==key and
                    label==sig["split"]+"-"+sig["mode"] and
                    (sig["split"]=="dev" or (sig["lock"]==digest(result["holdout"]) and
                     result["holdout"]["policies"][key]==sig["policy_sha256"])),"score binding")
            require(d==dict(**reported(obj),**supplement(d["play"]),play=d["play"]),"summary changed")
            if "by_health" in d["play"]:
                verify_health(d["play"],battle_path(obj["rows"]))
            docs[key]=obj
        if "battles" in cell:
            require(cell["battles"]=={k:battle_path(o["rows"]) for k,o in docs.items()},"battle tables")
        require(cell["pairs"]==compare_groups(docs,label),"paired statistics")
    print("PASS portable scores and pairings",sum(len(d["models"]) for d in result["sets"].values()),
          "evaluations. Local native traces are required to regenerate behavior diagnostics.")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--verify",action="store_true")
    a=parser.parse_args()
    if a.verify:
        return verify(a.folder)
    require(a.out and not a.folder.exists(),"provide --out with the experiment root and a new --folder")
    a.folder.mkdir(parents=True)
    data=input_data(a.out,a.folder,a.partial)
    render(a.folder,data)
    verify(a.folder)


if __name__=="__main__":
    main()
