"""Rebuild all card study estimates by paired seed, with a small portable copy of the fitted deltas."""
from pick_plan import *
import csv
from io import StringIO


def verify_train(out, key, identity):
    folder = out/"train"/key
    method, rep = key.split("-")
    rep = int(rep)
    require(key in NAMES and method in METHODS, "model key")
    last = None
    steps = []
    marks = []
    for start in range(0,STUDY["epochs"],STUDY["block"]):
        m = load(folder/f"done-{start:03}.json")
        require(m["identity"]==identity and m["key"]==key and (not last or m["initial"]==last), "model chain")
        d = agreement(folder,m)
        last = m["current"]
        marks.append(m)
        all_rows = []
        for epoch in range(start,start+STUDY["block"]):
            rows = read_rows(d/f"{epoch:03}.jsonl.gz")
            validate(rows,"train",rep,epoch,ids(rep,epoch))
            info = load(d/f"{epoch:03}.json")
            _, c = credit(rows,method)
            require(c=={k:info[k] for k in c} and info["epoch"]==epoch+1 and
                    info["batch"]==brief(rows) and sum(r["choice_count"] for r in rows)==info["eligible"] and
                    info["active"]==sum(r["choice_count"]>0 for r in rows) and
                    info["calls"]==sum(r["steps"] for r in rows) and math.isfinite(info["kl"]) and
                    0<=info["updates"]<=STUDY["passes"], "training accounting")
            all_rows.extend(rows)
            steps.append(dict(name=key,epoch=epoch+1,teams=len(rows),steps=info["calls"],
                 eligible=info["eligible"],updates=info["updates"],kl=info["kl"],groups=c["groups"],
                 varying=c["varying"],signal=mean(abs(x) for x in c["credit"]),
                 returns=mean(c["returns"]),first_trace=digest([r["trace"] for r in rows]),
                 wins=info["batch"]["clears"],a2=info["batch"]["act2"]))
        verify_native(d,all_rows,m["native"])
    doc = load(folder/"final.json")
    require(doc["identity"]==identity and doc["key"]==key and doc["evidence"]==digest(marks)
            and doc["actor"]["model"]==marks[-1]["ema"], "incomplete training")
    return doc, steps


def weights(out, key, identity):
    if key == BASELINE:
        return None
    d = load(out/"train"/key/"final.json")
    require(key in NAMES and d["key"]==key and d["identity"]==identity, "stale delta")
    return d["actor"]


def model_id(out,key,identity):
    return digest([identity,key,weights(out,key,identity)])


def locked(out,identity,write=False):
    d = dict(identity=identity, panel=partition()["sha256"],
             models={k:model_id(out,k,identity) for k in NAMES})
    path = out/"lock.json"
    if write and not path.exists():
        atomic(path,d)
    require(load(path)==d,"lock missing or changed")
    return digest(d)


def score_row(r):
    offers = [m for m in r["menu"] if m["kind"]=="CARD_REWARD"]
    skips = sum(m["move"]=="CHOOSE_OPTION/CARD_REWARD_ALT/SKIP" for m in offers)
    return dict(index=r["index"],seed=r["seed"],priority=r["priority"],trace=r["trace"],steps=r["steps"],
                win=int(r["result"]=="win"),floor=r["highest_floor"],a2=int(r["highest_act"]>1),
                a3=int(r["highest_act"]>2),four=int(r["fights_won"]>=4),elite=int(r["elites_won"]>0),
                boss=int(any(b["room"]=="Boss" and b["act"]==1 for b in r["fights"])),
                offers=len(offers),taken=sum(m["move"].startswith("PICK_OFFER_CARD/") for m in offers),
                skips=skips,eligible=r["choice_count"])


def verified_rows(out,key,split,identity):
    lock = locked(out,identity) if split=="test" else None
    model = model_id(out,key,identity)
    folder = out/"eval"/split/key
    total = []
    for start in range(0,STUDY[split],32):
        doc = load(folder/f"done-{start:03}.json")
        require(doc["identity"]==identity and doc["key"]==key and doc["model"]==model and
                doc["lock"]==lock and doc["split"]==split, "stale score")
        block = agreement(folder,doc)
        rows = read_rows(block/"traces.jsonl.gz")
        validate(rows,split,0,0,range(start,start+32))
        verify_native(block,rows,doc["native"])
        require(doc["calls"]==sum(r["steps"] for r in rows)==doc["speed"]["events"],"decisions")
        total.extend(map(score_row,rows))
    return total


def contrasts(scores,split):
    out = []
    n = 3 if split=="test" else 1
    arms = {k:[scores[f"{k}-{r}"] for r in STREAMS[:n]] for k in METHODS}
    arms[BASELINE] = [scores[BASELINE]]*n
    for a,b in (METHODS, (BASELINE,"across"), (BASELINE,"within")):
        m = paired(arms[a],arms[b],("win","a2","a3","floor","four","elite","boss","taken","skips"))
        for metric,d in m.items():
            out.append(dict(base=a,model=b,metric=metric,n=d["n_seeds"],streams=n,
                            before=d["base"],after=d["treatment"],change=d["change"],
                            low=d["ci95"][0],high=d["ci95"][1],
                            per_stream=" ".join(map(str,d["per_replica"]))))
    return out


def table(items):
    f = StringIO(newline="")
    writer = csv.DictWriter(f,fieldnames=tuple(items[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return f.getvalue()


def statistics(data):
    split = data["split"]
    scores = data["scores"]
    panel = partition()["partitions"][split]
    require(tuple(scores)==keys(split) and data["panel"]==partition()["sha256"] and
            set(data["deltas"])==set(keys(split)[1:]), "panel")
    for key in keys(split)[1:]:
        d = data["deltas"][key]
        require(d["key"]==key and d["identity"]==data["identity"],"model binding")
    require(data["models"]=={k:digest([data["identity"],k,None if k==BASELINE else
        data["deltas"][k]["actor"]]) for k in keys(split)},"policy hashes")
    if split=="test":
        require(data["lock"]==digest(dict(identity=data["identity"],panel=data["panel"],
                                         models=data["models"])), "test weights")
    sums = []
    for key, rows in scores.items():
        require([r["seed"] for r in rows]==panel and all(r["index"]==j and r["priority"]==j%2 and
                r["a3"]<=r["a2"] and r["offers"]>=r["taken"]+r["skips"] and r["steps"]>0 and
                r["floor"]>0 and len(r["trace"])==64 for j,r in enumerate(rows)), "invalid greedy series")
        sums.append(dict(key=key,n=len(rows),steps=sum(r["steps"] for r in rows),floor=mean(r["floor"] for r in rows),
                         best=max(r["floor"] for r in rows),**{k:sum(r[k] for r in rows)
                          for k in ("win","a2","a3","four","elite","boss","offers","taken","skips","eligible")}))
    history = data["history"]
    require(len(history)==STUDY["epochs"]*(len(scores)-1), "missing epochs")
    for rep in STREAMS[:(1 if split=="dev" else 3)]:
        runs = [[d for d in history if d["name"]==f"{arm}-{rep}"] for arm in METHODS]
        for arm in runs:
            require([d["epoch"] for d in arm]==list(range(1,STUDY["epochs"]+1)) and all(
                d["teams"]==STUDY["seeds"]*STUDY["lanes"] and
                d["groups"]==STUDY["seeds"] and 0<=d["varying"]<=d["groups"] for d in arm), "training series")
        require(runs[0][0]["first_trace"]==runs[1][0]["first_trace"], "initial paired trajectories differ")
    results = contrasts(scores,split)
    return sums,results


def saved(data):
    scores,contrasts = statistics(data)
    history = data["history"]
    section = "独立留出" if data["split"]=="test" else "开发"
    x = [f"# 双静默猎手 · 标准 A10 选牌信用分配 · {section}集","",
         "冻结 `full-9101`，只调整战后选牌。两席共享同一组参数。训练时每个种子独立采样四局，只有符合条件的战后选牌有随机性。其他动作沿用父模型的贪心决策。评测从头到尾单次贪心，不重试。","",
         "`across` 用同批其他七个种子的平均回报作基线，`within` 用本种子另外三次采样的平均回报作基线。两组共用采样计划、模型、目标、优化器与训练预算。两组在每次训练重复的首批轨迹完全一致。","",
         f"共 {sum(r['teams'] for r in history):,} 局训练，{sum(r['steps'] for r in history):,} 次环境决策，"
         f"{sum(r['eligible'] for r in history):,} 次选牌更新候选。"
         f"同种子四次采样中有 {sum(r['varying'] for r in history)}/{sum(r['groups'] for r in history)} 组的进度回报有差异。","",
         "[汇总](models.csv) · [配对结果](paired.csv) · [训练](training.csv) · [逐种子与权重](evidence.json)","",
         "| 模型 | 局 | 通关 | 进二幕 | 进三幕 | 均层 | 最远 | 四胜 | 精英胜局 | 遇首领 | 跳过 / 选牌提示 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in scores:
        x.append("| {key} | {n} | {win} | {a2} | {a3} | {floor:.2f} | {best} | {four} | {elite} | {boss} | {skips}/{offers} |".format(**r))
    x.extend(["","四胜和精英胜局按整局计数，分别表示至少赢四场战斗和至少赢一次精英战。首领列按进入第一幕首领战计。","",
              "## 配对比较","","每行给出后者减前者及 95% 配对区间。先在同一个游戏种子上平均训练重复的差值，再对种子做 5,000 次重采样。率差用百分点，跳过次数取每局均值。","",
              "| 比较 | 通关率 | 平均楼层 | 四胜率 | 精英胜局率 | 进二幕率 | 跳过次数 |","|---|---:|---:|---:|---:|---:|---:|"])
    for a,b in (METHODS,(BASELINE,"across"),(BASELINE,"within")):
        series = {r["metric"]:r for r in contrasts if (r["base"],r["model"])==(a,b)}
        line = []
        for k in ("win","floor","four","elite","a2","skips"):
            scale = 1 if k in ("floor","skips") else 100
            c,l,h = [scale*series[k][f] for f in ("change","low","high")]
            line.append(f"{c:+.2f} [{l:+.2f}, {h:+.2f}]")
        x.append("| "+a+" → "+b+" | "+" | ".join(line)+" |")
    x.extend(["","主指标为整局通关。辅助目标按胜场、精英胜、首领胜、进入下一幕与通关构造，只在训练结束后计算各局的信用。除通关率外均为探索性指标。区间只描述这批模型对新游戏种子的波动，不能涵盖所有重新训练的不确定性。"])
    if not any(r["win"] for r in scores):
        n = scores[0]["n"]
        upper = 100*3.8416/(n+3.8416)
        x.append(f"\n每个模型均为 0/{n}，各自的 Wilson 95% 上界为 {upper:.2f}%。零差值不能证明策略等效。")
    return {"models.csv":table(scores),"paired.csv":table(contrasts),"training.csv":table(history),
            "README.md":"\n".join(x)+"\n"}


def build(out,identity,split,result):
    data = dict(schema="duo-pick-report/1",identity=identity,split=split,panel=partition()["sha256"],
                models={k:model_id(out,k,identity) for k in keys(split)},
                lock=locked(out,identity) if split=="test" else None,scores={},deltas={},history=[])
    for key in keys(split):
        if key!=BASELINE:
            d,rows = verify_train(out,key,identity)
            data["deltas"][key] = d
            data["history"].extend(rows)
        data["scores"][key] = verified_rows(out,key,split,identity)
    files = saved(data)
    result.mkdir(exist_ok=False,parents=True)
    dump(result/"evidence.json",data)
    for name,text in files.items():
        (result/name).write_text(text,encoding="utf-8",newline="\n")
    dump(result/"files.json",{k:sha(result/k) for k in (*files,"evidence.json")})
    print(files["models.csv"],flush=True)
    verify(result)


def verify(result):
    data = load(result/"evidence.json")
    require(data["schema"]=="duo-pick-report/1","result version")
    files = saved(data)
    require(load(result/"files.json")=={k:sha(result/k) for k in (*files,"evidence.json")} and
            all((result/k).read_bytes()==text.encode() for k,text in files.items()), "report differs")
    print("PASS portable paired card scores. Full training and trace verification requires local logs.")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",type=Path,required=True)
    verify(parser.parse_args().verify)
