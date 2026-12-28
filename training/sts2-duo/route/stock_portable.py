"""Compact stock results. Verify selected statistics on any machine without loading a policy."""
import argparse
import csv
import io
import math
import re
from statistics import mean
from stock_spec import SPEC, PARENT, Path, pick, seeds, digest, load, dump, require, sha
from stock_scoring import METRICS, contrast, wilson

STATS = ("win","a2","a3","floor","four","elite","menu_discard","battle_discard","total_discard",
         "bottle_battle","boss_use","success_use","at_least_one","take_potion","left_potion")


def table(items):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return f.getvalue()


def select(source,split):
    training = load(source/"training.json")
    data = dict(schema="duo-stock-report/1",split=split,panel=seeds()["sha256"],models={},scores={},training=[])
    for key in pick(split):
        raw = load(source/(key+".json"))
        if key==PARENT:
            data.update(identity=raw["identity"],lock=raw["lock"])
        else:
            t = training[key]
            require(t["key"]==key and t["identity"]==data["identity"] and len(t["series"])==SPEC["epochs"]
                    and t["series"][-1]["ema"]==t["ema"],"training evidence")
            c = t["counts"]
            data["training"].append(dict(key=key,model=t["ema"],episodes=c["games"],steps=c["events"],
                eligible=c["eligible"],used=c["successful"],updates=c["updates"],seconds=t["seconds"]))
        require(raw["key"]==key and raw["identity"]==data["identity"] and raw["lock"]==data["lock"] and
                raw["split"]==split, "wrong score")
        data["models"][key] = raw["model"]
        data["scores"][key] = dict(teams=raw["teams"],rows=raw["rows"],wilson95=raw["wilson95"],
                                  boss_reached=raw["behavior"]["summary"].get("boss_reached",0))
    return data


def stats(data):
    split = data["split"]
    ks = pick(split)
    panel = seeds()["partitions"][split]
    require(data["schema"]=="duo-stock-report/1" and data["panel"]==seeds()["sha256"] and
            set(data["scores"])==set(ks)==set(data["models"]) and
            [t["key"] for t in data["training"]]==list(ks[1:]),"missing protocol or keys")
    expected = digest(dict(identity=data["identity"],models=data["models"],split="test")) if split=="test" else None
    require(data["lock"]==expected, "test lock")
    ids={PARENT:None}
    for t in data["training"]:
        require(t["episodes"]==SPEC["epochs"]*SPEC["teams"] and t["steps"]>=t["eligible"]>0 and
                t["updates"]>0 and math.isfinite(t["seconds"]) and t["seconds"]>0,"training counts")
        ids[t["key"]] = t["model"]
    models = []
    for key in ks:
        require(digest(dict(parent=PARENT,study=data["identity"],model=ids[key]))==data["models"][key],
                "policy fingerprint")
        v = data["scores"][key]
        rows,b = v["rows"],v["teams"]
        require(b["n"]==len(rows)==len(panel) and [r["seed"] for r in rows]==panel,"unexpected seed panel")
        for i,r in enumerate(rows):
            require((r["index"],r["priority"])==(i,i%2) and re.fullmatch("[a-f0-9]{64}",r["trace"]) and
                    all(type(r[k]) is int for k in METRICS) and r["floor"]>0 and
                    0<=r["win"]<=r["a3"]<=r["a2"]<=1 and r["elite"] in (0,1) and
                    r["four"]==int(r["battles"]>=4) and r["at_least_one"]==int(r["success_use"]>0) and
                    r["total_discard"]==r["menu_discard"]+r["battle_discard"] and
                    r["bottle_battle"]>=r["boss_use"]+r["elite_use"]>=0, "invalid row")
        counts = {k:sum(r[k] for r in rows) for k in STATS if k!="floor"}
        require([counts[k] for k in ("win","a2","a3","four","elite")]==
                [b[k] for k in ("clears","act2","act3","four","elite")] and
                list(wilson(counts["win"],len(rows)))==list(v["wilson95"]) and
                abs(mean(r["floor"] for r in rows)-b["mean_floor"])<1.e-10 and
                max(r["floor"] for r in rows)==b["best"] and 0<=v["boss_reached"]<=len(rows),
                "native summary mismatch")
        models.append(dict(model=key,n=len(rows),floor=b["mean_floor"],best=b["best"],
                           boss_reached=v["boss_reached"],steps=b["steps"],**counts))
    pairs = contrast(data["scores"],split)
    rows = []
    for comp,metrics in pairs.items():
        for k,m in metrics.items():
            rows.append(dict(pair=comp,metric=k,seeds=m["n_seeds"],streams=m["replicas"],
                             before=m["base"],after=m["treatment"],change=m["change"],
                             low=m["ci95"][0],high=m["ci95"][1],streams_delta=" ".join(map(str,m["per_replica"]))))
    return models,rows,pairs


def render(data,original=None):
    models,rows,pairs = stats(data)
    if original is not None:
        require(original==pairs, "local and portable contrasts differ")
    history = data["training"]
    title = "独立留出" if data["split"]=="test" else "开发"
    doc=[f"# 双静默猎手 · 标准 A10 药水决策 · {title}集","",
         "从相同的 `full-9101` 出发，只调整药水相关候选的分数。`team` 使用团队目标，`convert` 额外奖励本席在限定时间内发生的实际用药。每个模型在每个种子上只跑一局，全程贪心。详见[方法和复现](../STOCK.md)。","",
         f"共 {sum(t['episodes'] for t in history):,} 局训练、{sum(t['steps'] for t in history):,} 次环境决策，"
         f"{sum(t['eligible'] for t in history):,} 次符合条件的决策和 {sum(t['updates'] for t in history):,} 次优化更新。","",
         "[模型汇总](models.csv) · [配对区间](paired.csv) · [训练表](training.csv) · [逐局数据](evidence.json)","",
         "| 模型 | 局数 | 通关 | 进二幕 | 进三幕 | 均层 | 最远 | 四胜局 | 精英胜局 | 遇首领 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in models:
        doc.append("| {model} | {n} | {win} | {a2} | {a3} | {floor:.2f} | {best} | {four} | {elite} | {boss_reached} |".format(**r))
    doc.extend(["","| 模型 | 战中用药 | 菜单丢药 | 战中丢药 | 首领战用药 | 确认消耗 | 至少一次确认消耗的局数 |",
                "|---|---:|---:|---:|---:|---:|---:|"])
    for r in models:
        doc.append("| {model} | {bottle_battle} | {menu_discard} | {battle_discard} | {boss_use} | {success_use} | {at_least_one} |".format(**r))
    doc.extend(["","上表按动作次数或队局数汇总。战中用药按宿主接受的用药动作统计。确认消耗还要求该席对应物品实际离开库存，范围包含非战斗使用。首领战用药计入战中用药。","",
                "## 配对差异","","每行给出后者减前者和 95% 配对区间。先在同一游戏种子上平均各训练重复，再按种子重采样 5,000 次。率差用百分点，用药和丢药用每局次数。","",
                "| 模型 | 通关率 | 平均楼层 | 四胜率 | 精英胜局率 | 确认消耗 | 丢药合计 |","|---|---:|---:|---:|---:|---:|"])
    for key,metrics in pairs.items():
        line = []
        for k in ("win","floor","four","elite","success_use","total_discard"):
            m = metrics[k]
            mult = 100 if k in ("win","four","elite") else 1
            c,l,h = [v*mult for v in [m["change"],*m["ci95"]]]
            line.append(f"{c:+.2f} [{l:+.2f}, {h:+.2f}]")
        doc.append("| "+key.replace("~"," → ")+" | "+" | ".join(line)+" |")
    doc.extend(["","主要对比是 `team → convert` 的通关率差。增加用药属于行为变化。是否改善生存和推进要看胜场与楼层。其余指标用于探索，未校正多重比较。区间没有涵盖更换父策略和完整重训的不确定性。"])
    if all(r["win"]==0 for r in models):
        n=models[0]["n"]
        doc.append(f"\n所有模型均为 0/{n}，每个模型的 Wilson 95% 上界为 {100*wilson(0,n)[1]:.2f}%。没有观察到任何通关，无法由此判定策略等效。")
    return {"models.csv":table(models),"paired.csv":table(rows),"training.csv":table(history),
            "README.md":"\n".join(doc)+"\n"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--split",choices=("dev","test"))
    args=p.parse_args()
    folder=args.folder
    if args.source:
        data=select(args.source,args.split)
        files=render(data,load(args.source/"changes.json"))
        folder.mkdir(exist_ok=False,parents=True)
        dump(folder/"evidence.json",data)
        for name,body in files.items():
            (folder/name).write_text(body,encoding="utf-8",newline="\n")
        dump(folder/"files.json",{k:sha(folder/k) for k in (*files,"evidence.json")})
    else:
        files=render(load(folder/"evidence.json"))
    require(load(folder/"files.json")=={k:sha(folder/k) for k in (*files,"evidence.json")} and
            all((folder/f).read_bytes()==body.encode() for f,body in files.items()), "portable result changed")
    print("PASS stock panel, paired estimates and report files. Full audit requires the native logs.")


if __name__=="__main__":
    main()
