"""First and second encounters in Act 2. Count teams separately from repeated training attempts."""
import argparse
import re
from pathlib import Path
from collections import Counter,defaultdict

from act_base import ROOT,require,digest,load,agreement,read_rows
from act_plan import STREAMS
from act_proof import valid_hash
from act_exposure import folders,REPS,analyze
from act_report import data_file

TABLE = ROOT/"docs/ACTS-EARLY.md"
DATA = ROOT/"models/acts-v2/early-openings.json"
STATUS = ("won","loss","departed","win")
FOCUS = "TUNNELER"


def extract(game):
    battles = [[("+".join(f["enemies"]) or "UNKNOWN"),f["status"],sum(f["hp"]),
                digest(game["starts"][j]),game["starts"][j]["prefix"]]
               for j,f in enumerate(game["fights"]) if f["act"]==2][:2]
    return [game["index"],game["trace"],battles]


def inspect(item):
    i,trace,battles = item
    require(type(i) is int and i>=0 and valid_hash(trace) and 1<=len(battles)<=2,"invalid appearance")
    for j,(enemy,result,hp,prefix,op) in enumerate(battles):
        require(re.fullmatch("[A-Z0-9_+]+",enemy) and result in STATUS and
                type(hp) is int and 0<=hp<100000 and valid_hash(prefix) and valid_hash(op) and
                (result not in ("loss","win") or j==len(battles)-1),"invalid Act 2 reading")
    return "".join("1" if b[1]=="won" else "0" for b in battles)


def verify_panel(items,scores):
    eligible = [r for r in scores if r["fight2"]]
    for item,r in zip(items,eligible,strict=True):
        flags = inspect(item)
        i,trace,battles = item
        require((i,trace,battles[0][0],battles[0][3])==
                (r["index"],r["trace"],r["a2_enemy"],r["a2_prefix"]) and
                (int(flags[0]),int(flags=="11"))==(r["first2"],r["both2"]),"wrong Act 2 start or score")
        if battles[-1][1]=="loss" and r["last_enemy"]:
            require(r["last_enemy"]==battles[-1][0],"wrong terminal encounter")


def count(items,focus=None):
    d = Counter()
    for i,trace,battles in items:
        for j,(enemy,status,hp,_p,_u) in enumerate(battles,1):
            if focus and enemy!=focus:
                continue
            d[j,"appear"] += 1
            d[j,status] += 1
            d[j,"hp"] += hp
    return d


def rates(d,j):
    if not d[j,"appear"]:
        return "—"
    return f"{d[j,'won']} / {d[j,'appear']}"


def ordering(items):
    data = defaultdict(list)
    for i,trace,battles in items:
        for j,(enemy,status,hp,_,_) in enumerate(battles,1):
            data[j,enemy].append((i,status,hp))
    return sorted(data.items(),key=lambda x:(x[0][0],-sum(status=="loss" for _,status,hp in x[1]),
                                             -len(x[1]),x[0][1]))


def breakdown(name,items):
    lines = [f"### {name}","",
             "| 第二幕 | 开场敌人 | 遇见 | 来源种子 | 胜 | 败 | 其他 | 平均入场生命 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (j,foe),part in ordering(items):
        n = len(part)
        s = len({i for i,w,hp in part})
        won = sum(w=="won" for i,w,hp in part)
        lost = sum(w=="loss" for i,w,hp in part)
        lines.append(f"| 第 {j} 战 | {foe} | {n} | {s} | {won} | {lost} | {n-won-lost} | "
                     f"{sum(hp for i,w,hp in part)/n:.1f} |")
    if not items:
        lines.append("| — | 未遇战 | 0 | 0 | 0 | 0 | 0 | — |")
    return lines+[""]


def training(src=None):
    cache = {} if src else load(DATA)
    lines = ["# 第二幕前两战，哪些敌人最常打输","",
             "以下只含第二幕定向训练。状态从普通开局到达，每个入选开场在同一轮试四次，后续轮次也可能再次抽到。"
             "首战和第二战按真实出场次序分别计数，未打到第二战的尝试不计入该战分母。"
             "入场生命是两人之和。其他指离开战斗等情况。","",
             "| 训练流 | 来源种子 | 首战胜 / 遇战 | 第二战胜 / 遇战 | 连胜两战 |",
             "|---|---:|---:|---:|---:|"]
    sections = []
    for rep in REPS:
        local,bundle = folders(src or ROOT,rep,"early")
        ref = load(bundle/"final.json")
        groups = load(bundle/"exposure.json")
        analyze(groups,ref)
        if src:
            items = []
            for j,proof in enumerate(ref["proof"]):
                block = agreement(local,load(local/f"done-{j:03}.json"))
                rows = read_rows(block/"games.jsonl.gz")
                require(digest([r["trace"] for r in rows])==proof[0],"different training block")
                items.extend(map(extract,rows))
            cache[str(rep)] = items
        items = cache[str(rep)]
        expected = [(i,op,w,h) for i,op,results,traces in groups["groups"]
                    for w,h in zip(results,traces,strict=True)]
        for (i,op,w,h),item in zip(expected,items,strict=True):
            require((i,op,w,h)==(item[0],item[2][0][4],inspect(item),item[1]),"Act 2 training label")
        name = str(rep) if rep in STREAMS else "续训"
        v = count(items)
        lines.append(f"| {name} | {len(set(r[0] for r in items))} | {rates(v,1)} | {rates(v,2)} | "
                     f"{sum(t[2]=='11' for t in expected)} |")
        sections += breakdown(name,items)
    require(set(cache)==set(map(str,REPS)),"unexpected training streams")
    t = cache[str(REPS[-1])]
    focus,all_ = count(t,FOCUS),count(t)
    lines += ["",f"在续训中，首战的 {all_[1,'loss']} 次失败里有 {focus[1,'loss']} 次对手是 {FOCUS}。"
               f"第二战的 {all_[2,'loss']} 次失败里有 {focus[2,'loss']} 次遇到它。"
               "这个现象来自训练记录，独立测试按同一敌人和战斗顺序另查。","",
               *sections,"[开场数据](../models/acts-v2/early-openings.json) · [采样重复度](ACTS-EXPOSURES.md) · "
               "[方法](ACTS.md)",""]
    for path,data in ((DATA,data_file(cache)),(TABLE,"\n".join(lines).encode("utf-8"))):
        if src and not path.exists():
            path.write_bytes(data)
        require(path.read_bytes()==data,"training encounter evidence changed")
    print("PASS training encounters",len(t),"continuation attempts",focus[1,"loss"],focus[2,"loss"])


def panel(data,scores):
    require(set(data)==set(scores),"missing encounter arm")
    lines = ["# 第二幕首战与第二战分别遇到了什么","",
        "每列按实际遇战次数作分母。未抵达、未发生的第二战都不计作该战战败。"
        "TUNNELER 是根据训练集提出的观察对象。各行开局相同，不要将多份模型重复遇到的敌人当作独立样本。","",
        "| 策略 | 首战胜 / 遇战 | 第二战胜 / 遇战 | 首战对 TUNNELER | 第二战对 TUNNELER | 两战遇它而败 / 全部败场 |",
        "|---|---:|---:|---:|---:|---:|"]
    sections = []
    for k,group in scores.items():
        items = data[k]
        verify_panel(items,group["rows"])
        d,f = count(items),count(items,FOCUS)
        a,b = (x[1,"loss"]+x[2,"loss"] for x in (f,d))
        lines.append(f"| {k} | {rates(d,1)} | {rates(d,2)} | {rates(f,1)} | {rates(f,2)} | "
                     + (f"{a} / {b}" if b else "—")+" |")
        if k in ("P-9901","long-B","long-E","ready-deck","ready-both","ready-sil-E","mirror-B",
                 "visible-B","focus-deck","deck-B","deck-E"):
            sections += breakdown(k,items)
    lines += ["","## 两次干预之间还有多少相同的第二战","",
              "换掉第二幕策略前，首战起点必须完全一样。第二战可能因首战行动而改变。"
              "这里按首战是否都赢、是否都继续到第二战和第二战前缀摘要是否相同分开统计。"
              "第二战的观察均值不代表只更换第二战策略的因果效果。","",
              "| 对照 → 处理 | 同首战 | 都赢首战 | 都见第二战 | 第二战前缀相同 | 仅处理连胜 | 仅对照连胜 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    pairs = [(f"B-{r}",f"E-{r}") for r in STREAMS]+[("long-B","long-E"),("sil-B","sil-E"),
                                                          ("ready-sil-B","ready-sil-E"),("deck-B","deck-E")]
    for a,b in pairs:
        if a not in data or b not in data:
            continue
        both = again = same = gained = lost = 0
        for x,y in zip(data[a],data[b],strict=True):
            l,r = x[2],y[2]
            require(x[0]==y[0] and l[0][0]==r[0][0] and l[0][2:]==r[0][2:],"different first battle")
            both += int(l[0][1]==r[0][1]=="won")
            if len(l)==len(r)==2:
                again += 1
                same += int(l[1][3]==r[1][3])
            gained += int(inspect(x)!="11" and inspect(y)=="11")
            lost += int(inspect(x)=="11" and inspect(y)!="11")
        lines.append(f"| {a} → {b} | {len(data[a])} | {both} | {again} | {same} | {gained} | {lost} |")
    lines += ["","## 按战斗顺序和开场敌人分组","",
              "入场生命是两席之和。其他表示离开等没有产出战斗胜负的情况。"
              "首战的出现、敌人、完整前缀和连胜标签与逐局成绩交叉核对。第二战的对手及生命来自本机原始记录。","",
              *sections,"[逐局核对](README.md) · [训练时的敌人分布](../../ACTS-EARLY.md) · "
              "[完整计数](counters.json)",""]
    return "\n".join(lines).encode("utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    training(p.parse_args().export)
