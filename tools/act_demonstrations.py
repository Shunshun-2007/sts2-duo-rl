"""Count unique failure openings and actual demonstrations. No hands, rewards or RNG exposed."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import re
from act_base import ROOT,digest,load,require,agreement,read_rows,token
from act_plan import training
from act_proof import valid_hash
from act_report import data_file
from act_continue import reserve as continuation
from act_prep_spec import reserve as prep
from act_prep import weights
from act_rescue import (DEST,GOALS,WIDTH,TEMPS,KEEP,ROOT_RNG,LIMIT,reserve,publish)

FILE = DEST/"examples.json"
PAGE = ROOT/"docs/ACTS-DEMONSTRATIONS.md"
FIELDS = ("study","parent","goal","initial","available","sources","pool")
METRICS = ("teams","prefix","steps","eligible","wins","recovered","kept","groups","taught","seat0","seat1")
L = len(TEMPS)


def extract(rows,goal):
    """One registered training block in the original job order."""
    out = []
    for j in range(0,len(rows),L):
        group = rows[j:j+L]
        lanes = []
        require(len(group)==L,"incomplete retry set")
        for k,r in enumerate(group):
            i = r["index"]
            require(r["split"]=="train" and r["seed"]==token("train",i) and r["target"]==goal
                    and r["lane"]==k and r["accepted"]==r["steps"]==len(r["moves"]),"wrong lane")
            step = r["prefix_actions"]
            b = next(a for a,x in enumerate(r["fights"]) if x["step"]==step)
            f = r["fights"][b]
            pos = sum(x["act"]==2 for x in r["fights"][:b+1])
            require((goal=="boss" and pos==0 and f["room"]=="Boss" and f["act"]==1)
                    or (goal=="early" and f["act"]==2 and pos in (1,2)),"different target")
            item = [i,r["starts"][b]["prefix"],step,r["source"],pos,"+".join(f["enemies"]) or "UNKNOWN"]
            if k==0:
                identity = item
            require(item==identity and f["status"] in ("won","loss") and r["recovered"]==(f["status"]=="won")
                    and all(step<=p<f["end"] for p in r["randomized"]),"different opening or outcome")
            c = Counter(r["moves"][p][1] for p in r["randomized"])
            require(c[0]+c[1]==len(r["randomized"]),"invalid seat")
            lanes.append([r["trace"],r["steps"],int(r["recovered"]),c[0],c[1]])
        out.append([*identity,lanes])
    return out


def metrics(item,goal):
    i,key,step,source,pos,foe,lanes = item
    require(valid_hash(key) and valid_hash(source) and type(i) is int and 0<=i<8192 and type(step) is int
            and 0<step and len(lanes)==L and re.fullmatch(r"[A-Z0-9_+]+",foe)
            and ((goal=="boss" and pos==0) or (goal=="early" and pos in (1,2))),"bad target identity")
    for trace,n,ok,a,b in lanes:
        require(valid_hash(trace) and all(type(t) is int for t in (n,ok,a,b)) and ok in (0,1)
                and n>step and a>=0 and b>=0 and a+b<=n-step,"bad retry count")
    wins = sum(v[2] for v in lanes)
    eligible = [k for k,v in enumerate(lanes) if v[2] and v[3]+v[4]>0]
    use = sorted(eligible,key=lambda k:digest([ROOT_RNG,goal,i,k]))[:KEEP]
    a,b = [sum(lanes[k][seat] for k in use) for seat in (3,4)]
    return dict(teams=L,prefix=step*L,steps=sum(v[1] for v in lanes),
                eligible=sum(v[3]+v[4] for v in lanes),wins=wins,recovered=int(wins>0),
                kept=len(use),groups=int(bool(use)),taught=a+b,seat0=a,seat1=b)


def audit(d,blocks):
    goal = d["goal"]
    require(len(blocks)==len(d["proof"]),"wrong block count")
    tag = {k:d[k] for k in FIELDS}
    all_entries = []
    counts = Counter(dict.fromkeys(METRICS,0))
    for j,(block,p) in enumerate(zip(blocks,d["proof"],strict=True)):
        rs,files = block
        require(len(rs)==min(d["sources"]-j*WIDTH,WIDTH) and
                digest([u[0] for r in rs for u in r[-1]])==p[0],"trace digest mismatch")
        g = Counter()
        for r in rs:
            g.update(metrics(r,goal))
        require(g["steps"]==p[1]["decisions"] and g["teams"]==p[1]["teams"] and
                digest([dict(tag,batch=j),dict(g),files])==p[2],"training batch disagreement")
        counts.update(g)
        all_entries += rs
    require(len({x[0] for x in all_entries})==d["sources"]==len(all_entries) and
            digest([x[:4] for x in all_entries])==d["pool"] and dict(counts)==d["totals"],"demonstration totals")
    return all_entries


def read_local(root,d):
    folder = root/"rescue"/"learn"/d["goal"]
    require(load(folder/"final.json")==d,"unpublished model")
    result = []
    for j in range(len(d["proof"])):
        m = load(folder/f"done-{j:03}.json")
        block = agreement(folder,m)
        rows = read_rows(block/"games.jsonl.gz")
        result.append([extract(rows,d["goal"]),m["files"]])
    return result


def report(records):
    lines = ["# 自模仿真正学到了哪些战斗的示范","",
        "从训练期间的真实败局中，每个阶段每个种子只选一个开场。先从原生开局复放到败战，"
        "再用八种固定温度各重试一次。每次只在该场战斗的合法出牌决策中采样。"
        "第二幕第二战的重试完整保留第一战的原有动作。","",
        "每行依次列出不同失败开场数、八次都失败的开场数、至少赢一次的开场数、"
        "所有获胜尝试、真正有效的教学开场和示范。每个开场最多保留两场，"
        "按固定摘要顺序选取。学习时先对教学开场等权，再对开场内的示范等权。"
        "最后两列为两名猎手在示范中实际提供的训练动作。",""]
    def show(label,pairs):
        g = Counter()
        for _,c in pairs:
            g.update(c)
        lines.append(f"| {label} | {len(pairs)} | {len(pairs)-g['recovered']} | {g['recovered']} | "
                     f"{g['wins']} / {g['teams']} | {g['groups']} | {g['kept']} | {g['seat0']} | {g['seat1']} |")
    def table(name):
        lines.extend(["## "+name,"","| 来源 | 开场 | 全败 | 至少一胜 | 胜场 / 尝试 | 教学开场 | 示范 | 甲动作 | 乙动作 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for goal in GOALS:
        items = [(v,metrics(v,goal)) for v in records[goal]]
        if goal=="boss":
            cut = LIMIT["boss"]//2
            table("第一幕首领的失败样本如何选取")
            show("按最后可见敌方血量优先",items[:cut])
            show("从其余开场按摘要选取",items[cut:])
            lines += ["","血量不可读时排在有读数的开场之后。首组有意优先选接近胜利的失败战斗，"
                      "还可能受首领初始血量、召唤物和可见性影响。不能将两组差异解释为选样方法的因果效果。",""]
        for pos in ((0,) if goal=="boss" else (1,2)):
            table(("第一幕首领","第二幕第一场战斗","第二幕第二场战斗")[pos])
            group = [(r,g) for r,g in items if r[4]==pos]
            enemies = defaultdict(list)
            for r,g in group:
                enemies[r[5]].append((r,g))
            for name,x in sorted(enemies.items(),key=lambda e:(-len(e[1]),e[0])):
                show(name,x)
            show("合计",group)
            lines.append("")
    lines += ["同一开场重复成功只代表训练覆盖。泛化能力需要看完整留出开局。"
              "没有成功示范的敌人仍有可能受到其他敌人的共享参数更新影响。","",
              "公开数字可核对开场摘要、每个批次的轨迹摘要、示范选择规则、动作数和训练总计。"
              "敌人标识和战斗次序取自本机战斗记录，独立还原这些字段需要原始训练数据。","",
              "[分组记录](../models/acts-v2/rescue/examples.json) · [训练登记](evidence/acts-rescue-v2.json) · "
              "[第二幕原始训练覆盖](ACTS-EARLY.md) · [复现说明](ACTS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(root=None):
    lock,bank = training()
    prior,_ = continuation(lock,bank)
    reg = reserve(prep(prior))
    publish(reg,weights(lock,prior))
    data = {} if root else load(FILE)
    records = {}
    for goal in GOALS:
        d = load(DEST/(goal+".json"))
        if root:
            data[goal] = read_local(root,d)
        records[goal] = audit(d,data[goal])
    require(set(data)==set(GOALS),"unexpected demonstration groups")
    for dest,raw in ((FILE,data_file(data)),(PAGE,report(records))):
        if root and not dest.exists():
            dest.write_bytes(raw)
        require(dest.read_bytes()==raw,"demonstration evidence changed")
    print("PASS distinct training openings",*[len(records[k]) for k in GOALS])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    export(p.parse_args().export)
