"""Recompute public paired effects and Chinese tables from the locked, team-level scores."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean
from act_base import ROOT, load, require, ARMS
from act_plan import STREAMS, training
from act_eval import lock_test, validate, compare_prefixes
from act_scores import BITS, totals, contrast, conditioned
from act_proof import KEYS, RELEASE, check_bank
from duo_eval import wilson

TITLE = dict(base="原模型",potion="仅药水",card="仅选牌",merged="合并",G="通用战斗",B="加首领专训",E="再加第二幕专训")
COMPARISONS = (
    ("base","potion","仅加药水"),("base","card","仅加选牌"),("potion","merged","已有药水，再加选牌"),
    ("card","merged","已有选牌，再加药水"),("base","merged","两项合并"),
    ("merged","G","加入通用战斗训练"),("G","B","只替换首领策略"),
    ("B","E","只替换第二幕策略"),("merged","E","完整训练相对合并基线"))
TARGET = ROOT/"docs/results-acts"
FULL = ("enter","boss","first2","both2","four","elite","floor","win")
NAMES = dict(enter="通过第一幕",boss="到达首领",first2="赢下第二幕首战",both2="赢下第二幕头两场",
             four="至少四胜",elite="赢过精英",floor="平均楼层",win="整局胜利")


def label(key):
    name,*rep = key.split("-")
    return TITLE[name]+(" "+rep[0] if rep else "")


def rate(n,total):
    return None if not total else dict(n=n,total=total,rate=n/total,ci95=wilson(n,total))


def per_policy(rows):
    t = totals(rows)
    overall = {k:rate(t[k],len(rows)) for k in BITS}
    conditional = dict(boss=rate(t["boss_win"],t["boss"]),first2=rate(t["first2"],t["fight2"]),
                       both2=rate(t["both2"],t["fight2"]))
    boss = {}
    for enemy in sorted({r["boss_enemy"] for r in rows if r["boss"]}):
        part = [r for r in rows if r["boss_enemy"]==enemy]
        eligible = [r["boss_left"] for r in part if r["boss_read"]]
        boss[enemy] = dict(n=len(part),won=sum(r["boss_win"] for r in part),
                           hp=mean(r["boss_hp"] for r in part),left=mean(eligible) if eligible else None,
                           observed=len(eligible),rounds=mean(r["boss_turns"] for r in part))
    return dict(totals=t,rates=overall,conditional=conditional,boss_types=boss,
                furthest=[r["seed"] for r in rows if r["floor"]==t["best"]])


def interaction(runs):
    # Difference in the effect of adding cards with and without the potion head.
    def effect(a,b):
        return [dict(index=x["index"],priority=x["priority"],seed=x["seed"],
                     **{k:y[k]-x[k] for k in FULL}) for x,y in zip(runs[a],runs[b],strict=True)]
    return contrast([effect("base","card")],[effect("potion","merged")],FULL)


def calculate(runs,streams):
    compare_prefixes(runs)
    def group(label,reps):
        return [runs[label] if label in ARMS else runs[f"{label}-{r}"] for r in reps]
    summaries = {k:per_policy(rows) for k,rows in runs.items()}
    effects = {}
    for a,b,_ in COMPARISONS:
        reps = [0] if a in ARMS and b in ARMS else streams
        effects[f"{b}-{a}"] = contrast(group(a,reps),group(b,reps),FULL)
    effects["interaction"] = interaction(runs)
    scope = {}
    for r in streams:
        g,b,e = (runs[f"{k}-{r}"] for k in ("G","B","E"))
        scope[str(r)] = dict(boss=conditioned(g,b,"boss"),early=conditioned(b,e,"early"))
    return dict(groups=summaries,effects=effects,conditional=scope)


def pm(x,scaled=True):
    return f"{x*100:+.2f}" if scaled else f"{x:+.2f}"


def show(effect,scaled=True):
    return f"{pm(effect['change'],scaled)} [{', '.join(pm(x,scaled) for x in effect['ci95'])}]"


def confidence(r):
    if not r:
        return "未遇到"
    a,b = r["ci95"]
    return f"{r['n']}/{r['total']}（{100*r['rate']:.1f}%，95% 区间 {100*a:.1f}% 至 {100*b:.1f}%）"


def brief(report,n,streams):
    groups = report["groups"]
    effects = report["effects"]
    lines = ["# 标准 A10 双静默猎手 · 第一幕通过率与第二幕开局","",
             f"每个模型各用相同的 {n} 个全新种子。两席共享权重，各看本席可见信息。每个种子从头到尾只跑一局，单步贪心，无搜索。所有到达率都包含在途中出局的队伍。","",
             "## 正式测试","",
             "| 策略 | 至少四胜 | 赢过精英 | 到首领 | 赢首领 | 到第二幕 | 第二幕遇战 | 首战胜 | 连赢两场 | 第三幕 | 通关 | 均层 | 最高层 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,g in groups.items():
        t = g["totals"]
        vals = [t[k] for k in ("four","elite","boss","boss_win","enter","fight2","first2","both2","act3","win")]
        lines.append(f"| {label(key)} | "+" | ".join(map(str,vals))+f" | {t['floor']/n:.2f} | {t['best']} |")
    lines += ["","## 整局通过率与到达后胜率",""]
    for k in ("merged",*(f"E-{r}" for r in streams)):
        g = groups[k]
        lines += [f"- **{label(k)}** 的第一幕通过率为 {confidence(g['rates']['enter'])}。"
                  f"到达首领后打赢的比例为 {confidence(g['conditional']['boss'])}。"
                  f"进入第二幕首战后取胜的比例为 {confidence(g['conditional']['first2'])}。"]
    lines += ["","## 哪一步带来了变化","",
              "主比较为完整训练相对合并策略的第一幕通过率差。百分比指标以百分点计，方括号给出 5,000 次按种子配对重采样的 95% 区间。每条训练流先在同种子上求差，再对流取平均。表中其他比较用来诊断，没有校正多重比较。","",
              "| 加入的策略 | 到首领 | 第一幕通过 | 第二幕首战胜 | 连赢两场 | 平均楼层变化 |",
              "|---|---:|---:|---:|---:|---:|"]
    for a,b,text in (*COMPARISONS,("","","药水和选牌的交互效应")):
        e = effects[f"{b}-{a}" if a else "interaction"]
        lines.append("| "+text+" | "+" | ".join(show(e[k],k!="floor") for k in
                     ("boss","enter","first2","both2","floor"))+" |")
    lines += ["","交互效应比较在启用药水和关闭药水时，增加选牌策略分别带来的变化。所有重复都从同一基础模型开始，不能视为完全独立的从零训练。全同结果的经验区间会退化，请同时参考原始计数和 Wilson 区间。","",
              "## 在完全相同的战斗开场下，专训有用吗","",
              "换首领策略只允许从首领战开始影响结果。换第二幕策略只允许从第二幕实际遇战开始影响结果。两次比较均核对开战状态、此前动作和座次。未到达相应战斗的两边逐局轨迹完全相同。","",
              "| 训练流 | 相同首领开局 | 通用→专训过幕 | 敌方残血变化 | 相同第二幕首战 | 通用→专训首战胜 | 通用→专训连胜 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for rep in streams:
        g,b,e = (groups[f"{k}-{rep}"]["totals"] for k in ("G","B","E"))
        q = report["conditional"][str(rep)]
        change = q["boss"]["effects"].get("boss_left")
        left = (show(change,False)+f"（{change['n_seeds']} 对）") if change else "无完整读数"
        lines.append(f"| {rep} | {q['boss']['n']} | {g['enter']} → {b['enter']} | {left} | "
                     f"{q['early']['n']} | {b['first2']} → {e['first2']} | {b['both2']} → {e['both2']} |")
    lines += ["","残血为败局最后一次行动前画面上所有存活敌人的总血量，胜局记 0。变化为负表示残血减少。若宿主对存活敌人报告负数生命，该对仅从残血比较中移除，原始胜负和其余统计全部保留。有召唤、再生或多形态时要结合胜负一起看。","",
              "## 出局地点","",
              "| 策略 | 普通战 | 精英 | 首领 | 其他战斗 | 战斗外 | 整局胜利 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key,g in groups.items():
        f = g["totals"]["outcomes"]
        lines.append(f"| {label(key)} | "+" | ".join(str(f.get(k,0)) for k in
                     ("normal","elite","boss","other","event","victory"))+" |")
    steps = sum(g["totals"]["steps"] for g in groups.values())
    lines += ["",f"共 {len(groups)*n:,} 次完整队局、{steps:,} 次受理决策。原生错误、截断、中止、放弃、顺序冲突、映射缺失、溢出和未知词条均为 0。成绩来自本机离线协议回环。尚未验证双客户端联机。","",
              "[药水与选牌四组消融](SWITCHES.md) · [方法与复现步骤](../ACTS.md) · [逐局 CSV](teams.csv) · [统计明细](effects.json) · [各模型原始分数](scores/) · [测试登记](../evidence/acts-test.json)",""]
    return "\n".join(lines)


def table(runs):
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s,fieldnames=["policy",*next(iter(runs.values()))[0]],lineterminator="\n")
    writer.writeheader()
    for k,rows in runs.items():
        for r in rows:
            writer.writerow(dict(policy=k,**r))
    return s.getvalue().encode("utf-8-sig")


def data_file(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")


def export(source=None,dest=TARGET):
    lock,bank = training()
    check_bank(load(RELEASE/"bank.json"),bank)
    reg = lock_test(lock)
    n = reg["design"]["teams"]
    folder = source/f"test-{n}"/"share" if source else dest/"scores"
    require({p.name for p in folder.glob("*.json")}=={k+".json" for k in KEYS},"missing or extra models")
    data = {key:load(folder/(key+".json")) for key in KEYS}
    runs = {key:validate(item,reg,key) for key,item in data.items()}
    report = calculate(runs,STREAMS)
    print("Primary",report["effects"]["E-merged"]["enter"],flush=True)
    outputs = {"effects.json":data_file(report),"teams.csv":table(runs),
               "README.md":brief(report,n,STREAMS).encode("utf-8")}
    for key,d in data.items():
        outputs["scores/"+key+".json"] = data_file(d)
    for name,raw in outputs.items():
        path = dest/name
        if source and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        require(path.read_bytes()==raw,"report drift "+name)
    print("PASS",len(KEYS),"arms,",n,"paired seeds, verified report and all portable scores",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    p.add_argument("--dest",type=Path,default=TARGET)
    args = p.parse_args()
    export(args.export,args.dest)
