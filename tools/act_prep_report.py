"""Factorial ablation of deck and resource changes on the frozen long-E policy."""
import argparse
from pathlib import Path
from act_base import ROOT,load,require
from act_plan import training
from act_continue import reserve as continued,seal as parent_test
from act_continue_report import OUT as PARENT
from act_prep import KEY,seal
from act_prep_spec import DEST,reserve,SCOPES,PER,LANES,N
from act_eval import validate
from act_report import data_file,table,interaction,per_policy,show,FULL,confidence
from act_scores import contrast

OUT = ROOT/"docs/results-acts-ready"
DECK,CAMP,BOTH = tuple(SCOPES)
LABEL = {KEY:"原续训策略",DECK:"只改选牌",CAMP:"只改休息处和商店",BOTH:"两项同时改"}
PAIRS = ((KEY,DECK,"只改选牌"),(KEY,CAMP,"只改休息处和商店"),(CAMP,BOTH,"改过整备后再改选牌"),
         (DECK,BOTH,"改过选牌后再改整备"),(KEY,BOTH,"两项合计"))


def calculate(runs):
    effects = {}
    changes = {}
    for a,b,name in PAIRS:
        effects[name] = contrast([runs[a]],[runs[b]],FULL)
        pairs = list(zip(runs[a],runs[b],strict=True))
        changes[name] = dict(added=sum(y["enter"]>x["enter"] for x,y in pairs),
                              lost=sum(y["enter"]<x["enter"] for x,y in pairs),
                              changed=sum(x["trace"]!=y["trace"] for x,y in pairs))
    effects["两项交互"] = interaction(dict(base=runs[KEY],potion=runs[CAMP],card=runs[DECK],merged=runs[BOTH]))
    return dict(groups={k:per_policy(rows) for k,rows in runs.items()},effects=effects,changes=changes)


def brief(report,n,train):
    g = report["groups"]
    lines = ["# 打首领前，怎样准备更有效","",
        f"双静默猎手，标准 A10。每组使用相同的 {n} 个独立留出开局，从正常开局到自然胜负。"
        "首领前的选牌、休息处和商店共用一组新增权重。从同一模型分别关闭两类改动，战斗、选路、用药策略始终冻结。"
        "选牌包括拿牌和跳过。休息处和商店包括合法的升级、购买、移除以及离开。","",
        "| 改动 | 见首领 | 首领胜 | 进第二幕 | 遇战 | 首战胜 | 连胜两战 | 进第三幕 | 全局胜 | 均层 | 最远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,group in g.items():
        t = group["totals"]
        row = [t[v] for v in ("boss","boss_win","enter","fight2","first2","both2","act3","win")]
        lines.append(f"| {LABEL[k]}（{k}） | "+" | ".join(map(str,row))+f" | {t['floor']/n:.2f} | {t['best']} |")
    lines += ["","## 同一开局下的变化","",
          "比例差以百分点计，方括号为按种子配对重采样 5,000 次的 95% 区间。新增和损失分别计算从失败变为过幕、从过幕变为失败的开局。"
          "交互项衡量整备改动如何改变选牌带来的收益。","",
          "| 改动 | 第一幕通过率 | 见首领率 | 第二幕连胜两战率 | 平均楼层 | 新增 | 损失 | 轨迹改变 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,v in report["effects"].items():
        c = report["changes"].get(name)
        counts = " | ".join(str(c[t]) for t in ("added","lost","changed")) if c else "— | — | —"
        lines.append("| "+name+" | "+" | ".join(show(v[k],k!="floor") for k in
                     ("enter","boss","both2","floor"))+" | "+counts+" |")
    lines += ["","## 到达后的表现","",
         "不同整备策略会改变到达首领时的血量、牌组和能走到这里的开局。以下条件胜率只描述各组，各组的过幕率统一用完整开局数作分母。",""]
    for k,group in g.items():
        lines.append(f"- **{LABEL[k]}** 的过幕率为 {confidence(group['rates']['enter'])}。"
                     f"到首领后胜率为 {confidence(group['conditional']['boss'])}。"
                     f"遇到第二幕战斗后的连胜两战率为 {confidence(group['conditional']['both2'])}。")
    t = train["totals"]
    lines += ["","## 训练规模和限制","",
        f"共 {N} 轮，每轮 {PER} 个新训练开局，每个开局有一局冻结策略参照和 {LANES-1} 局仅在指定菜单采样的对局。"
        f"冻结参照有 {t['control_enter']}/{t['control']} 局过幕，采样有 {t['sample_enter']}/{t['sample']} 局过幕。"
        f"同开局的四局中过幕结果有差别的有 {t['mixed']}/{t['control']} 组。训练过程中的采样比例不能代替独立测试胜率。","",
        f"共受理 {t['steps']:,} 次决策，其中用于学习的选牌有 {t['offer']:,} 次，休息处和商店有 {t['resources']:,} 次。"
        f"席位一、二分别贡献 {t['seat0']:,}、{t['seat1']:,} 次学习决策。训练用时 {train['seconds']/60:.1f} 分钟，"
        f"每秒 {t['steps']/train['seconds']:.1f} 次受理决策。","",
        f"本次增加 {n*len(SCOPES):,} 个策略与种子组合，另复用原续训参照。未发生宿主错误或中止。"
        "这是开发集诊断后追加的一条训练流，未校正多重比较，区间不包括重新训练的波动。仅验证本机离线对局。","",
        "[训练登记](../evidence/acts-ready.json) · [测试登记](../evidence/acts-ready-test.json) · "
        "[逐局 CSV](teams.csv) · [全部统计](effects.json) · [逐局结果](scores/) · [方法](../ACTS.md)",""]
    return "\n".join(lines).encode("utf-8")


def export(source=None,dest=OUT):
    lock,bank = training()
    reg,_ = continued(lock,bank)
    ready = reserve(reg)
    study = seal(lock,reg,ready)
    parent = parent_test(lock,reg)
    n = study["design"]["teams"]
    runs = {KEY:validate(load(PARENT/"scores"/(KEY+".json")),parent,KEY)}
    src = source/"ready"/f"test-{n}"/"share" if source else dest/"scores"
    require({f.name for f in src.glob("*.json")}=={k+".json" for k in SCOPES},"wrong preparation set")
    data = {k:load(src/(k+".json")) for k in SCOPES}
    runs.update({k:validate(v,study,k) for k,v in data.items()})
    report = calculate(runs)
    files = {"README.md":brief(report,n,load(DEST)),"teams.csv":table(runs),"effects.json":data_file(report)}
    files.update({"scores/"+k+".json":data_file(v) for k,v in data.items()})
    for name,raw in files.items():
        p = dest/name
        if source and not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(raw)
        require(p.read_bytes()==raw,"different preparation result "+name)
    print("PASS",n,"paired seeds, complete preparation factorial")


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--export",type=Path)
    export(a.parse_args().export)
