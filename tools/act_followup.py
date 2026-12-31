"""A compact offline comparison of disjoint cohorts, one pair and one denominator at a time."""
import argparse
import json
from math import isclose

from act_base import ROOT,TOOL,load,require,digest
from act_audit import ACTORS
from act_scores import contrast
from act_robust import BOSSES,holm
from act_stability import exact
from act_report import rate

OUT = ROOT/"docs/results-acts/followup.html"
OLD = (("base","merged","enter","合并药水和选牌"),
       ("long-E","ready-deck","enter","改练奖励选牌"),
       ("ready-deck","deck-B","enter","只换第一幕首领策略"),
       ("deck-B","deck-E","both2","只换第二幕开头两战策略"))
NEW = (("joined","joint","enter","同时学习选路和休息处"),
       ("deck-E","joined","enter","启用已训练的整备"),
       ("joined","new-route","enter","单独学习选路"),
       ("joined","new-rest","enter","单独学习休息处"))
NAMES = {"base":"原策略","merged":"药水＋选牌","long-E":"已续训战斗","ready-deck":"已改练选牌",
         "deck-B":"再练首领","deck-E":"再练二幕","joined":"战斗＋整备","new-route":"整备＋新选路",
         "new-rest":"整备＋新休息处","joint":"两项都用","vs-elite":"再练两种精英",
         "vs-boss":"再练两种首领","vs-early":"再练二幕地道虫"}
ENCOUNTERS = (("deck-E","vs-early","enter","菜单与五种遭遇合计"),
              ("joint","vs-elite","enter","只换两种精英战"),
              ("vs-elite","vs-boss","enter","再换两种首领战"),
              ("vs-boss","vs-early","both2","再换二幕地道虫"))
NAMES.update({"joined-combat":"旧路线与休息处＋专训","rest-combat":"新休息处＋专训"})
CROSS = (("deck-E","rest-combat","enter","补充 · 原路线加休息处与专训"),
         ("joined","joined-combat","enter","补充 · 原菜单下加专训"),
         ("new-rest","rest-combat","enter","补充 · 新休息处下加专训"),
         ("joined-combat","rest-combat","enter","补充 · 开专训后换休息处"),
         ("rest-combat","vs-early","enter","补充 · 开专训后换路线"))
NAMES.update({"no-extra":"两种增量都关","potions-only":"只加药水评分","offers-only":"只加选牌评分"})
FACTOR = (("no-extra","rest-combat","enter","药水和选牌一起启用"),
          ("offers-only","rest-combat","enter","已有选牌，再加药水"),
          ("potions-only","rest-combat","enter","已有药水，再加选牌"),
          ("deck-E","rest-combat","enter","整备、休息处和专训合计"),
          ("rest-combat","vs-early","enter","保留专训，再换选路"))


def compact(r):
    label = BOSSES.get(r["boss_enemy"],"其他首领" if r["boss"] else "")
    return [r["floor"],r["battles"],label,r["enter"],r["first2"],r["both2"],r["act3"],r["win"],
            r["outcome"],r["uses"],r["picks"]]


def block(title,text,rows,pairs,base,tests):
    starts = [r["seed"] for r in next(iter(rows.values()))]
    n = len(starts)
    require(len(set(starts))==n and 0<=base<len(pairs),"invalid sample")
    groups = {}
    for k,rr in rows.items():
        require([(r["index"],r["seed"],r["priority"]) for r in rr]==
                [(j,s,j%2) for j,s in enumerate(starts)],"misaligned team rows")
        groups[k] = dict(name=NAMES[k],rows=[compact(r) for r in rr],
                         interval=rate(sum(r["enter"] for r in rr),n)["ci95"])
    out = []
    for i,(x,y,metric,name) in enumerate(pairs):
        a,b = rows[x],rows[y]
        gains = sum(u[metric]<v[metric] for u,v in zip(a,b,strict=True))
        loss = sum(u[metric]>v[metric] for u,v in zip(a,b,strict=True))
        effect = (tests[i]["effect"] if tests is not None else contrast([a],[b],(metric,))[metric])
        require(effect["n_seeds"]==n and (gains,loss)==(effect["improved"],effect["regressed"])
                and isclose(effect["change"],(gains-loss)/n,abs_tol=1.e-13),"inconsistent interval")
        d = dict(a=x,b=y,label=name,metric=metric,ci=effect["ci95"],wins=gains,loss=loss)
        if tests is not None:
            t = tests[i]
            require((x,y)==(t["a"],t["b"]) and exact(gains,loss)==t["p"],"different comparison")
            d.update(adjusted=t["adjusted"])
        out.append(d)
    if tests is not None:
        require([d["adjusted"] for d in out]==holm([t["p"] for t in tests]),"wrong comparison family")
    return dict(title=title,text=text,starts=starts,groups=groups,pairs=out,base=base)


def dataset(through):
    rows = {}
    for k in dict.fromkeys(x for p in OLD for x in p[:2]):
        f = load(ACTORS[k][1]/"scores"/(k+".json"))
        require(f["key"]==k and len(f["rows"])==640 and
                f["digest"]==digest({s:v for s,v in f.items() if s!="digest"}),"source scores changed")
        rows[k] = f["rows"]
    data = [block("首轮评测","从 32 组策略中查看四项变化。读过这批结果后，才确定另外两批的问题。",rows,OLD,2,None)]
    if through in ("confirm","choices","encounters","cross","factor"):
        import act_confirm as c
        reg,_ = c.study()
        rows = {k:c.validate(load(c.TARGET/"scores"/(k+".json")),reg,k) for k in c.KEYS3}
        stats = load(c.TARGET/"effects.json")
        require(stats["registry"]==reg["identity"],"unrelated confirmation")
        tests = [stats["pairs"][k] for k in ("boss","early")]
        data.append(block("战斗复验","三组沿用相同选牌、选路和用药权重。比较时只换一种战斗，换之前的开场必须相同。",
                          rows,OLD[2:],0,tests))
    if through in ("choices","encounters","cross","factor"):
        import act_choice as m
        ref,_ = m.study()
        identity,_ = m.deploy(ref)
        d = load(m.file("test"))
        rows = m.validate(d,identity,"test")
        stats = load(m.TARGET/"effects.json")
        require(stats["sources"]["test"]==d["digest"],"unrelated training")
        tests = [stats["pairs"][x+"_"+y] for x,y,_,_ in NEW]
        data.append(block("选路和休息处","战斗网络相同。首领前的路线和整备会改变血量、牌组和遇战情况。",
                          rows,NEW,0,tests))
    if through in ("encounters","cross","factor"):
        import act_encounter as e
        reg,_ = e.study()
        identity,_,_ = e.deploy(reg)
        doc = load(e.TARGET/"test.json")
        rows = e.validate(doc,identity)
        stats = load(e.TARGET/"effects.json")
        require(stats["source"]==doc["digest"] and stats["id"]==identity,"unrelated encounter panel")
        tests = [stats["pairs"][k] for _,_,k,_ in e.PAIRS]
        data[0]["text"] = "首轮从 32 组策略中查看四项变化。此后的实验各用一批新开局。"
        data.append(block("五种遭遇专训","先看总变化，再逐项拆开。每种战斗替换只在对应阶段和敌人可见时起作用。",
                          rows,ENCOUNTERS,0,tests))
        data[-1]["groups"]["joint"]["name"] = "新选路和休息处"
    if through in ("cross","factor"):
        import act_cross as x
        identity,prior,_,_,_ = x.binding()
        d = load(x.TARGET/"test.json")
        rows = x.validate(d,identity,prior)
        extra = load(x.TARGET/"effects.json")
        require(extra["source"]==d["digest"] and extra["id"]==identity,"unrelated menu combinations")
        tests = [extra["pairs"][key] for _,_,key in x.PRIMARY]
        add = block("补充","",rows,CROSS,0,tests)
        target = data[-1]
        require(target["starts"]==add["starts"],"different encounter starts")
        target["text"] = "前四项是原实验，后五项是保留原路线的补充比较。九项共用同一批开局，不能累加分母。"
        target["groups"].update({k:add["groups"][k] for k in x.ARMS})
        target["groups"]["vs-early"]["name"] = "新路线和休息处＋专训"
        for p,q in zip(target["pairs"],extra["original"],strict=True):
            require((p["a"],p["b"])==(q["a"],q["b"]),"mismatched sensitivity analysis")
            p.update(family=4,nine=q["nine"])
        for p,q in zip(add["pairs"],tests,strict=True):
            target["pairs"].append(dict(p,family=5,nine=q["nine"]))
    if through=="factor":
        import act_factor as f
        identity = f.study()[0]
        d = load(f.TARGET/"test.json")
        rows = f.validate(d,identity)
        stats = load(f.TARGET/"effects.json")
        require(stats["source"]==d["digest"] and stats["id"]==identity,"unrelated removal study")
        tests = [stats["pairs"][key] for _,_,key in f.PRIMARY]
        data.append(block("药水和选牌复验","前三项固定战斗、整备、休息处和路线。关闭对应评分后，"
                          "猎手仍可按基础策略喝药、拿牌。最后两项复验整套组合和路线。",rows,FACTOR,0,tests))
        data[-1]["groups"]["rest-combat"]["name"] = "药水与选牌都开＋专训"
        data[-1]["groups"]["vs-early"]["name"] = "两项都开＋专训和新路线"
    require(len({s for d in data for s in d["starts"]})==sum(len(d["starts"]) for d in data),
            "panels must remain disjoint")
    return data


def render(data):
    src = (TOOL/"act_followup.html").read_text(encoding="utf8")
    require(src.count("@@COHORTS@@")==1,"template")
    if len(data)>=3:
        src = src.replace("const initial=data.length>1?1:0;","const initial=data.length-1;")
    if any("nine" in d["pairs"][0] for d in data):
        marker = "本批 '+study.pairs.length+' 项比较做 Holm 校正。';"
        require(src.count(marker)==1,"unrecognized significance caption")
        src = src.replace(marker,"本组 '+(current.family||study.pairs.length)+' 项比较做 Holm 校正。';"
                "\n  if(current.nine!==undefined)$('verdict').textContent+=' 九项一起校正时 p '+"
                "(current.nine<.0001?'小于 0.0001':'= '+Number(current.nine.toPrecision(4)))+'。';")
    blob = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    return src.replace("@@COHORTS@@",blob).encode("utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--through",choices=("first","confirm","choices","encounters","cross","factor"),default="encounters")
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    data = dataset(a.through)
    f = OUT if a.through!="first" else ROOT/".local"/"acts-v2"/"followup-preview.html"
    content = render(data)
    if a.write:
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_bytes(content)
    require(f.read_bytes()==content,"stale paired viewer")
    print("PASS individual starts",[len(g["starts"]) for g in data],"comparisons",sum(len(g["pairs"]) for g in data))
