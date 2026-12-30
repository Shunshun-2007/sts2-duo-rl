"""Read only the new paired-menu panel. Standard library reporting and independent recomputation."""
import argparse
from collections import Counter

from act_base import load,require
from act_choice import (study,deploy,validate,file,FIT,TARGET,SIZES,CONTROL,SCOPES,ARMS,PAIRS,EXTRA)
from act_choice_fit import dot,value
from act_confirm_report import interval,verdict,details
from act_report import show,rate,table,data_file
from act_scores import contrast
from act_stability import exact
from act_robust import holm,BOSSES

NAMES = {"deck-E":"已冻结的战斗和选牌","joined":"再启用已训练的整备",
         "new-route":"再学选路","new-rest":"再学休息处","joint":"两项一起用"}
BINS = ("不足一半","50% 至不足 80%","80% 至未满","满血")
LABELS = {"route":"一次团队路线","rest":"一席休息处"}


def opportunities(data,model):
    ref = data["groups"][CONTROL]["rows"]
    changes = {}
    health = {k:Counter() for k in BINS}
    for k in SCOPES:
        v = data["groups"]["probe-"+k]["rows"]
        log = data["events"][k]
        meta = Counter()
        for a,b,e in zip(ref,v,log,strict=True):
            if e is None:
                continue
            meta["count"] += 1
            meta["first"+str(e["seat"])] += 1
            meta["improved"] += int(b["enter"]>a["enter"])
            meta["regressed"] += int(b["enter"]<a["enter"])
            meta["score_changed"] += int(value(a)!=value(b))
            x = e["x"]
            fit = dot(model["weights"][k],x)
            meta["positive"] += int(fit>0)
            if k=="rest":
                hp = (x[1]*x[0]+1.)/2.
                bucket = BINS[3 if hp>=1 else 2 if hp>=.8 else 1 if hp>=.5 else 0]
                heal,smith = (a,b) if x[0]>0 else (b,a)
                health[bucket].update(count=1,heal=heal["enter"],smith=smith["enter"],
                                      new=int(smith["enter"]>heal["enter"]),
                                      lost=int(smith["enter"]<heal["enter"]),
                                      preferred=int((fit>0)==(x[0]>0)))
        require(meta["count"]==model["n"][k],"opportunity count mismatch")
        changes[k] = meta
    return dict(changes=changes,health=health)


def describe(data):
    out = {}
    for k in ARMS:
        rows = data["groups"][k]["rows"]
        n = len(rows)
        totals = {t:sum(x[t] for x in rows) for t in ("steps","boss","enter","fight2","first2","both2","act3","win")}
        totals.update(n=n,rate=rate(totals["enter"],n),summed=rate(totals["both2"],n),
                      conditional=rate(totals["both2"],totals["enter"]),
                      best=max(x["floor"] for x in rows),mean_floor=sum(x["floor"] for x in rows)/n,
                      camp=[sum(x[j] for x in data["exposure"][k]) for j in range(3)],**details(rows))
        out[k] = totals
    return out


def effects(data):
    rows = {k:v["rows"] for k,v in data["groups"].items()}
    comparisons = {}
    for x,y,s in PAIRS+EXTRA:
        key = x+"_"+y
        delta = contrast([rows[x]],[rows[y]],("enter","boss","both2"))
        p = exact(delta["enter"]["improved"],delta["enter"]["regressed"])
        forks = Counter("same" if not e else e[2] for e in data["events"][key])
        changed = sum(a["trace"]!=b["trace"] for a,b in zip(rows[x],rows[y],strict=True))
        require(changed==sum(forks.values())-forks["same"],"trace audit")
        comparisons[key] = dict(a=x,b=y,scope=s,changed=changed,first=forks,effect=delta["enter"],
                                boss=delta["boss"],early=delta["both2"],p=p)
    primary = [comparisons[x+"_"+y] for x,y,_ in PAIRS]
    for d,q in zip(primary,holm([d["p"] for d in primary]),strict=True):
        d.update(adjusted=q,positive=bool(q<.05 and d["effect"]["change"]>0))
    return comparisons


def analyze(data):
    train,dev,test = (data[k] for k in ("train","dev","test"))
    cost = {}
    for part,d in data.items():
        runs = [r for item in d["groups"].values() for r in item["rows"]]
        secs = sum(t for item in d["groups"].values() for t in item["seconds"])
        steps = sum(r["steps"] for r in runs)
        cost[part] = dict(teams=len(runs),steps=steps,seconds=secs,rate=steps/secs)
    return dict(sources={k:v["digest"] for k,v in data.items()},cost=cost,
                training=opportunities(train,load(FIT)),dev=describe(dev),test=describe(test),pairs=effects(test))


def report(summary):
    t = summary["training"]
    results = summary["test"]
    pairs = summary["pairs"]
    n = SIZES["test"]
    last = results["joint"]
    lines = ["# 把选路与休息处拆开训练，有没有更常过第一幕","",
             f"双静默猎手，标准 A10。每组各从头打完 {n:,} 个相同的新开局。五组都沿用 `deck-E` "
             "的战斗、用药和选牌权重。单步贪心，不搜索，使用一个本机离线宿主。"
             "本页和之前的 640 个开局、2,048 个复验开局分开统计。","",
             f"预先指定的 `joint` 进入第二幕 {interval(last['rate'])}，"
             f"从开局算二幕连胜两战 {interval(last['summed'])}。"
             f"若只看进第二幕的队伍，连胜比例是 {interval(last['conditional'])}。"
             "括号内为比例和 Wilson 95% 区间。","",
             "## 从开局走到了哪","",
             "| 策略 | 训练内容 | 见首领 | 进第二幕 | 过幕率 | 二幕首战胜 | 连赢两战 | 进第三幕 | 通关 | 平均层 | 最远 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in results.items():
        lines.append(f"| {k} | {NAMES[k]} | {r['boss']} | {r['enter']} | {r['enter']/n:.2%} | {r['first2']} | "
                     f"{r['both2']} | {r['act3']} | {r['win']} | {r['mean_floor']:.2f} | {r['best']} |")
    lines += ["","从 `joined` 开始都开启了同一份整备策略。选路和休息处两个新模块各自从这个起点单独加入。"
              "`joint` 在此基础上同时启用两个模块。没有按评测结果挑选或拼接权重。","",
              "## 同一种子的过幕变化","",
              "| 预先登记的比较 | 轨迹改变 | 新增过幕 | 失去过幕 | 变化和 95% 区间，百分点 | 精确 p | Holm 校正 | 判断 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for x,y,_ in PAIRS:
        a = pairs[x+"_"+y]
        d = a["effect"]
        lines.append(f"| {x} → {y} | {a['changed']} | {d['improved']} | {d['regressed']} | {show(d)} | "
                     f"{a['p']:.4g} | {a['adjusted']:.4g} | {verdict(a)} |")
    lines += ["",f"分母均为 {n:,} 个开局。按开局配对重抽 5,000 次给出各项边际区间。"
              "检验只取胜负变化的两种方向，做双侧精确 McNemar 检验，对这四项做 Holm 校正。"
              "下列两项和分层表只作描述，不增加主检验。",""]
    for x,y,_ in EXTRA:
        d = pairs[x+"_"+y]["effect"]
        lines.append(f"- {x} → {y} 新增 {d['improved']} 局过幕，失去 {d['regressed']} 局，"
                     f"净变化 {show(d)} 个百分点。")
    lines += ["","## 失败发生在哪，休息处实际做了什么","",
              "| 策略 | 首领前普通战 | 首领前精英 | 首领前其他 | 首领未过 | 可升级时升级 | 治疗后血量未变 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for k,r in results.items():
        a = r["appearances"]
        avail,used,waste = r["camp"]
        lines.append(f"| {k} | {a['normal']} | {a['elite']} | {a['other']} | {a['boss']} | {used} / {avail} | {waste} |")
    lines += ["","前四列按队局，后两列按首领前休息处的单席提示统计。"
              "选择升级后具体升哪一张，仍由原有菜单策略决定。治疗后生命值未变只描述日志，未折算成额外失败。","",
              "| 首领 | "+" | ".join(ARMS)+" |","|---|"+"---:|"*len(ARMS)]
    for key in sorted({b for r in results.values() for b in r["bosses"]}):
        lines.append(f"| {BOSSES.get(key,key)} | "+" | ".join(
            " / ".join(map(str,r["bosses"].get(key,(0,0)))) for r in results.values())+" |")
    lines += ["","每格为胜场 / 遇到次数。路线、商店和休息处都会改变上桌的队伍、牌组和剩余生命。"
              "各组首领战的开场不一定相同，因此不能从此表推断首领战斗网络变强。","",
              "## 训练时只换一次决定","",
              f"取 {SIZES['train']:,} 个训练开局。每个开局各打一次参照、一次路线干预和一次休息处干预。"
              "没有可改决定时保留同样的整局，拟合时只用实际改动的样本。","",
              "| 改动 | 有效对照 | 回报有变化 | 多过幕 | 少过幕 | 模型倾向改动 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k,a in t["changes"].items():
        lines.append(f"| {LABELS[k]} | {a['count']} | {a['score_changed']} | {a['improved']} | "
                     f"{a['regressed']} | {a['positive']} |")
    lines += ["","以下每对训练样本只改动一个休息处选择。按该席行动前的生命比例分组。"
              "同一模型部署后可以在多个地点改变决定，训练样本上的逐次翻转不能当作整局评测收益。","",
              "| 行动前血量 | 对照数 | 治疗线过幕 | 升级线过幕 | 升级挽回 | 升级失去 | 拟合后倾向升级 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for h,v in t["health"].items():
        lines.append(f"| {h} | {v['count']} | {v['heal']} | {v['smith']} | {v['new']} | {v['lost']} | {v['preferred']} |")
    lines += ["","## 计算量与口径","",
              "| 用途 | 完整队局 | 受理决策 | 采集小时 | 决策每秒 |","|---|---:|---:|---:|---:|"]
    for split,r in summary["cost"].items():
        lines.append(f"| {split} | {r['teams']:,} | {r['steps']:,} | {r['seconds']/3600:.2f} | {r['rate']:.1f} |")
    lines += ["","计时覆盖各批宿主启动与决策采集，不含导出、后处理与复核时间。"
              "每局自然终止。已提交批次内的无效动作、宿主错误、截断和中止均为零。"
              "开发集只检查冻结模型部署，不选权重。各组共用同一批开局，不能将五组相加后计算独立样本量。","",
              "[实验设计和复现](../ACTS-CHOICE.md) · [训练权重](../../models/acts-v2/choices/final.json) · "
              "[新测试集逐局 CSV](teams.csv) · [可复核统计](effects.json) · [原首领和二幕复验](../results-acts-confirm/)",""]
    return "\n".join(lines).encode("utf8")


def export(write=False):
    identity,_ = study()
    ref,_ = deploy(identity)
    data = {k:load(file(k)) for k in SIZES}
    for split in ("dev","test"):
        validate(data[split],ref,split)
    summary = analyze(data)
    groups = {k:v["rows"] for k,v in data["test"]["groups"].items()}
    for name,blob in (("effects.json",data_file(summary)),("teams.csv",table(groups)),
                      ("README.md",report(summary))):
        path = TARGET/name
        if write and not path.exists():
            with path.open("xb") as out:
                out.write(blob)
        require(path.read_bytes()==blob,"stale menu report "+name)
    for a,b,_ in PAIRS:
        p = summary["pairs"][a+"_"+b]
        print("PASS",a,b,p["changed"],show(p["effect"]),p["adjusted"],verdict(p))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    export(p.parse_args().write)
