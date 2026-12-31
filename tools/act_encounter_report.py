"""Portable analysis of the five fixed specialist deployments on one independent test panel."""
import argparse
from collections import Counter
from statistics import mean,median

from act_base import load,require
from act_confirm_report import interval,details,verdict
from act_report import data_file,rate,table,show
from act_scores import contrast
from act_robust import BOSSES,holm
from act_stability import exact
from act_encounter import study,deploy,validate,TIERS,PAIRS,CUES,N,TARGET,PUBLIC,EPOCHS,GROUP,LANES

LABELS = {"deck-E":"已复验的战斗和选牌","joint":"再加整备、选路与休息处",
          "vs-elite":"再练两种精英","vs-boss":"再练两种首领","vs-early":"再练二幕地道虫"}
CUE_NAMES = dict(PHROG_PARASITE="异蛙寄生虫",PHANTASMAL_GARDENER="花园幽灵鳗",
                 KIN_PRIEST="同族神官",LAGAVULIN_MATRIARCH="乐加维林族母",TUNNELER="地道虫")
GOALS = {"enter":"进入第二幕","both2":"进二幕且连赢两战"}


def revisits(updates):
    """Compare first and last pre-update samples of each training prefix, with equal weight per start."""
    history = {}
    for batch in updates:
        seen = {}
        for g in batch["games"]:
            i,lane = g[:2]
            require(lane==len(seen.setdefault(i,[])) and g[7] in (0,1),"unmatched training lanes")
            seen[i].append(g[7])
        for i,v in seen.items():
            require(len(v)==LANES,"part of an opening omitted")
            history.setdefault(i,[]).append(sum(v))
    pairs = [(v[0],v[-1]) for v in history.values() if len(v)>=2]
    return dict(starts=len(pairs),games=len(pairs)*LANES,
                first=sum(a for a,b in pairs),last=sum(b for a,b in pairs),
                more=sum(b>a for a,b in pairs),less=sum(b<a for a,b in pairs),
                equal=sum(b==a for a,b in pairs))


def timing(measurements):
    """Account for every timed batch. A median is useful when a machine was unavailable mid-run."""
    require(measurements and all(t>0 and n>0 for t,n in measurements),"invalid workload")
    longest = max(t for t,n in measurements)
    typical = median(t for t,n in measurements)
    return dict(blocks=len(measurements),slowest_seconds=longest,median_seconds=typical,
                median_rate=median(n/t for t,n in measurements))


def training():
    stats = {}
    for k in CUES:
        d = load(PUBLIC/(k+".json"))
        batches = d["blocks"]
        updates = [u for b in batches for u in b["updates"]]
        trials = [g for u in updates for g in u["games"]]
        def total(i):
            return sum(g[i] for g in trials)
        require(len(trials)==EPOCHS*GROUP*LANES and total(5)>0 and total(6)>0,"untrained seat")
        stats[k] = dict(starts=len(d["bank"]),coverage=len({g[0] for g in trials}),games=len(trials),
                        seconds=sum(b["seconds"] for b in batches),steps=total(3),replayed=total(4),
                        seats=[total(5),total(6)],wins=total(7),entered=total(8),both=total(9),
                        missing=total(11),gradients=sum(u["ppo"]["updates"] for u in updates),
                        max_error=max(u["ppo"]["max_error"] for u in updates),revisited=revisits(updates),
                        batches=[[b["seconds"],b["native"]["decisions"]] for b in batches])
    return stats


def describe(rows):
    n = len(rows)
    a = {k:sum(r[k] for r in rows) for k in ("boss","enter","first2","both2","act3","win","steps","uses","picks")}
    a.update(n=n,rate=rate(a["enter"],n),boss_rate=rate(a["enter"],a["boss"]),
             early_rate=rate(a["both2"],n),conditional=rate(a["both2"],a["enter"]),
             best=max(x["floor"] for x in rows),mean=mean(x["floor"] for x in rows),**details(rows))
    return a


def local_effect(a,b,matches,stage,metric):
    # Hold the first target opening fixed. No conditioning on success or on an action change.
    out = {}
    for key,(phase,_) in CUES.items():
        if phase!=stage:
            continue
        v = [(x,y,u,z) for x,y,(u,z) in zip(a,b,matches,strict=True) if u and u[0]==key]
        stats = Counter(n=len(v))
        stats.update(dict.fromkeys(("changed","wonA","wonB","gain","loss","endA","endB","second"),0))
        for x,y,opening,z in v:
            r,t = opening[-2:]
            stats.update(changed=int(bool(z)),wonA=r[0],wonB=t[0],gain=int(t[0]>r[0]),loss=int(t[0]<r[0]),
                         endA=x[metric],endB=y[metric],second=int(opening[3]==2))
        out[key] = dict(stats)
    return out


def analyze(doc,rows):
    pairs = {}
    local = {}
    for x,y,stage,metric in PAIRS:
        a,b = rows[x],rows[y]
        main = contrast([a],[b],(metric,))[metric]
        changed = sum(r["trace"]!=s["trace"] for r,s in zip(a,b,strict=True))
        pairs[stage] = dict(a=x,b=y,metric=metric,changed=changed,effect=main,
                            p=exact(main["improved"],main["regressed"]))
        if stage!="total":
            result = local_effect(a,b,doc["matches"][stage],stage,metric)
            require(changed==sum(d["changed"] for d in result.values()) and
                    sum(d["endB"]-d["endA"] for d in result.values())==main["improved"]-main["regressed"],
                    "unexplained change outside eligible openings")
            local.update(result)
    for pair,q in zip(pairs.values(),holm([x["p"] for x in pairs.values()]),strict=True):
        pair.update(adjusted=q,positive=bool(q<.05 and pair["effect"]["change"]>0))
    training_cost = training()
    costs = {}
    for label,items in (("training",training_cost),("test",doc["groups"])):
        values = list(items.values())
        if label=="training":
            measured = [pair for d in values for pair in d["batches"]]
            seconds = sum(x["seconds"] for x in values)
            steps = sum(x["steps"] for x in values)
            teams = sum(x["games"] for x in values)
        else:
            measured = [(t,n["decisions"]) for d in values for t,n in zip(d["seconds"],d["native"],strict=True)]
            seconds = sum(sum(x["seconds"]) for x in values)
            steps = sum(u["steps"] for x in values for u in x["rows"])
            teams = sum(len(x["rows"]) for x in values)
        require(sum(n for t,n in measured)==steps,"missing batch step count")
        costs[label] = dict(seconds=seconds,teams=teams,steps=steps,rate=steps/seconds,**timing(measured))
    return dict(id=doc["id"],source=doc["digest"],cost=costs,training=training_cost,pairs=pairs,duels=local,
                groups={k:describe(rows[k]) for k in TIERS})


def report(d):
    groups,pairs = d["groups"],d["pairs"]
    last = groups["vs-early"]
    x = pairs["total"]
    lines = ["# 五种遭遇专训能否让双猎手更常通过第一幕","",
             f"标准 A10，两名静默猎手。每组从头打完相同的 {N:,} 个新开局。"
             "五种敌人来自上一批独立复验的错题统计。训练只用选路实验的训练集，"
             "新测试与此前各批互不重叠。所有组均使用两席共享权重，无搜索，每步一次前向。","",
             f"预先指定的全组合 `vs-early` 进入第二幕 {interval(last['rate'])}。"
             f"相对 `deck-E` 的变化是 {show(x['effect'])} 个百分点，{verdict(x)}。"
             "这项合计包含菜单和战斗两类改动。","",
             f"全组合从开局算，进入第二幕并连赢前两场的比例为 {interval(last['early_rate'])}。"
             f"已进入第二幕的队伍中，连赢两场的比例为 {interval(last['conditional'])}。"
             "三处比例括号内均为 Wilson 95% 区间。","",
             "## 从开局到自然胜负","",
             "| 策略 | 累计改动 | 见首领 | 进入二幕 | 过幕率 | 二幕首战胜 | 连赢两场 | 三幕 | 通关 | 平均层 | 最远 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in groups.items():
        lines.append(f"| {k} | {LABELS[k]} | {v['boss']} | {v['enter']} | {v['enter']/N:.2%} | {v['first2']} | "
                     f"{v['both2']} | {v['act3']} | {v['win']} | {v['mean']:.2f} | {v['best']} |")
    lines += ["","## 事先指定的四项配对比较","",
              "| 改动 | 目标 | 动作改变的队局 | 新增 | 失去 | 净变化和 95% 区间，百分点 | 双侧 p | 校正 p | 判断 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for v in pairs.values():
        u = v["effect"]
        lines.append(f"| {v['a']} → {v['b']} | {GOALS[v['metric']]} | {v['changed']} | {u['improved']} | "
                     f"{u['regressed']} | {show(u)} | {v['p']:.4g} | {v['adjusted']:.4g} | {verdict(v)} |")
    lines += ["",f"四项分母都为 {N:,}。新增与失去都按同一开局的胜负方向计算。"
              "区间来自按开局配对重抽 5,000 次，各项单独计算。采用精确 McNemar 检验，"
              "对四项做 Holm 校正。当校正 p 小于 0.05 且变化为正，才标记为有正向证据。"
              "第二幕项保留完全相同的第一幕和二幕开场，不能提高过幕率。","",
              "## 打赢眼前这场，能否把收益带到后面","",
              "| 首次匹配的敌人 | 同开场 | 动作改变 | 当场胜利，改前 → 改后 | 新增 / 失去当场胜利 | 目标达成，改前 → 改后 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k,v in d["duels"].items():
        lines.append(f"| {CUE_NAMES[k]} | {v['n']} | {v['changed']} | {v['wonA']} → {v['wonB']} | "
                     f"{v['gain']} / {v['loss']} | {v['endA']} → {v['endB']} |")
    lines += ["","同开场要求该场之前的动作和观测摘要匹配，席位顺序与合法选项一致。"
              "每个比较按首先遇到的目标类型归组。若一局先后遇到两种目标精英，最后一列也会受第二场影响。"
              "精英和首领的后续目标是进入第二幕，地道虫的后续目标是进入第二幕并连胜开头两战。"
              f"有 {d['duels']['TUNNELER']['second']} 局首次遇到地道虫时是二幕第二战。分项只作描述。","",
              "## 失败位置与首领胜负",""]
    for k in ("deck-E","joint","vs-early"):
        v = groups[k]
        p = Counter(v["appearances"])
        lines += [f"- `{k}` 在见首领前止于普通战 {p['normal']} 局、精英战 {p['elite']} 局、其他原因 {p['other']} 局。"
                  f"到过首领但未进二幕 {p['boss']} 局。已进二幕但未连胜前两战 {v['enter']-v['both2']} 局。"]
    lines += ["","| 首领 | 新精英策略 | 再换首领策略 |","|---|---:|---:|"]
    for k in sorted(groups["vs-elite"]["bosses"]):
        a,n = groups["vs-elite"]["bosses"][k]
        b,m = groups["vs-boss"]["bosses"][k]
        require(n==m,"changed boss appearances")
        lines.append(f"| {BOSSES.get(k,k)} | {a} / {n} | {b} / {n} |")
    lines += ["","## 同一训练开场再次遇到时，能打赢几次","",
              "对至少出现两次的训练开场，各取第一次和最后一次更新前的三条团队采样。"
              "开场相同，后续采样随机数不同。每个开场权重相同，避免不同敌人和不同开场的比例变化干扰比较。"
              "模型在重复遇到这些局面，训练胜率不能代替上面的独立贪心评测。","",
              "| 敌人 | 可比较开场 | 初次当场胜 | 末次当场胜 | 赢得更多 / 不变 / 更少的开场 |",
              "|---|---:|---:|---:|---:|"]
    for k,v in d["training"].items():
        r = v["revisited"]
        lines.append(f"| {CUE_NAMES[k]} | {r['starts']} | {r['first']} / {r['games']} | "
                     f"{r['last']} / {r['games']} | {r['more']} / {r['equal']} / {r['less']} |")
    lines += ["","## 训练和复核","",
              "| 敌人 | 不同训练开场 | 共训练队局 | 一席采样 | 二席采样 | 重放步数 | 梯度步 | 敌方生命不全的帧 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in d["training"].items():
        a,b = v["seats"]
        lines.append(f"| {CUE_NAMES[k]} | {v['coverage']} / {v['starts']} | {v['games']} | {a:,} | {b:,} | "
                     f"{v['replayed']:,} | {v['gradients']} | {v['missing']} |")
    lines += ["","重放步数属于环境实际执行的动作，"
              "不计入策略更新。训练耗时含写入与更新，测试耗时取模拟器批次的运行时间，均不含另跑的复核。",""]
    for k,label in (("training","训练"),("test","测试")):
        v = d["cost"][k]
        lines += [f"- {label}共 {v['teams']:,} 队局、{v['steps']:,} 步，{v['seconds']/3600:.2f} 小时，"
                  f"总步数除以总时长为每秒 {v['rate']:.1f} 步。共 {v['blocks']} 批，批次速度中位数为每秒 "
                  f"{v['median_rate']:.1f} 步。耗时中位数 {v['median_seconds']:.1f} 秒，"
                  f"最慢一批耗时 {v['slowest_seconds']:.1f} 秒。"]
        if v["slowest_seconds"]>v["median_seconds"]*10:
            lines += [f"  这次{label}有单批耗时超过中位数十倍的长间隔。总时长完整计入等待时间，"
                      "没有剔除这批开局或修改原始记录。"]
    lines += ["","只重复了开局，未重复训练随机流。结果只反映这组冻结参数在离线宿主中的表现。"
              "没有连接两台真实游戏客户端。","",
              "[训练流程与复现](../ACTS-ENCOUNTER.md) · [逐队成绩](teams.csv) · [可复算摘要](effects.json)",""]
    return "\n".join(lines).encode("utf8")


def export(write=False):
    reg,_ = study()
    ref,_,_ = deploy(reg)
    doc = load(TARGET/"test.json")
    rows = validate(doc,ref)
    d = analyze(doc,rows)
    for name,data in (("README.md",report(d)),("effects.json",data_file(d)),("teams.csv",table(rows))):
        path = TARGET/name
        if write and not path.exists():
            with path.open("xb") as out:
                out.write(data)
        require(path.read_bytes()==data,"stale specialist report "+name)
    for v in d["pairs"].values():
        print("PASS",v["a"],v["b"],show(v["effect"]),v["adjusted"],verdict(v))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    export(p.parse_args().write)
