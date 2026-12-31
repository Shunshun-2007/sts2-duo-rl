"""Count complete jobs and unique evaluation starts across the published Standard A10 cohorts."""
import argparse
from csv import DictReader
from math import isclose,isfinite

from act_audit import FOLDERS
from act_base import ROOT,require,digest,load
from act_cost import total
from act_cross import ARMS as ADDITIONAL
from act_report import data_file
from act_seat_panel import keep

OUT = ROOT/"docs/results-acts"
SIZES = {"main":640,"confirm":2048,"choices":1024,"encounter":1536,"cross":1536,"factor":2048}
TITLE = {"main":"首批和续训","confirm":"首领与二幕复验","choices":"选路与休息处",
         "encounter":"五种遭遇","cross":"补充四组","factor":"药水与选牌复验"}


def costs(d,*,prefix=0):
    n,v,t = (d[k] for k in ("teams","steps","seconds"))
    require(type(v) is type(n) is int and v>=n>0 and isfinite(t) and t>0 and
            0<=prefix<=v and isclose(v/t,d.get("rate",v/t)),"incorrect workload")
    return dict(teams=n,steps=v,prefix=prefix,seconds=t)


def count(path,policies,seen,starts,n):
    expected = set(policies)
    require(expected and expected.isdisjoint(seen),"duplicate assignment")
    repeats = steps = 0
    registered = set()
    with path.open("r",encoding="utf-8-sig",newline="") as fp:
        for row in DictReader(fp):
            k,i,s = row["policy"],int(row["index"]),row["seed"]
            require(0<=i<n and int(row["priority"])==i%2 and starts.setdefault(i,s)==s
                    and (k,i) not in registered,"wrong index, seat or seed")
            registered.add((k,i))
            signature = digest(row)
            if k not in expected:
                require(seen.get(k,{}).get(i)==signature,"unmatched copy of a reference run")
                repeats += 1
                continue
            require(int(row["steps"])>0,"incomplete game")
            seen.setdefault(k,{})[i] = signature
            steps += int(row["steps"])
    require(all(len(seen.get(k,{}))==n for k in expected) and len(set(starts.values()))==n,
            "missing policy or repeated opening")
    return steps,repeats


def collect():
    old = load(OUT/"cost.json")
    base = total(old["training"])
    train = {"main":costs(base,prefix=base["prefix"])}
    tests,used,seen,starts = {},set(),{},{}
    for key,n in SIZES.items():
        if key!="cross":
            seen,starts = {},{}
        if key=="main":
            files = [(d/"teams.csv",keys) for _,keys,d in FOLDERS]
            item = costs(total(old["test"]))
        else:
            folder = OUT.with_name(OUT.name+"-"+key)
            doc = load(folder/"effects.json")
            groups = doc["test"] if key=="choices" else doc["groups"]
            keys = list(ADDITIONAL) if key=="cross" else list(groups)
            files = [(folder/"teams.csv",keys)]
            if key=="confirm":
                item = costs(dict(teams=n*len(keys),steps=sum(t["steps"] for t in groups.values()),
                                  seconds=sum(doc["seconds"].values())))
            elif key in ("choices","encounter"):
                if key=="choices":
                    train[key] = costs(doc["cost"]["train"])
                else:
                    extra = doc["training"].values()
                    train[key] = costs(doc["cost"]["training"],prefix=sum(r["replayed"] for r in extra))
                    require(train[key]["steps"]==sum(r["steps"] for r in extra),"specialist total")
                item = costs(doc["cost"]["test"])
            else:
                item = costs(doc["cost"])
            require(sum(groups[k]["steps"] for k in keys)==item["steps"] and
                    all(groups[k].get("n",groups[k].get("teams"))==n for k in keys),"incorrect subtotal")
        steps,repeats = 0,0
        for path,keys in files:
            a,b = count(path,keys,seen,starts,n)
            steps += a
            repeats += b
        arms = sum(len(keys) for _,keys in files)
        require((arms*n,steps)==(item["teams"],item["steps"]),"different score and cost totals")
        if key!="cross":
            require(used.isdisjoint(starts.values()),"independent test sets overlap")
            used.update(starts.values())
        else:
            require(repeats==3*n and used.issuperset(starts.values()),"incorrect supplemental reuse")
        tests[key] = dict(item,n=n,arms=arms,added=0 if key=="cross" else n,copies=repeats)
    return dict(training=train,test=tests,different_starts=len(used))

def report(d):
    train,test = d["training"],d["test"]
    a,b = total(train),total(test)
    lines = ["# 双静默猎手到底打了多少局","",
             f"标准 A10，训练和采集共 {a['teams']:,} 次完整队局，宿主受理 {a['steps']:,} 步。"
             f"正式评测另打 {b['teams']:,} 局、{b['steps']:,} 步，涉及 {d['different_starts']:,} 个不同开局。"
             "同一个种子可供多份策略对比。各批各算通过率，不用总局数估计胜率。","",
             "## 训练与开局采集","",
             "| 阶段 | 队局 | 受理步数 | 其中复放前缀 | 批次合计小时 | 步/秒 |",
             "|---|---:|---:|---:|---:|---:|"]
    def speed(v):
        return f"{v['seconds']/3600:.2f} | {v['steps']/v['seconds']:.1f} |"
    for k,v in [*train.items(),("total",a)]:
        lines.append(f"| {TITLE.get(k,'合计')} | {v['teams']:,} | {v['steps']:,} | {v['prefix']:,} | "+speed(v))
    lines += ["","同一个训练开场会反复采样。复放前缀为沿旧动作走回专训战斗的步骤。其余还包括采集、固定对照和专训结束后的行动，"
              "只有符合各阶段要求的部分用于更新。只统计修复后的宿主，未追溯父模型和两份独立评分器此前的训练。","",
              "## 正式评测只计实际重打的组","",
              "| 评测 | 本批开局 | 新增开局 | 实跑组数 | 队局 | 受理步数 | 批次合计小时 | 步/秒 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in test.items():
        link = "COST.md" if k=="main" else f"../results-acts-{k}/"
        lines.append(f"| [{TITLE[k]}]({link}) | {v['n']:,} | {v['added']:,} | {v['arms']} | "
                     f"{v['teams']:,} | {v['steps']:,} | "+speed(v))
    lines += [f"| 合计 | — | {b['added']:,} | — | {b['teams']:,} | {b['steps']:,} | "+speed(b),"",
              f"公开成绩表里另有 {b['copies']:,} 行复用的参照结果。核对同一策略、同一开局的全部列后排除这些重复行。"
              "补充四组和五种遭遇共用 1,536 个开局。两批各有 2,048 局的复验使用完全不同的开局。"
              "开发集、自检、两席分进程核对和逐步复盘均未加入表内。","",
              "## 如何看待时间","",
              "步数按宿主接受的单席动作计。计时取各阶段完成批次的回执，计算总步数除以总秒数。"
              "准备环境、批次间等待、另行拟合、复核和发布耗时不在表内。"
              "批内遇到的长停顿原样保留，包括[单练选牌](../ACTS-TIMING.md)、[专训](../ACTS-ENCOUNTER.md)和"
              "[消融](../ACTS-FACTOR.md)。不能直接照抄这些数字预估另一台机器的运行时间。","",
              "本机工作时可只用 [低负载入口](../ACTS.md#先跑两局自检) 完成一批。"
              "例如药水与选牌复验设置 `Until=32` 时会在同一批 32 个开局上顺序运行六组，共 192 局。"
              "只想看一局时可[挑出一个开局](../ACTS-STEPS.md)。","",
              "运行 `python -B -S tools\\act_accounting.py` 即可从逐局 CSV、阶段统计和[原始分项](cost.json)"
              "重新核算[完整计数](accounting.json)，无需游戏。",""]
    return "\n".join(lines).encode("utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    d = collect()
    keep(OUT/"accounting.json",data_file(d),args.write)
    keep(OUT/"BUDGET.md",report(d),args.write)
    print("PASS train",total(d["training"]),"test",total(d["test"]),"distinct starts",d["different_starts"])
