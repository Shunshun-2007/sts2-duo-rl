"""Verify the three follow-up two-process deployments against their original test records."""
import argparse
from statistics import median

from act_base import BATCH,ROOT,digest,load,require
from act_seat_panel import keep
import act_choice_twin as choices
import act_encounter_twin as encounters
import act_cross_twin as cross

DEST = ROOT/"docs/results-acts/WORKERS.md"
LABELS = {"joint":("choices","选路和休息处"),"vs-early":("encounter","再练五种遭遇"),
          "rest-combat":("cross","保留原路线，练五种遭遇")}


def metrics(rows,counts,proofs):
    require(len(counts)==2 and len(proofs)*BATCH==len(rows) and
            [x["index"] for x in rows]==list(range(len(rows))) and
            sum(counts)==sum(x["steps"] for x in rows),"incomplete reference")
    latency = []
    for seat in range(2):
        clients = [p["clients"][seat] for p in proofs]
        require(sum(v["calls"] for v in clients)==counts[seat] and all(v["seat"]==seat for v in clients),
                "different seat totals")
        values = [c["latency_ms_p50_p95_p99"] for c in clients]
        latency.append([median(v[k] for v in values) for k in range(3)]+[max(v[1] for v in values)])
    return dict(n=len(rows),calls=counts,latency=latency,
                **{k:sum(r[k] for r in rows) for k in ("boss","enter","both2","win")})


def compare(starts):
    require(list(starts)==list(LABELS) and starts["vs-early"]==starts["rest-combat"] and
            all(len(set(seeds))==len(seeds) for seeds in starts.values()) and
            set(starts["joint"]).isdisjoint(starts["vs-early"]),"wrong cohorts")
    return len(starts["joint"])+len(starts["vs-early"])


def gather():
    stats,starts = {},{}
    for k,module in zip(LABELS,(choices,encounters,cross),strict=True):
        tag,packet,rows,_ = module.binding()
        require(tag["model"]==k and tag["live"] is False and tag["weights"]==digest(packet),
                "unbound weights or online run")
        data = load(ROOT/"docs"/("results-acts-"+LABELS[k][0])/"seats.json")
        counts = (module.verify(data,tag,rows) if k!=cross.MODEL else
                  encounters.verify(data,tag,rows,cross.SCHEMA,cross.MODEL))
        stats[k] = metrics(rows,counts,data["panels"])
        starts[k] = [r["seed"] for r in rows]
        print("PASS",k,len(rows),"complete team traces",counts,"decisions by seat",flush=True)
    return stats,compare(starts)


def report(stats,n):
    plays = sum(v["n"] for v in stats.values())
    calls = sum(sum(v["calls"]) for v in stats.values())
    lines = ["# 两名猎手分开推理，还能打出完全相同的结果吗","",
             f"三份策略共重打 {plays:,} 局，{calls:,} 步。逐局核对的完整轨迹、每席动作数、公开成绩和宿主计数都吻合。"
             f"只涉及原来的 {n:,} 个不同开局。两份带战斗专训的策略复用同一批开局，重打不增加独立胜场或测试样本。","",
             "一个本地离线宿主启动两个策略进程。每个进程加载同一份参数，只接收本席的可见投影、合法候选、"
             "公开阶段及本席药水数量与容量。每次只返回席位、序号和一个动作下标。五种遭遇的匹配在席位进程内完成。"
             "原始帧、种子、参考动作、未来奖励和队友私有信息均不随请求发送。","",
             "| 公开回执 | 配置 | 吻合局数 | 猎手甲决策 | 猎手乙决策 | 见首领 | 过第一幕 | 二幕连赢两战 | 通关 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in stats.items():
        x,y = v["calls"]
        folder,label = LABELS[k]
        lines.append(f"| [{k}](../results-acts-{folder}/seats.json) | {label} | {v['n']}/{v['n']} | "
                     f"{x:,} | {y:,} | {v['boss']} | {v['enter']} | {v['both2']} | {v['win']} |")
    lines += ["","## 每次出牌或选择菜单要多久","",
              f"计时包含观察打包、本机管道往返和参数前向，单位毫秒。每批 {BATCH} 局，先在批内各求一次分位数，"
              "再按批取中位数。最右列为所有批次中最高的 P95。没有连接真实客户端，这些结果不能用来估算互联网延迟。","",
              "| 策略 | 猎手 | 批数 | P50 中位数 | P95 中位数 | P99 中位数 | 最高一批 P95 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for k,v in stats.items():
        for seat,t in zip("甲乙",v["latency"],strict=True):
            lines.append(f"| {k} | {seat} | {v['n']//BATCH} | "+" | ".join(f"{z:.3f}" for z in t)+" |")
    lines += ["","## 核对方法","",
              "使用 `python -B -S tools\\act_seat_report.py` 从公开回执重新核对并生成相同的表。"
              "这一步只需 Python 标准库。复现每步推理需要[独立宿主和公开模型](../ACTS.md#先跑两局自检)。"
              "每次跑一个任务，首次可加 `Until=32` 只检查第一批。","",
              "```powershell"]
    for stage in ("choice","encounter","cross"):
        lines.append(".\\tools\\quiet.ps1 acts Run -Options @{Phase='"+stage+"-twin';Fast=$true}")
    lines += ["```","","[两席协议与边界](../TWIN.md) · [上一轮两份策略的离线复跑](seats/README.md) · "
              "[挑一局逐步复盘](../ACTS-STEPS.md)",""]
    return "\n".join(lines).encode("utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    a = p.parse_args()
    stats,n = gather()
    keep(DEST,report(stats,n),a.write)
    print("PASS deployment consistency on",n,"distinct previous starts")
