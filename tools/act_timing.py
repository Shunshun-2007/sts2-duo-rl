"""Recompute interrupted focus campaign timing from individual, accepted training receipts."""
import argparse
from math import isfinite
from pathlib import Path
from statistics import median
from act_base import ROOT,load,require
from act_report import data_file
from act_focus import DEST,N,indices

RECORD = ROOT/"docs/evidence/acts-focus-timing.json"
DOC = ROOT/"docs/ACTS-TIMING.md"


def read_receipts(folder,d):
    items = []
    for t,(line,proof) in enumerate(zip(d["curve"],d["proof"],strict=True)):
        mark = load(folder/f"done-{t:03}.json")
        require(mark["study"]==d["study"] and mark["parent"]==d["parent"] and mark["epoch"]==t
                and mark["line"]==line and mark["after"]==proof[2],"timing record not from accepted update")
        items.append([t+1,proof[2],mark["seconds"]])
    return items


def summarize(items,d):
    require(len(items)==len(d["curve"])==len(d["proof"])==N,"missing timings")
    rows = []
    for t,(item,line,proof) in enumerate(zip(items,d["curve"],d["proof"],strict=True)):
        i,h,seconds = item
        require(i==t+1 and h==proof[2] and line["epoch"]==t and line["indices"]==indices(t)
                and isfinite(seconds) and seconds>0,"wrong epoch or duration")
        steps = line["games"]["steps"]
        require(proof[1]["decisions"]==steps>0,"native decision count")
        rows.append((i,steps,seconds,steps/seconds))
    require(abs(sum(r[2] for r in rows)-d["seconds"])<1.e-6 and
            sum(r[1] for r in rows)==d["totals"]["steps"],"unmatched total")
    return rows


def table(rows):
    sec = sum(r[2] for r in rows)
    steps = sum(r[1] for r in rows)
    slow = max(rows,key=lambda r:r[2])
    text = ["# 单独续训选牌的计时与恢复","",
            "双静默猎手，标准 A10，一台离线宿主，每轮 8 个新开局，各打 1 局固定对照和 3 局选牌采样。"
            "计时覆盖宿主启动、采样、核对、参数更新和写入本轮记录。每步按宿主确认的单席决策计算，"
            "包含固定对照及无需选牌的步骤。","",
            f"- {N} 轮合计 {steps:,} 步。每轮用时中位数为 {median(r[2] for r in rows):.1f} 秒，"
            f"每轮速度中位数为 {median(r[3] for r in rows):.1f} 步/秒。",
            f"- 完整批次共计 {sec/60:.1f} 分钟，合计速度 {steps/sec:.1f} 步/秒。"
            f"耗时最长的是第 {slow[0]} 轮，共 {slow[2]/60:.1f} 分钟。计时包含长时间停顿，不能据此推算持续训练的吞吐量。",
            "- 第 50 轮首次运行中断，未写入完成标记。从第 49 轮的完整状态恢复后，"
            "同一组开局只计成功完成的那次。未完成的尝试和两次启动之间的间隔没有计入上面的分钟数。","",
            "每轮的时长与训练结束状态摘要绑定。复核时会校验轮数、开局索引、决策数和计时合计。"
            "标准库只能查记录是否一致，无法独立测量当时的实际耗时。","",
            "[逐轮计时](evidence/acts-focus-timing.json) · [训练参数和回执](../models/acts-v2/focus.json) · "
            "[训练流程](ACTS.md)","","| 轮 | 受理决策 | 秒 | 步/秒 |","|---:|---:|---:|---:|"]
    text += [f"| {i} | {steps:,} | {s:.2f} | {rate:.2f} |" for i,steps,s,rate in rows]
    return ("\n".join(text)+"\n").encode("utf-8")


def run(out=None):
    d = load(DEST)
    items = read_receipts(out/"focus/learn",d) if out else load(RECORD)
    rows = summarize(items,d)
    for f,data in ((RECORD,data_file(items)),(DOC,table(rows))):
        if out and not f.exists():
            f.write_bytes(data)
        require(f.read_bytes()==data,"changed timing report")
    print("PASS accepted focus wall times",N,"rounds")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=Path)
    run(p.parse_args().export)
