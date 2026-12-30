"""Repeat the same 640 locked tests in two separate policy processes. No extra training or test seeds."""
import argparse
import contextlib
import io
import math
import os
from pathlib import Path
from statistics import median
from time import sleep
from types import SimpleNamespace

from act_base import BATCH, SIZES, digest, headroom, load, require
from act_report import TARGET, data_file
from act_audit import ACTORS
from act_twin import binding, check, replay

MODELS = {"ready-both":"prepared", "deck-E":"adapt"}
DEST = TARGET/"seats"
N = SIZES["test"]
SCHEMA = "offline-acts-seat-panel/1"


def reference(key):
    # binding validates the complete published scores against the matching original study.
    tag,packet,anchors,bank = binding(9901,**{MODELS[key]:True})
    scores = load(ACTORS[key][1]/"scores"/(key+".json"))
    rows = scores["rows"]
    require(tag["model"]==scores["key"]==key and tag["live"] is False and scores["id"]==tag["test"]
            and digest(packet)==tag["weights"] and len(rows)==N and N%BATCH==0
            and anchors==[rows[i] for i in tag["indices"]]
            and digest({k:v for k,v in scores.items() if k!="digest"})==scores["digest"],"wrong reference")
    return tag,packet,rows,bank,scores["digest"]


def blocks(tag,rows,limit):
    require(type(limit) is int and 0<limit<=len(rows) and limit%BATCH==0,"expect whole, contiguous batches")
    for i in range(0,limit,BATCH):
        group = rows[i:i+BATCH]
        ids = list(range(i,i+BATCH))
        require([r["index"] for r in group]==ids,"duplicate or omitted reference game")
        yield i//BATCH,dict(tag,indices=ids),group


def checked(proof,tag,rows):
    # Only numerical counters, indices, traces, and the existing frozen binding may leave the PC.
    require(type(proof) is dict and type(proof.get("clients")) is list and
            all(set(c)=={"calls","seat","projection_bytes","latency_ms_p50_p95_p99"}
                and all(type(c[k]) is int for k in ("calls","seat","projection_bytes"))
                and all(type(t) in (float,int) and math.isfinite(t)
                        for t in c["latency_ms_p50_p95_p99"]) for c in proof["clients"])
            and all(type(g["index"]) is int and type(g["seats"]) is list for g in proof["games"]),
            "unexpected worker fields")
    with contextlib.redirect_stdout(io.StringIO()):
        check(proof,tag,rows)
    return proof


def welcome(out):
    # Two torch workers also need start-up headroom. Only wait between complete blocks.
    headroom(out)
    if os.name!="nt":
        return
    import ctypes
    for step in range(901):
        require(not (out/"STOP").exists(),"STOP requested before starting workers")
        buf = (ctypes.c_uint64*8)()
        buf[0] = 64
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)),"RAM check")
        if buf[2]>=1260*1024**2:
            return
        if not step%20:
            print("Waiting for 1260 MiB before loading workers, free",buf[2]//1024**2,"MiB",flush=True)
        sleep(3)
    raise RuntimeError("waiting too long for RAM, resume with the same command")


def read_block(folder,ref,rows):
    found = sorted(folder.glob("twin-*/proof.json"))
    require(len(found)==1,"need one complete worker receipt per block")
    return checked(load(found[0]),ref,rows)


def in_fresh_process(task,*args):
    # The frozen twin runner sets PyTorch inter-op threads once at startup. Reusing
    # that interpreter for the next batch would invoke the one-shot setup twice.
    from multiprocessing import get_context
    child = get_context("spawn").Process(target=task,args=args)
    child.start()
    try:
        child.join()
        require(child.exitcode==0,f"offline replay exited with {child.exitcode}")
    finally:
        if not child.is_alive():
            child.close()


def local(a,tag,packet,rows,bank):
    out = a.out/"seat-panel"/tag["model"]
    proofs = []
    for j,ref,g in blocks(tag,rows,a.until or N):
        folder = out/f"block-{j:03}"
        if a.action=="run" and not any(folder.glob("twin-*/proof.json")):
            welcome(a.out)
            args = SimpleNamespace(parent=a.parent,native=a.native,out=folder)
            in_fresh_process(replay,args,ref,packet,g,bank)
        proof = read_block(folder,ref,g)
        proofs.append(proof)
        print("Verified offline",tag["model"],(j+1)*BATCH,"/",N,
              "steps",sum(x["calls"] for x in proof["clients"]),flush=True)
    return proofs


def verify(doc,tag,rows,source):
    require(set(doc)=={"schema","source","model","blocks"} and doc["schema"]==SCHEMA
            and doc["source"]==source and doc["model"]==tag["model"] and len(rows)==N
            and len(doc["blocks"])==N//BATCH,"incomplete or mismatched replay panel")
    calls = [0,0]
    latency = [[],[]]
    for j,ref,g in blocks(tag,rows,N):
        p = checked(doc["blocks"][j],ref,g)
        for i,c in enumerate(p["clients"]):
            calls[i] += c["calls"]
            latency[i].append(c["latency_ms_p50_p95_p99"][1])
    require(sum(calls)==sum(r["steps"] for r in rows),"incomplete action replay")
    return dict(calls=calls,ms=[(median(v),max(v)) for v in latency],
                boss=sum(x["boss"] for x in rows),enter=sum(x["enter"] for x in rows),
                both=sum(x["both2"] for x in rows))


def keep(path,blob,write):
    if write and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(blob)
    require(path.read_bytes()==blob,"different file or stale replay summary")


def report(allstats):
    lines = ["# 两个独立进程能否复现整局","",
             f"每份权重从标准 A10 双静默猎手的全部 {N} 个相同开局重新开始。"
             "第一条路线同时改选牌和整备，另一条在改选牌后重练第一幕首领和第二幕开头两战。"
             "这是部署一致性测试。各局沿用原留出分母，不能把复跑计作新增胜局。","",
             "一个离线宿主将每次公开观察与合法动作发给相应的席位。两席分别在自己的进程中加载相同参数，"
             "只回复一个动作下标。每局从头走到自然胜负，检查完整轨迹摘要、分席动作数、全部公开分数和宿主计数。"
             "没有启动 Steam 客户端或进行真实联机。","",
             "| 策略 | 一致局数 | 一席决策 | 二席决策 | 见首领 | 过第一幕 | 二幕连胜 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k,s in allstats.items():
        x,y = s["calls"]
        lines.append(f"| [{k}]({k}.json) | {N}/{N} | {x:,} | {y:,} | {s['boss']} | {s['enter']} | {s['both']} |")
    lines += ["","每次按席位从打包本席观察开始计时，包括管道往返和策略前向。"
              f"下表给出 {N//BATCH} 批每批 {BATCH} 局的第 95 百分位耗时，单位毫秒。"
              "这些数值受本机负载影响，不代表网络时延。","",
              "| 策略 | 一席各批中位数 | 一席最慢批 | 二席各批中位数 | 二席最慢批 |",
              "|---|---:|---:|---:|---:|"]
    for k,s in allstats.items():
        lines.append(f"| {k} | "+" | ".join(f"{t:.2f}" for v in s["ms"] for t in v)+" |")
    lines += ["","## 如何复核","",
              "无须安装游戏即可核对公开回执。程序按原注册逐份核对策略权重、测试种子顺序、两席步数和每局摘要。"
              "公开回执能复核跨表一致性，实际每一步的动作仍需本机复跑验证。","",
              "```powershell","python -B -S tools\\act_seat_panel.py verify","```","",
              "在[本机准备完成](../../ACTS.md#先跑两局自检)后可独立复跑。依次执行，每次仅使用一个宿主。"
              "加入 `Until=32` 可只验第一批，再去掉该项会从已核对批次继续。"
              "创建 `.local\\acts-v2\\STOP` 可在下一批前停止。","",
              "```powershell"]
    for k in MODELS:
        lines.append(".\\tools\\quiet.ps1 acts Run -Options @{Phase='seat-panel';Models='"+k+"';Fast=$true}")
    lines += ["```","","[整局消融](../JOURNEY.md) · [所有评测](../README.md) · [双进程说明](../../TWIN.md)",""]
    return "\n".join(lines).encode("utf8")


def main(a):
    require(a.action=="run" or not (a.until or a.model),"publishing and verification require both full panels")
    stats = {}
    for k in ([a.model] if a.model else MODELS):
        tag,packet,rows,bank,source = reference(k)
        path = DEST/(k+".json")
        if a.action=="verify":
            doc = load(path)
        else:
            proof = local(a,tag,packet,rows,bank)
            if a.action=="run":
                continue
            doc = dict(schema=SCHEMA,source=source,model=k,blocks=proof)
        stats[k] = verify(doc,tag,rows,source)
        keep(path,data_file(doc),a.action=="export")
        print("PASS",k,N,"trajectories",stats[k]["calls"],flush=True)
    if stats:
        keep(DEST/"README.md",report(stats),a.action=="export")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","export","verify"))
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--parent",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    a = p.parse_args()
    require(a.action=="verify" or a.out is not None,"need local output directory")
    require(a.action!="run" or a.parent is not None,"need published parent")
    main(a)
