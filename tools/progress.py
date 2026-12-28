"""Read committed progress only. No game, network, checkpoint deserialization or writes."""
from pathlib import Path
from collections import defaultdict
import json
import argparse
import re
import math

ROOT = Path(__file__).resolve().parents[1]


def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def check(condition):
    if not condition:
        raise ValueError("incomplete or inconsistent marker")


def config(out):
    if (out/"study.json").is_file():
        spec = read(out/"study.json")["design"]
        if spec.get("spec",{}).get("name")=="duo-cross-rest-20261228-v1":
            return "rest",spec["spec"]
        if spec["schema"]=="duo-conversion/1":
            return "stock",spec["spec"]
        check(spec["schema"]=="paired-card-credit/1")
        return "picks",spec["plan"]
    return "A10",read(ROOT/"training/sts2-duo/route/plan_duo.json")


def item(source, task, model, done, total, steps, seconds, state):
    check(isinstance(done,int) and isinstance(total,int) and 0<=done<=total and
          isinstance(steps,int) and steps>=0 and math.isfinite(seconds) and seconds>=0)
    return dict(source=source, task=task, model=model, committed=done, target=total, decisions=steps,
                seconds=round(seconds,1), decisions_s=round(steps/seconds,1) if seconds else None,
                remaining_min=round((total-done)*seconds/done/60,1) if done and seconds and done<total else None,
                state=state)


def add_segment(history, marker, start, stop):
    """Record one-based training batch ranges with the same simulator count."""
    workers = marker["workers"]
    if isinstance(workers,dict):
        check(set(workers) in ({"Standard"},{"Dread"},{"Standard","Dread"}))
        check(all(type(n) is int and n > 0 for n in workers.values()))
        workers = sum(workers.values())
    check(type(workers) is int and workers > 0 and stop > start and marker["seconds"] > 0)
    if not history or history[-1]["workers"] != workers:
        history.append(dict(first=start+1, last=stop, workers=workers, seconds=0.))
    part = history[-1]
    part["last"] = stop
    part["seconds"] += marker["seconds"]


def train(folder,kind,spec):
    key = folder.name
    if kind=="A10":
        name,rep = key.split("-")
        check(int(rep) in spec["replicas"])
        panel,extra = spec["arms"][name]
        c = {**spec["batch_config"],**spec["panels"][panel],**extra}
        n = c["teams"]
        prefix = "completed"
    else:
        c = spec
        n = c["teams"] if kind=="stock" else c["lanes"]*c["seeds"]
        prefix = "done"
    goal = c["epochs"]*n
    last = done = steps = seconds = 0
    segments = []
    for stamp in sorted(folder.glob(prefix+"-*.json")):
        check(stamp.name==f"{prefix}-{last:03}.json")
        m = read(stamp)
        check(m["key"]==key and m["seconds"]>0)
        add_segment(segments,m,last,last+c["block"])
        last += c["block"]
        done = n*last
        if kind=="A10":
            check(m["totals"]["epoch"]==last and m["totals"]["teams"]==done)
            steps = m["totals"]["steps"]+m["totals"]["retry_steps"]
        else:
            check(sum(v["teams"] for v in m["native"])==n*c["block"])
            steps += sum(v["decisions"] for v in m["native"])
        seconds += m["seconds"]
    final = folder/"final.json"
    state = "已提交部分批次" if done else "待首次提交"
    if done==goal:
        state = "已写最终权重" if final.is_file() else "待写最终权重"
    elif final.is_file():
        check(not done and read(final)["key"]==key)
        state = "仅有导入权重"
    row = item(kind,"train",key,done,goal,steps,seconds,state)
    row["worker_history"] = segments
    if done < goal and len(segments) > 1:
        recent = segments[-1]
        seconds_per_batch = recent["seconds"]/(recent["last"]-recent["first"]+1)
        row["remaining_min"] = round((c["epochs"]-last)*seconds_per_batch/60,1)
    return row


def eval_main(folder,spec):
    model,mode,split = folder.name,folder.parent.name,folder.parent.parent.name
    check(mode in ("Standard","Dread") and split in ("dev","test"))
    parts = defaultdict(list)
    pattern = re.compile(re.escape(f"{model}-{mode}-{split}-")+r"(\d+)-of-(\d+)-(\d+)\.ok")
    for f in sorted(folder.glob("*.ok")):
        match = pattern.fullmatch(f.name)
        check(match)
        part,n,i = map(int,match.groups())
        check(0<=part<n<=spec[split]//2)
        parts[part,n].append((i,f))
    for (part,n),group in sorted(parts.items()):
        target = sum((j//2)%n==part for j in range(spec[split]))
        done = steps = seconds = 0
        for i,f in sorted(group):
            speed = read(f)["speed"]
            check(i==done and speed["episodes"]==min(32,target-i))
            done += speed["episodes"]
            steps += speed["events"]
            seconds += speed["wall_s"]
        tag = f"{model}-{mode}-{split}-{part:02}-of-{n:02}"
        state = "已写分片" if (folder/(tag+".json")).is_file() and done==target else "已提交部分批次"
        if done==target and n==1 and (folder/"scores.json").is_file():
            state = "已写评分"
        yield item("A10",f"{split}/{mode}/{part+1}of{n}",model,done,target,steps,seconds,state)


def eval_extra(folder,kind,spec):
    split = folder.parent.name
    check(split in ("dev","test"))
    done = steps = seconds = 0
    for f in sorted(folder.glob("done-*.json")):
        check(f.name==f"done-{done:03}.json")
        m = read(f)
        rate = m["rate" if kind=="stock" else "speed"]
        check(m["key"]==folder.name and m["split"]==split and rate["episodes"]==32)
        done += rate["episodes"]
        steps += rate["events"]
        seconds += rate["wall_s"]
    return item(kind,split,folder.name,done,spec[split],steps,seconds,
                "已提交全部批次" if done==spec[split] else "待首次提交" if not done else "已提交部分批次")


def crossover(out,spec):
    for cell in spec["cells"]:
        done = steps = 0
        for f in sorted((out/cell).glob("done-*.json")):
            m = read(f)
            check(f.name==f"done-{done:03}.json" and m["cell"]==cell and
                  sum(s["teams"] for s in m["native"])==spec["chunk"] and
                  m["events"]==sum(m["calls"].values())==sum(s["decisions"] for s in m["native"]))
            done += spec["chunk"]
            steps += m["events"]
        state = "已提交全部批次" if done==spec["n"] else "待首次提交" if not done else "已提交部分批次"
        yield item("rest","diagnostic",cell,done,spec["n"],steps,0,state)


def snapshot(out):
    if not out.is_dir():
        raise FileNotFoundError("找不到指定的本机输出目录")
    kind,spec = config(out)
    if kind=="rest":
        return list(crossover(out,spec))
    def folders(pattern):
        return sorted(f for f in out.glob(pattern) if f.is_dir() and
                      re.fullmatch(r"(?:[a-z0-9]+-\d{4}|prior)",f.name))
    items = [train(f,kind,spec) for f in folders("train/*")]
    if kind=="A10":
        for f in folders("eval/*/*/*"):
            items.extend(eval_main(f,spec))
    else:
        items.extend(eval_extra(f,kind,spec) for f in folders("eval/*/*"))
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path,nargs="?",default=ROOT/".local/pair")
    p.add_argument("--json",action="store_true")
    a = p.parse_args()
    try:
        rows = snapshot(a.out)
    except (KeyError,ValueError,TypeError,OSError) as e:
        p.error(f"目录或已提交的进度记录无法解析，先核对路径并运行相应的审计命令。{type(e).__name__}")
    if a.json:
        print(json.dumps(rows,ensure_ascii=False,indent=2))
        return
    print("只读快照。按已完整写入的批次计数，不检查正在运行的进程。")
    print("项目    阶段                 模型               队局进度       决策数      步/秒   余分钟  状态")
    for r in rows:
        count = "-" if r["state"]=="仅有导入权重" else f"{r['committed']}/{r['target']}"
        rate = r["decisions_s"] or "-"
        eta = r["remaining_min"] if r["remaining_min"] is not None else "-"
        print(f"{r['source']:<7} {r['task']:<20} {r['model']:<17} {count:<12} {r['decisions']:>8}  "
              f"{rate:>8}  {eta:>7}  {r['state']}")
    if not rows:
        print("尚无训练目录或已提交的评测记录。")
    for r in rows:
        parts = r.get("worker_history", [])
        if len(parts) > 1:
            changes = "，".join(f"第 {s['first']}–{s['last']} 批用 {s['workers']} 个" for s in parts)
            print(f"模拟器数量有变化　{r['model']}　{changes}。")
    print("训练速度含更新与额外重试，预计剩余时间按最近一段相同并发数的均速估计。评测按采样时长计算。正式结果以审计和评分为准。")


if __name__=="__main__":
    main()
