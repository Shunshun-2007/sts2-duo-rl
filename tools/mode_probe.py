"""Paired out-of-sample transfer of frozen potion policies. Checks only need Python 3.12."""
import argparse
import csv
from functools import lru_cache
import io
import re
from statistics import mean
import uuid

from stock_bundle import ROOT, ROUTE, BUNDLE, verify, require, Path, load, sha, digest, normalized
from stock_spec import (KEYS, RUNS, PARENT, PLAN, QA_SEEDS, QA, label, p, EVID, HERE, make_panel,
                        verify_panel, panel, seeds as stock_panel, atomic, now)
from pick_plan import partition, paired, read_rows, write_rows, check
from rest_compare import seeds as rest_seeds
from stock_scoring import agreement

NAME = "duo-potion-transfer-20261228-01"
N, BATCH = 128, 32
MODES = ("Standard","Dread")
METRICS = ("four","floor","elite","boss","a2","a3","win","use","boss_use","steps")
BITS = ("four","elite","boss","a2","a3","win")
ZERO = ("caps","aborts","abandoned","errors","debug","refused","order","choice_order",
        "unmapped","overflows","unknown")
RESERVED = ROOT/"docs/evidence/potion-transfer-plan.json"
SPEC = dict(name=NAME, seeds=N, batch=BATCH, ascension=10, seats=PLAN["seats"], modes=list(MODES),
            models=list(KEYS), streams=list(RUNS), policy="Frozen single-state greedy@1. One host and one call per decision.",
            primary="Dread: convert minus team, probability of winning at least four fights, averaged across three fixed streams.",
            secondary="Standard replication, Dread minus Standard change in the effect, floor, elite, boss reached, "
                      "Act 2, Act 3, full clears, use and decisions. All seeds included including early deaths.",
            inference="Pair by game seed including modes and replicas. 95% bootstrap over game seeds. "
                      "No correction for secondary comparisons, no model or hyperparameter selection.",
            scope="Follow-up motivated by the earlier Standard study. All seven policies locked first, "
                  "same 128 new seeds in both modes. Evaluation only, no learning or action overrides.")


@lru_cache(None)
def seeds():
    picked = verify_panel(make_panel(NAME,1,1,N))["partitions"]["test"]
    s = set(picked)
    require(len(s)==N and s.isdisjoint((*QA_SEEDS,*map(label,QA),"9CRED1T28A10",*rest_seeds())),
            "nonunique or overlapping QA or REST seed")
    prev = load(p.OLD/"revisit/registration.json")["plan"]
    panels = [partition(),panel(),stock_panel(),p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),
              p.erase_panel(),p.panel(),make_panel(prev["fresh"],1,prev["fresh_n"],1),load(EVID/"panel.json"),
              make_panel("duo-a0-scoped-20261228-01",1,1,192),make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    panels.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require(all(s.isdisjoint(x for part in d["partitions"].values() for x in part) for d in panels),
            "historical seed overlap")
    return tuple(picked)


def design():
    stock, files = verify(check_scores=True)
    models = {PARENT:stock["parent"]}
    for k in KEYS[1:]:
        models[k] = load(BUNDLE/(k+".json"))["final"]["actor"]["model"]
    return dict(schema="stock-transfer/1", spec=SPEC, stock=digest(stock), models=models, files=files,
                seeds=digest(list(seeds())), sources={q.name:normalized(q) for q in (
                    Path(__file__), ROOT/"tools/stock_bundle.py", ROUTE/"rest_compare.py", ROUTE/"pick_plan.py",
                    ROUTE/"venue.py", ROUTE/"shared_duo.py", ROUTE.parent/"a0/metrics0.py")})


def plan(write=False):
    d = design()
    if write and not RESERVED.exists():
        RESERVED.parent.mkdir(exist_ok=True,parents=True)
        atomic(RESERVED,dict(utc=now(),design=d,identity=digest(d)))
    rec = load(RESERVED)
    require(rec["design"]==d and rec["identity"]==digest(d),"different plan, code, model or seed panel")
    return rec


def shape(row, index):
    require(set(row)==set((*METRICS,"seed","index","priority","trace")) and
            all(type(row[k]) is int and row[k]>=0 for k in (*METRICS,"index","priority")) and
            all(row[q] in (0,1) for q in BITS) and row["index"]==index and row["priority"]==index%2
            and row["seed"]==seeds()[index] and re.fullmatch("[a-f0-9]{64}", row["trace"])
            and row["steps"]>=row["floor"]>=1 and row["win"]<=row["a3"]<=row["a2"]<=row["boss"]
            and row["boss_use"]<=row["use"]<=row["steps"] and (not row["boss_use"] or row["boss"]),
            "misplaced or malformed team score")


def score(row, mode, i):
    check(row)
    require(row["result"] in ("win","loss") and row["reason"] in ("WIN","DEATH") and
            (row["result"]=="win")== (row["reason"]=="WIN") and
            row["ascension"]==10 and row["mode"]==mode and row["characters"]==PLAN["seats"] and
            row["split"]=="test" and row["method"]=="greedy" and row["worker"]==0 and
            not any(row[k] for k in ("retry","replica","prefix_actions","age","lane","version")) and
            row["accepted"]==row["steps"]==len(row["moves"])==len(row["latency_us"]), "invalid episode")
    used = row["confirmed_use"]
    require(len({j for j,w in used})==len(used) and all(0<=j<row["steps"] and
            row["moves"][j][1:3]==[w,4] for j,w in used), "invalid consumption receipt")
    b = [f for f in row["fights"] if f["room"]=="Boss"]
    ans = {k:row[k] for k in ("index","seed","priority","trace","steps")}
    ans.update(four=int(row["fights_won"]>=4),floor=row["highest_floor"],elite=int(row["elites_won"]>0),
               boss=int(bool(b)),a2=int(row["highest_act"]>=2),a3=int(row["highest_act"]>=3),
               win=int(row["result"]=="win"),use=len(used),
               boss_use=sum(any(f["step"]<=j<f["end"] for f in b) for j,w in used))
    shape(ans,i)
    return ans


def validate(data, mode, key, identity):
    require(set(data)=={"id","key","mode","native","rows","digest"} and data["id"]==identity and
            (data["key"],data["mode"])==(key,mode) and len(data["rows"])==N and
            len(data["native"])==N//BATCH and data["digest"]==digest({k:v for k,v in data.items() if k!="digest"}),
            "incomplete, misplaced or modified score")
    for i,r in enumerate(data["rows"]):
        shape(r,i)
    for j,c in enumerate(data["native"]):
        group = data["rows"][j*BATCH:(j+1)*BATCH]
        n = sum(r["win"] for r in group)
        require(c==dict(mode=mode,teams=BATCH,wins=n,deaths=BATCH-n,decisions=sum(r["steps"] for r in group),
                        **dict.fromkeys(ZERO,0)), "native counter mismatch")
    return data


def audit_block(folder, mark, mode, key, identity, i):
    from venue import reconcile
    require((mark["mode"],mark["key"],mark["identity"],mark["offset"])==(mode,key,identity,i),
            "stale or mismatched block")
    block = agreement(folder,mark)
    rows = read_rows(block/"games.jsonl.gz")
    require(len(rows)==BATCH and mark["calls"]==sum(r["steps"] for r in rows),"policy call count")
    checks = load(block/"native/counters.json")
    require(checks==[reconcile(block/"native/host-0.log",rows,mode)],"native receipts")
    return checks[0], [score(r,mode,i+j) for j,r in enumerate(rows)]


def run(parent, out, keys, native, lock):
    from stock_cli import actor, prior, runtime, design as local_design, files, fingerprint, sealed
    from stock_actor import perceive, Policy, decode
    from stock_train import Ledger
    from venue import Arenas, RunJob
    from checks import checksum
    runtime()
    d, _ = local_design(parent)
    require(digest(d)==lock["design"]["stock"], "different engine or parent weights")
    policy = actor(parent,d,prior())
    identity = lock["identity"]
    require(len(set(keys))==len(keys)>0 and set(keys)<=set(KEYS), "invalid model list")
    out.mkdir(exist_ok=True,parents=True)
    if not (out/"lock.json").exists():
        atomic(out/"lock.json",lock)
    require(load(out/"lock.json")==lock,"existing study mismatch")
    share = out/"share"
    share.mkdir(exist_ok=True)
    with checksum(native):
        for key in keys:
            extra = None if key==PARENT else decode(load(BUNDLE/(key+".json"))["final"]["actor"])
            pi = policy if extra is None else Policy(policy,extra)
            def fixed():
                require(fingerprint(policy.net)==d["parent"] and
                        (extra is None or fingerprint(extra)==lock["design"]["models"][key]),
                        "changed policy weights")
                sealed(policy.old)
            fixed()
            for mode in MODES:
                folder = out/mode/key
                folder.mkdir(exist_ok=True,parents=True)
                result = dict(id=identity,mode=mode,key=key,rows=[],native=[])
                for i in range(0,N,BATCH):
                    m = folder/f"done-{i:03}.json"
                    if not m.exists():
                        block = folder/f"batch-{i:03}-{uuid.uuid4().hex[:10]}"
                        block.mkdir()
                        jobs = [RunJob(seeds()[j],j,"test","greedy",0) for j in range(i,i+BATCH)]
                        audit = Ledger()
                        before = policy.calls
                        with Arenas(block/"native",1,perceive,mode) as env:
                            trials, speed = env.collect(jobs,lambda qs:[pi([q])[0] for q in qs],
                                                        keep=False,audit=audit)
                        audit.attach(trials)
                        rows = sorted((x.row for x in trials),key=lambda r:r["index"])
                        require(speed["events"]==policy.calls-before,"single-state policy count")
                        write_rows(block/"games.jsonl.gz",rows)
                        mark = dict(dir=block.name,mode=mode,key=key,identity=identity,offset=i,
                                    calls=speed["events"],files=files(block))
                        status,summary = audit_block(folder,mark,mode,key,identity,i)
                        atomic(m,mark)
                        del trials, rows
                    else:
                        status,summary = audit_block(folder,load(m),mode,key,identity,i)
                    result["rows"].extend(summary)
                    result["native"].append(status)
                    print(now()[11:19],key,mode,i+BATCH,"of",N,"actions",status["decisions"],flush=True)
                fixed()
                result["digest"] = digest(result)
                validate(result,mode,key,identity)
                path = share/f"{mode}-{key}.json"
                if not path.exists():
                    atomic(path,result)
                require(load(path)==result,"score drift")


def differences(groups):
    output = {}
    for mode in MODES:
        pool = {arm:[groups[mode][f"{arm}-{r}"]["rows"] for r in RUNS] for arm in ("team","convert")}
        pool[PARENT] = [groups[mode][PARENT]["rows"]]*len(RUNS)
        output[mode] = {a+"~"+b:paired(pool[a],pool[b],METRICS) for a,b in
                        (("team","convert"),(PARENT,"convert"),(PARENT,"team"))}
    def effect(mode):
        reps = []
        for r in RUNS:
            left = groups[mode][f"team-{r}"]["rows"]
            right = groups[mode][f"convert-{r}"]["rows"]
            reps.append([dict(seed=a["seed"],index=a["index"],priority=a["priority"],
                              **{k:b[k]-a[k] for k in METRICS})
                         for a,b in zip(left,right,strict=True)])
        return reps
    output["interaction"] = paired(effect("Standard"),effect("Dread"),METRICS)
    return output


def table(rows):
    txt = io.StringIO(newline="")
    writer = csv.DictWriter(txt,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return txt.getvalue().encode("utf-8")


def render(data, lock):
    require(set(data)=={"lock","groups"} and data["lock"]==lock and set(data["groups"])==set(MODES),
            "result identity or modes")
    rows = []
    content = ["# 标准训练的用药策略能迁移到恐惧 A10 吗？","",
               "这次复验在看过原标准实验后提出。七份模型在评测前锁定，评测期间不学习。两种模式共用 128 个新种子，每个模型在每种模式各跑 128 局。四胜指同一局至少赢下四场战斗。用药次数只统计本席物品栏确认减少的用药动作。","",
               "| 模式 | 模型 | 四胜 | 打赢精英 | 打到首领 | 第二幕 | 第三幕 | 通关 | 平均楼层 | 最高层 | 局均用药 |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        group = data["groups"][mode]
        require(set(group)==set(KEYS),"missing or additional models")
        for key in KEYS:
            seq = validate(group[key],mode,key,lock["identity"])["rows"]
            totals = {k:sum(r[k] for r in seq) for k in METRICS}
            high = max(r["floor"] for r in seq)
            rows.append(dict(mode=mode,model=key,n=N,**totals,highest=high,mean_floor=totals["floor"]/N,
                             mean_use=totals["use"]/N))
            cells = ["标准" if mode=="Standard" else "恐惧",key,*(str(totals[b]) for b in BITS),
                     f'{totals["floor"]/N:.2f}',str(high),f'{totals["use"]/N:.2f}']
            content.append("| "+" | ".join(cells)+" |")
    compare = differences(data["groups"])
    pairs = []
    for m in MODES:
        for name, stats in compare[m].items():
            for k,v in stats.items():
                pairs.append(dict(mode=m,pair=name,metric=k,**v))
    for k,v in compare["interaction"].items():
        pairs.append(dict(mode="interaction",pair="Dread minus Standard effect",metric=k,**v))
    content += ["","## 配对比较","",
                "下面三行比较的是额外奖励本席用药的策略和只按团队成绩训练的策略。先按种子和训练编号配对，再对三个固定训练编号取平均。最后一行是两种模式下收益之差，同一种子一起重采样。区间为 95% 配对自助法区间。","",
                "| 比较 | 四胜率变化，百分点 | 平均楼层变化 | 局均用药变化 |",
                "|---|---:|---:|---:|"]
    for m,title in (("Dread","恐惧"),("Standard","标准"),("interaction","恐惧的变化减去标准的变化")):
        stats = compare[m] if m=="interaction" else compare[m]["team~convert"]
        def show(k,scale=1):
            v = stats[k]
            a,b = v["ci95"]
            return f'{v["change"]*scale:+.2f}（{a*scale:+.2f} 至 {b*scale:+.2f}）'
        content.append(f'| {title} | {show("four",100)} | {show("floor")} | {show("use")} |')
    total = sum(t["steps"] for t in rows)
    content += ["",f"共 {N*len(rows):,} 局，{total:,} 个决策。预先指定的主比较是恐惧模式第四战达标率之差。其他指标只用于探索，未作多重比较校正。区间只刻画换游戏种子的波动。三个训练编号共享一个父模型。","",
                "表中的完整通关数按每个模型在该模式的 128 局单独计数。每个种子在两种模式都保持相同的首动席位。两个模式的后续战斗和路线可能不同。","",
                "[试验计划](../evidence/potion-transfer-plan.json) · [模型汇总](models.csv) · [配对统计](paired.csv) · [逐局数字](evidence.json)",""]
    return {"models.csv":table(rows),"paired.csv":table(pairs),
            "README.md":"\n".join(content).encode("utf-8")}


def report(dest,lock,folders=None):
    if folders is not None:
        require(folders,"provide one or more numeric share directories")
        groups = {m:{} for m in MODES}
        for folder in folders:
            for f in sorted(folder.glob("*.json")):
                require(f.stat().st_size<=2**20,"file too large")
                score = load(f)
                mode,key = score["mode"],score["key"]
                require(mode in MODES and key in KEYS and f.name==f"{mode}-{key}.json"
                        and key not in groups[mode],"unexpected, renamed or duplicate model")
                groups[mode][key] = validate(score,mode,key,lock["identity"])
        data = dict(lock=lock,groups=groups)
        docs = render(data,lock)
        dest.mkdir(exist_ok=True,parents=True)
        require(not any(dest.iterdir()), "choose an empty report directory")
        atomic(dest/"evidence.json",data)
        for f,blob in docs.items():
            (dest/f).write_bytes(blob)
        atomic(dest/"files.json",{f:sha(dest/f) for f in ("evidence.json",*docs)})
    else:
        data = load(dest/"evidence.json")
        docs = render(data,lock)
    require({p.name for p in dest.iterdir()}=={"evidence.json","files.json",*docs} and
            load(dest/"files.json")=={f:sha(dest/f) for f in ("evidence.json",*docs)} and
            all((dest/f).read_bytes().replace(b"\r\n",b"\n")==blob for f,blob in docs.items()),"report mismatch")
    print("PASS",len(KEYS)*N*len(MODES),"teams; all seven models on",N,"matched seeds in each mode.")


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="cmd",required=True)
    sub.add_parser("plan")
    run_p=sub.add_parser("run")
    run_p.add_argument("--parent",type=Path,required=True)
    run_p.add_argument("--out",type=Path,required=True)
    run_p.add_argument("--native",type=Path)
    run_p.add_argument("--models",nargs="+",choices=KEYS,default=KEYS)
    for key in ("report","check"):
        item=sub.add_parser(key)
        item.add_argument("--result",type=Path,required=True)
        if key=="report":
            item.add_argument("--inputs",nargs="+",type=Path,required=True)
    a=parser.parse_args()
    lock=plan(a.cmd=="plan")
    if a.cmd=="plan":
        print(lock["identity"],lock["utc"],"frozen")
    elif a.cmd=="run":
        run(a.parent,a.out,a.models,a.native,lock)
    else:
        report(a.result,lock,getattr(a,"inputs",None))


if __name__=="__main__":
    main()
