"""Independent numerical report for the frozen REST prompt crossover. Standard library only."""
from pick_plan import (Path, QA, QA_SEEDS, p, EVID, HERE, BASE, make_panel, verify_panel, partition,
                       panel, stock_seeds, paired, require, load, digest, dump, sha, label, mean, now,
                       normalized, verify_ema, contract, atomic, verify_native, agreement, check, read_rows)
from functools import lru_cache
from itertools import product
from pick_report import table
import argparse
import re

MODELS={"A":"full-9101","B":"full-9102"}
CELLS=tuple("".join(x) for x in product("AB",repeat=2))
SPEC=dict(name="duo-cross-rest-20261228-v1",n=192,chunk=32,seats=["SILENT","SILENT"],
          mode="Standard",ascension=10,models=MODELS,cells=list(CELLS),
          design="First letter is the parent. Second letter supplies logits only on REST menus "
                 "offering both HEAL and MEND. One policy call and one local argmax. No override "
                 "of the chosen action, no training. Both unchanged parent controls included.",
          contrast="A donor minus B donor. Average within game seed across the two frozen parents.",
          target="Mean highest floor on all 192 games. Natural wins, act changes, at least four wins, "
                 "elite, immediate team HP and first eligible menu changes reported separately. "
                 "Compare HP vectors after both seats at first eligible floor and submitted "
                 "action indices outside these menus among games with a changed choice. "
                 "Post-hoc hypothesis from A10 dev; held-out campaign results are not used.",
          missing="Include teams which never reach an eligible prompt and check unchanged trajectories. "
                  "Do not infer a general preference between actions or evaluate a new policy on this panel.")
METRICS=("floor","win","a2","a3","four","elite","boss","steps","heals","mends","own_delta","peer_delta",
         "total_delta","first_delta","other","offered")


@lru_cache(None)
def seeds():
    v=verify_panel(make_panel(SPEC["name"],1,1,SPEC["n"]))
    group=v["partitions"]["test"]
    cold=set(group)
    require(len(cold)==SPEC["n"] and cold.isdisjoint((*QA_SEEDS,*map(label,QA),"9CRED1T28A10")), "QA overlap")
    prev=load(p.OLD/"revisit/registration.json")["plan"]
    panels=[partition(),panel(),stock_seeds(),p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),
            p.erase_panel(),p.panel(),make_panel(prev["fresh"],1,prev["fresh_n"],1),load(EVID/"panel.json"),
            make_panel("duo-a0-scoped-20261228-01",1,1,192),make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)]
    panels.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require(all(cold.isdisjoint(x for part in d["partitions"].values() for x in part) for d in panels),
            "historical seed overlap")
    return group


def design(parent):
    campaign,_,host=contract()
    ids={k:verify_ema(parent/"train"/key,key,campaign)["model"] for k,key in MODELS.items()}
    scripts=("rest_compare.py","rest_probe.py","stock_scoring.py","pick_plan.py","pick_report.py")
    return dict(spec=SPEC,campaign=campaign,models=ids,host=digest(host["contract"]),seeds=digest(seeds()),
                scripts={k:normalized(BASE/k) for k in scripts})


def eligible(m):
    return (m["kind"]=="REST" and all(f"CHOOSE_OPTION/REST_OPTION/{s}" in m["options"] for s in ("HEAL","MEND")))


def compact(r,qa=False):
    check(r)
    require(r["mode"]=="Standard" and r["ascension"]==10 and r["characters"]==SPEC["seats"] and
            r["method"]=="greedy" and r["split"]=="diagnostic" and not r["retry"] and not r["prefix_actions"] and
            r["seed"]==(QA_SEEDS if qa else seeds())[r["index"]] and r["priority"]==r["index"]%2 and r["result"] in ("win","loss"),
            "unexpected job")
    obs=r["paired_rest"]
    choices=[m for m in r["menu"] if eligible(m)]
    require(len(obs)==len(choices),"missed prompt")
    for item,m in zip(obs,choices,strict=True):
        seat=item["seat"]
        require(item["step"]==m["step"] and seat==m["seat"] and item["move"]==m["move"] and
                item["prefix"]==digest([r["moves"][:m["step"]],seat,m["options"]]) and
                item["before"][seat]==m["hp"] and item["after"][seat]==m["after_hp"],"rest receipt")
    def gain(x,i):
        seat=x["seat"]^i
        return x["after"][seat]-x["before"][seat]
    own=sum(gain(x,0) for x in obs)
    peer=sum(gain(x,1) for x in obs)
    a,b=(sum(x["move"]=="CHOOSE_OPTION/REST_OPTION/"+key for x in obs) for key in ("HEAL","MEND"))
    first=obs[0] if obs else None
    masked={x["step"] for x in obs}
    first_pair=(len(obs)>1 and obs[0]["seat"]!=obs[1]["seat"] and
                all(choices[0][k]==choices[1][k] for k in ("act","floor")))
    return dict(index=r["index"],seed=r["seed"],priority=r["priority"],trace=r["trace"],steps=r["steps"],
        common=digest([None if i in masked else x for i,x in enumerate(r["moves"])]),
        both=list(obs[1]["after"]) if first_pair else None,
        floor=r["highest_floor"],win=int(r["result"]=="win"),a2=int(r["highest_act"]>=2),a3=int(r["highest_act"]>=3),
        four=int(r["fights_won"]>=4),elite=int(r["elites_won"]>0),boss=int(any(b["room"]=="Boss" for b in r["fights"])),
        heals=a,mends=b,other=len(obs)-a-b,offered=len(obs),own_delta=own,peer_delta=peer,total_delta=own+peer,
        first_delta=(gain(first,0)+gain(first,1) if first else 0),prefix=first["prefix"] if first else None)


def evidence(root,identity,cell):
    seq=[]
    folder=root/cell
    for i in range(0,SPEC["n"],SPEC["chunk"]):
        m=load(folder/f"done-{i:03}.json")
        require(m["identity"]==identity and m["cell"]==cell,"wrong registration")
        d=agreement(folder,m)
        rows=read_rows(d/"games.jsonl.gz")
        verify_native(d,rows,m["native"])
        require([r["index"] for r in rows]==list(range(i,i+SPEC["chunk"])) and
                m["events"]==sum(r["steps"] for r in rows)==sum(m["calls"].values()),"fragment coverage")
        require(sum(len(r["paired_rest"]) for r in rows)==m["gated"],"wrong dispatch count")
        if cell[0]!=cell[1]:
            require(m["calls"].get(cell[1],0)==m["gated"],"donor queried off scope")
        seq.extend(rows)
    return seq


def differences(a,b):
    require(a["initial"]==b["initial"] and a["seed"]==b["seed"],"different reset")
    first=next((i for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),None)
    if first is None:
        require(a["trace"]==b["trace"],"unexplained divergence")
        return -1
    left,right=(next(x for x in r["paired_rest"] if x["step"]==first) for r in (a,b))
    require(left["prefix"]==right["prefix"] and left["before"]==right["before"] and
            left["seat"]==right["seat"] and left["move"]!=right["move"], "off-scope first change")
    return first


def create(root,design):
    ids=digest(design)
    data=dict(design=design,identity=ids,rows={},changed={})
    for base in MODELS:
        a,b=[evidence(root,ids,base+d) for d in MODELS]
        data["rows"][base+"A"]=list(map(compact,a))
        data["rows"][base+"B"]=list(map(compact,b))
        data["changed"][base]=[differences(x,y) for x,y in zip(a,b,strict=True)]
        del a,b
    return data


def derive(data):
    d=data["design"]
    require(digest(d)==data["identity"] and d["spec"]==SPEC and d["seeds"]==digest(seeds()) and
            set(data["rows"])==set(CELLS) and set(data["changed"])==set(MODELS), "design mismatch")
    cells=[]
    scores=data["rows"]
    for key in CELLS:
        rows=scores[key]
        require([r["seed"] for r in rows]==seeds() and all(r["index"]==i and r["priority"]==i%2 and
                all(type(r[k]) is int for k in METRICS) and r["steps"]>=r["floor"]>0 and
                r["heals"]+r["mends"]+r["other"]==r["offered"] and
                r["own_delta"]+r["peer_delta"]==r["total_delta"] and
                all(r[k] in (0,1) for k in ("win","a2","a3","four","elite","boss")) and
                all(r[k]>=0 for k in ("heals","mends","other","offered")) and
                ((r["prefix"] is None and r["offered"]==0) or
                 (r["offered"]>0 and re.fullmatch("[0-9a-f]{64}",r["prefix"]))) and
                (r["both"] is None or (r["offered"]>=2 and len(r["both"])==2 and
                 all(type(x) is int and x>=0 for x in r["both"]))) and
                r["win"]<=r["a3"]<=r["a2"] and
                all(re.fullmatch("[0-9a-f]{64}",r[k]) for k in ("trace","common"))
                for i,r in enumerate(rows)),"malformed receipt")
        cells.append(dict(cell=key,n=len(rows),eligible=sum(r["offered"]>0 for r in rows),
                   best=max(r["floor"] for r in rows),floor=mean(r["floor"] for r in rows),
                   **{k:sum(r[k] for r in rows) for k in METRICS if k!="floor"}))
    comparisons=[]
    for k in ("A","B","AB"):
        if k in MODELS:
            for x,y,j in zip(scores[k+"A"],scores[k+"B"],data["changed"][k],strict=True):
                require(x["prefix"]==y["prefix"] and (j==-1)==(x["trace"]==y["trace"]) and
                        (j!=-1 or x==y) and
                        (j==-1 or (0<=j<min(x["steps"],y["steps"]) and x["offered"] and y["offered"])),
                        "changed before first eligible prompt")
        results=paired([scores[z+"B"] for z in k],[scores[z+"A"] for z in k],METRICS)
        comparisons.extend(dict(base=k,metric=m,before=v["base"],after=v["treatment"],change=v["change"],
                      low=v["ci95"][0],high=v["ci95"][1]) for m,v in results.items())
    return cells,comparisons


def render(data):
    rows,pairs=derive(data)
    doc=["# 两套冻结策略互换休息处决策","",
         "标准 A10 双静默猎手。主实验开发集中观察到两份整局模型的休息处选择不同，随后登记了本次独立诊断。使用 192 个全新种子，每个种子在四种配置下各打一局。","",
         "A 代表 `full-9101`，B 代表 `full-9102`。第一位是全局策略，第二位是在同一休息处界面同时提供自我休息和帮助队友时负责该次选择的策略。每次只执行其中一个网络。所有合法候选均保留，未强制选任何特定动作。","",
         "[配对结果](paired.csv) · [汇总](cells.csv) · [逐局记录和登记信息](evidence.json)","",
         "| 配置 | 遇到可替换界面的局数 | 自我休息 | 帮助队友 | 其他选择 | 均层 | 最远 | 四胜局 | 精英胜局 | 进二幕 | 通关 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        doc.append("| {cell} | {eligible} | {heals} | {mends} | {other} | {floor:.2f} | {best} | {four} | {elite} | {a2} | {win} |".format(**r))
    doc.extend(["","四种配置共用 192 个种子。三列选择计数按动作累计，两名角色的连续选择算作两次动作。改变原策略的两个配置只用于诊断。","",
                "## 把休息处决策从 B 换为 A","","主要指标是所有种子的平均最高楼层。表内为 A 减 B，含 95% 配对区间。两个全局策略等权时，先在同一种子内平均两个差值，再按种子重采样 5,000 次。率差以百分点计。","",
                "| 全局策略 | 平均楼层 | 四胜率 | 精英胜局率 | 进二幕率 | 该界面全部动作后的团队生命净增量 |",
                "|---|---:|---:|---:|---:|---:|"])
    for base in ("A","B","AB"):
        cells=[]
        for metric in ("floor","four","elite","a2","total_delta"):
            x=next(r for r in pairs if r["base"]==base and r["metric"]==metric)
            z,l,h=[x[k]*(100 if metric in ("four","elite","a2") else 1) for k in ("change","low","high")]
            cells.append(f"{z:+.2f} [{l:+.2f}, {h:+.2f}]")
        doc.append("| "+("两者等权" if base=="AB" else base)+" | "+" | ".join(cells)+" |")
    a,b=[sum(i>=0 for i in data["changed"][k]) for k in MODELS]
    doc.extend(["",f"全局策略 A 和 B 各有 {a} 和 {b} 局因替换产生动作分歧。首次分歧都发生在预设的休息处提示。没有进入此提示的队局仍计入分母，并核对轨迹保持一致。","",
                "## 选择产生分歧后发生了什么","","| 全局策略 | 动作分歧局 | 首次两席选完后生命相同 | 其余动作编号全部相同 | 最远楼层不同 | 过幕情况不同 |",
                "|---|---:|---:|---:|---:|---:|"])
    for base in MODELS:
        changed=[(x,y) for x,y,i in zip(data["rows"][base+"A"],data["rows"][base+"B"],
                         data["changed"][base],strict=True) if i>=0]
        both=[(x,y) for x,y in changed if x["both"] is not None and y["both"] is not None]
        hp=sum(x["both"]==y["both"] for x,y in both)
        same=sum(x["common"]==y["common"] for x,y in changed)
        floor=sum(x["floor"]!=y["floor"] for x,y in changed)
        acts=sum(any(x[k]!=y[k] for k in ("a2","a3","win")) for x,y in changed)
        doc.append(f"| {base} | {len(changed)} | {hp}/{len(both)} | {same} | {floor} | {acts} |")
    doc.extend(["","生命相同一列仅比较首次符合条件的楼层上，两份策略都让两席依次作出该选择的队局。对比第二席操作后的两个人各自的生命值。其余动作列把全部符合条件的提示替换为同一占位符，再比较完整动作序列的编号、席位、动作类型、调度和候选数。编号一致无法保证每帧都一致。","",
                "生命变化只统计上述界面动作被原生宿主接受前后两席生命之和的变化，按全体队局计算均值。不同选择还可能影响后续路线和遭遇，无法把最终结果完全归因于某次治疗。结论仅涉及这两份固定模型。"])
    return {"README.md":"\n".join(doc)+"\n","cells.csv":table(rows),"paired.csv":table(pairs)}


def verify(folder):
    contents=render(load(folder/"evidence.json"))
    require(load(folder/"files.json")=={k:sha(folder/k) for k in (*contents,"evidence.json")} and
            all((folder/k).read_bytes()==text.encode() for k,text in contents.items()),"portable tables changed")
    print("PASS crossover receipt and paired intervals. Re-run with raw logs to verify the first divergence.")


def save(root,design,folder):
    data=create(root,design)
    content=render(data)
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/"evidence.json",data)
    for k,text in content.items():
        (folder/k).write_text(text,encoding="utf-8",newline="\n")
    dump(folder/"files.json",{k:sha(folder/k) for k in (*content,"evidence.json")})
    print(content["cells.csv"])
    verify(folder)


if __name__=="__main__":
    p0=argparse.ArgumentParser()
    p0.add_argument("--verify",type=Path,required=True)
    verify(p0.parse_args().verify)
