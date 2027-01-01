"""Retrospective description of the *first* changed legal action, never a policy-selection test."""
import argparse
from collections import Counter
import json
from pathlib import Path

import act_selected as s
import act_duel_protocol as p
from act_base import BATCH,agreement,load,read_rows,digest,require,headroom
from act_duel_report import as_text

SCHEMA = "duel-first-different-action/1"
VERB = {1:"结束回合",3:"出牌",4:"使用药水",5:"丢弃药水"}
LABEL = {s.C:"原策略",s.E:"只开精英",s.B:"只开拆分首领",s.A:"原评分合并",s.W:"预选组合",
         "boss":"只开原评分首领","duo":"原评分合并"}


def source(panel,config):
    if panel=="first":
        identity,_,_,_,_,chosen = s.first.design("test")
        doc = load(s.bank.OUT/"test.json")
        groups = p.validate(doc,identity,"test",chosen)
        roots = {k:(Path("test")/k,k,identity) for k in groups}
        return doc,groups,roots,p.SQUARE
    doc,groups = s.verified(panel,config)
    path = Path(s.rel.SUB if panel=="relative" else "")/"test"
    old = config[1]["source"][panel]
    roots = {k:(path/v,v,old) for k,v in s.REUSE[panel].items()}
    roots.update({k:(Path(s.SUB)/panel/k,k,doc["id"]) for k in s.missing(panel)})
    return doc,groups,roots,s.EDGES


def block(home,ref,offset,expected):
    path,key,study = ref
    folder = home/path
    mark = load(folder/f"done-{offset//BATCH:03}.json")
    seeds = [r["team"]["seed"] for r in expected]
    require(len(expected)==BATCH and all(mark[k]==v for k,v in
            dict(id=study,key=key,offset=offset,seeds=digest(seeds),split="test").items()),
            "different local block")
    where = agreement(folder,mark)
    records = read_rows(where/"games.jsonl.gz")
    logs = read_rows(where/"public.jsonl.gz")
    observations = []
    for j,(raw,log,row) in enumerate(zip(records,logs,expected,strict=True)):
        score = s.bank.c.game(raw,offset+j,seeds[j],"test")
        require(log["index"]==offset+j and raw["trace"]==log["trace"] and
                p.summarize(raw,score,log["entries"])==row,"raw game conflicts with the public panel")
        observations.append((raw,log["entries"]))
    return observations


def next_use(raw,log,step,seat):
    """Next use by the seat that played instead. Observe only this same encounter."""
    fight = next(f for f in raw["fights"] if f["step"]<=step<f["end"])
    for i in range(step+1,fight["end"]):
        if tuple(raw["moves"][i][1:3])==(seat,4):
            return next(v[2] for v in log if v[0]==i)
    return -1


def extract(home,doc,groups,roots,edges):
    values = {x+"|"+y:[] for x,y,_ in edges}
    for i in range(0,len(groups[s.C]),BATCH):
        headroom(home)
        data = {k:block(home,path,i,groups[k][i:i+BATCH]) for k,path in roots.items()}
        for x,y,room in edges:
            edge = x+"|"+y
            for j,((a,left),(b,right)) in enumerate(zip(data[x],data[y],strict=True)):
                here = p.fork(a,b,left,right,room)
                require(here==doc["edges"][edge][i+j],"first changed action conflicts with the public panel")
                item = None
                if here is not None:
                    step = here[0]
                    turn, = [v[2] for v in left if v[0]==step]
                    u,v = a["moves"][step][2],b["moves"][step][2]
                    use = None
                    if 4 in (u,v):
                        game,log = (b,right) if u==4 else (a,left)
                        use = next_use(game,log,step,here[1])
                    item = [u,v,turn,a["moves"][step][-1],use]
                values[edge].append(item)
    return dict(parent=doc["digest"],forks=values)


def tally(doc,groups,edges,record):
    require(set(record)=={"parent","forks"} and record["parent"]==doc["digest"] and
            set(record["forks"])=={x+"|"+y for x,y,_ in edges},"different action ledger")
    results = {}
    for x,y,room in edges:
        edge = x+"|"+y
        stats = Counter()
        stages = {}
        def add(k,u,v,a,b):
            row = stages.setdefault(k,Counter())
            row.update(n=1,old=int(p.won(u)),new=int(p.won(v)),before=a["team"]["enter"],
                       after=b["team"]["enter"],fast0=int(p.fast(u)),fast1=int(p.fast(v)))
        for a,b,delta,info in zip(groups[x],groups[y],doc["edges"][edge],record["forks"][edge],strict=True):
            pair = p.matched(a,b,room)
            require((delta is None)==(info is None),"missing or unexpected choice")
            if pair is None:
                require(not delta,"decision with no encounter")
                continue
            u,v = pair
            stats["seen"]+=1
            if delta is None:
                require(a==b,"unmarked change")
                stats["same"]+=1
                continue
            step,seat,trigger,anchor = delta
            require(type(info) is list and len(info)==5 and all(type(i) is int for i in info[:4]),"action schema")
            l,r,turn,n,use = info
            require(l in VERB and r in VERB and 3 in (l,r) and n>=2 and turn>=0 and trigger==room and
                    all(any(f["anchor"]==anchor and f["step"]<=step<f["end"] and turn<=f["turns"]
                            for f in side[room]) for side in (a,b)),"impossible changed action")
            if 4 in (l,r):
                side = b if l==4 else a
                f = next(f for f in side[room] if f["anchor"]==anchor)
                require(type(use) is int and (use==-1 or (turn<=use<=f["turns"] and f["uses"]>0)),
                        "inconsistent later potion use")
            else:
                require(use is None,"unexpected later potion label")
            if step>=u["end"]:
                require(room=="Elite" and u==v,"unexpected later battle")
                stats["later"]+=1
                continue
            require(u["step"]<=step<v["end"],"fork outside compared fight")
            stats.update(changed=1,seat0=int(seat==0),first=int(turn==1),within2=int(1<=turn<=2),
                         opening=int(turn==0),two=int(n==2),options=n)
            add((l,r),u,v,a,b)
            if 4 in (l,r):
                stages[l,r].update(same=int(use==turn),later=int(use>turn),never=int(use==-1))
        require(stats["same"]+stats["later"]+stats["changed"]==stats["seen"] and
                sum(r["n"] for r in stages.values())==stats["changed"],"lost action")
        results[edge] = stats,stages
    elites = [record["forks"][x+"|"+y] for x,y,room in edges if room=="Elite"]
    require(len(elites)==2 and elites[0]==elites[1],"an earlier decision depends on a later module")
    return results


def render(all_results,edges,first):
    lines = ["# 两种策略第一次选了不同的动作","",
             "双静默猎手，标准 A10。每项只打开或改变一个战斗模块。"
             "只比较同开场的第一场精英或第一幕首领，找到整局第一次出手不同的位置。"
             "后面首次出现差异的精英战另计。每个开局在每项对照里最多贡献一次。","",
             "这是查看首批结果后的描述性分析。分组依据是策略本身的行为，后续还有其他选择变化。"
             "这些数字不能证明某一张牌或某一瓶药水造成了胜负。未做新的显著性检验。","",
             "[整局过幕和局部胜率](README.md) · [精简动作记录](actions.json) · [核对代码](../../tools/act_selected_actions.py)","",
             "两侧都出牌时，合法选项下标不同。可能换了牌、目标或牌的实例，摘要不进一步区分。"
             "结束回合只指当前猎手。分组表中的过幕指这批开局最后进入第二幕的局数。",""]
    for x,y,room in edges:
        if room=="Elite" and x!=s.C:
            continue
        key = x+"|"+y
        stats = Counter()
        groups = {}
        for src in all_results:
            a,b = src[key]
            stats.update(a)
            for name,total in b.items():
                groups.setdefault(name,Counter()).update(total)
        require(stats["seen"] and stats["changed"],"empty matched-turn analysis")
        name = "精英" if room=="Elite" else "首领"
        n = stats["changed"]
        plays = groups.get((3,3),{}).get("n",0)
        later = f"{stats['later']:,} 个在后续精英战第一次分歧，" if stats["later"] else ""
        opening = f"第 0 回合另有 {stats['opening']:,} 次。" if stats["opening"] else ""
        lines += [f"## {name}战，{LABEL[x]} → {LABEL[y]}","",
                  f"{stats['seen']:,} 个相同开场中，{n:,} 个在这一战第一次分歧，"
                  f"{later}{stats['same']:,} 个全局相同。"
                  f"本战首次分歧中有 {plays:,} 次（{plays/n:.2%}）仍选择出牌，只是具体候选不同。","",
                  f"首次分歧出现在第 1 回合的有 {stats['first']:,} 次，第 1 至 2 回合共 {stats['within2']:,} 次。"
                  f"{opening}由猎手甲作出选择 {stats['seat0']:,} 次，"
                  f"猎手乙 {n-stats['seat0']:,} 次。平均有 {stats['options']/n:.2f} 个候选，"
                  f"只有两个候选的有 {stats['two']:,} 次。",""]
        boss = room=="Boss"
        lines += ["| 原动作 → 新动作 | 开局数 | 当场胜局 | "+("12 回合内胜 | " if boss else "")+"过幕 |",
                  "|---|---:|---:|"+("---:|" if boss else "")+"---:|"]
        for (l,r),v in sorted(groups.items(),key=lambda z:(-z[1]["n"],z[0])):
            verb = "出牌 → 换出牌选项" if l==r else VERB[l]+" → "+VERB[r]
            fast = f"{v['fast0']} → {v['fast1']} | " if boss else ""
            lines.append(f"| {verb} | {v['n']} | {v['old']} → {v['new']} | {fast}{v['before']} → {v['after']} |")
        lines.append("")
        for l,r in ((4,3),(3,4)):
            if (l,r) not in groups:
                continue
            h = groups[l,r]
            require(h["same"]+h["later"]+h["never"]==h["n"],"lost medication timing")
            side = "右" if l==4 else "左"
            lines += [f"**{VERB[l]} → {VERB[r]}** 这 {h['n']} 局里，只看{side}侧选择先出牌的那名猎手。"
                      f"此人随后在同回合用药 {h['same']} 局，在之后的回合才用药 {h['later']} 局，"
                      f"当场再也没用药 {h['never']} 局。",""]
    lines += ["用药统计只追踪分歧以后、同一场战斗、同一个席位的下一次使用药水，不区分是哪瓶药。"
              "期间可能有队友出手，战斗结束也会阻止继续用药。","",
              "精英对照只展示一组。首领战在第一次精英之后才出现，所以开启首领模块不会改变精英战的首次分歧。"
              "这里每项对照的开局数都取自"+("首批正式试验。" if first else "两批正式试验，不新增独立开局。"),"",
              "本机导出时重读每个批次文件的摘要、完整动作、原始战斗记录与公开回合。"
              "仅用仓库公开文件复算可核对开局、首次分歧、合法字段范围与汇总。要确认每组确切动作类型需具备本机记录。"]
    return as_text(lines)


def verify(first=False,local=None,write=False):
    folder = (s.bank if first else s).OUT
    where = folder/"actions.json"
    panels = ("first",) if first else tuple(s.REUSE)
    config = None if first else s.freeze()
    require(not write or local is not None,"supply the inspected run to produce action evidence")
    if local is None:
        public = load(where)
        require(set(public)=={"schema","panels","digest"} and
                public.pop("digest")==digest(public) and public["schema"]==SCHEMA and
                set(public["panels"])==set(panels),"invalid verb file")
    else:
        public = dict(schema=SCHEMA,panels={})
    summaries = []
    for panel in panels:
        doc,groups,refs,edges = source(panel,config)
        if local is not None:
            public["panels"][panel] = extract(local/s.bank.LOCAL,doc,groups,refs,edges)
        trace = public["panels"][panel]
        summaries.append(tally(doc,groups,edges,trace))
        del doc,groups
    public["digest"] = digest(public)
    data = (json.dumps(public,separators=(",",":"),sort_keys=True)+"\n").encode()
    for path,b in ((where,data),(folder/"actions.md",render(summaries,edges,first))):
        if write and not path.exists():
            with path.open("xb") as handle:
                handle.write(b)
        if path==where and local is not None and not write:
            existing = load(path)
            require(existing.pop("digest")==digest(existing),"wrong action digest")
            for panel in panels:
                require(existing["panels"][panel]["forks"]==public["panels"][panel]["forks"],
                        "different action sequences")
        else:
            require(path.read_bytes().replace(b"\r\n",b"\n")==b,"different action report")
    print("PASS first changed action types",panels,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",action="store_true")
    parser.add_argument("--local",type=Path,help="Local acts-v2 folder for a full raw check")
    parser.add_argument("--write",action="store_true")
    a = parser.parse_args()
    verify(a.first,a.local,a.write)
