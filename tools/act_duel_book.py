"""Local Chinese inspection pages with matched first changes and per-action pre/post scores."""
from html import escape
import uuid

import act_duel_bank as d
import act_duel_eval as ev
import act_duel_protocol as p
from act_base import MODE,require,headroom,atomic,digest
from act_followup_steps import annotate,reader,LABEL
from act_replay import episode
from act_story import segment_titles
import act_relative as rel

NAMES = {d.PARENT:"原策略","elite":"只改精英","boss":"只改首领","duo":"两项合并"}
NAMES.update({rel.ABS:"全原评分",rel.ELITE:"精英拆分",rel.BOSS:"首领拆分",rel.BOTH:"全拆分"})
NAMES.update({"split-boss":"只开首领（拆分评分）","selected":"预选组合"})
ROOM = {"Elite":"精英","Boss":"首领"}


def cases(groups,relative=None,*,ablation=False):
    """Illustrations, never used for selection. Include regressions as well as successes."""
    seen = set()
    result = []
    old,elite,boss,selected = ((rel.ABS,rel.ELITE,rel.BOSS,relative) if relative is not None
                               else (d.PARENT,"elite","boss","duo"))
    no_elite = no_boss = old
    if ablation:
        import act_selected as s
        require(relative is None and set(groups)==set(s.ARMS),"expected the selected ablation")
        no_elite,no_boss = s.B,s.E
        elite = boss = selected = s.W
    def take(title,room,left,right,judge):
        choices = []
        for i,(a,b) in enumerate(zip(groups[left],groups[right],strict=True)):
            if i in seen:
                continue
            x,y = a,b
            if room:
                pair = p.matched(a,b,room)
                if pair is None:
                    continue
                x,y = pair
            value = judge(x,y)
            if value is not None:
                choices.append((value,-i))
        if choices:
            _,idx = max(choices)
            seen.add(-idx)
            result.append((-idx,left,right,title))
    farthest = max(v["team"]["floor"] for v in groups[selected])
    take("合并策略走得最远的开局之一",None,d.PARENT,selected,
         lambda a,b:b["team"]["battles"] if b["team"]["floor"]==farthest else None)
    take("精英战从团灭打到无人倒地","Elite",no_elite,elite,
         lambda a,b:b["left"] if a["status"]=="loss" and p.won(b) and not b["down"] else None)
    take("同一场精英，两边都赢，谁保住了更多生命","Elite",no_elite,elite,
         lambda a,b:b["left"]-a["left"] if p.won(a) and p.won(b) and b["left"]>a["left"] else None)
    take("精英战反例，原本能赢的一场","Elite",no_elite,elite,
         lambda a,b:a["left"] if p.won(a) and b["status"]=="loss" else None)
    take("同一首领开场，原来落败，这次取胜","Boss",no_boss,boss,
         lambda a,b:-b["turns"] if not p.won(a) and p.won(b) else None)
    take("同一首领两边都赢，一边能更早收场","Boss",no_boss,boss,
         lambda a,b:a["turns"]-b["turns"] if p.won(a) and p.won(b) and b["turns"]<a["turns"] else None)
    take("首领战反例，调整前可以打赢","Boss",no_boss,boss,
         lambda a,b:-a["turns"] if p.won(a) and not p.won(b) else None)
    take("合并策略过幕，原策略止步第一幕",None,d.PARENT,selected,
         lambda a,b:b["team"]["floor"] if not a["team"]["enter"] and b["team"]["enter"] else None)
    take("合并后的反例，原策略进入了第二幕",None,d.PARENT,selected,
         lambda a,b:a["team"]["floor"] if a["team"]["enter"] and not b["team"]["enter"] else None)
    return result


class Tap:
    """Take the parent scores from the same forward call, without a counterfactual second pass."""
    def __init__(self,parent):
        self.parent = parent

    def __getattr__(self,k):
        return getattr(self.parent,k)

    def __call__(self,qs):
        result = self.parent(qs)
        self.raw = result[0].copy()
        return result


def capture(root,agent,k,i,reference,*,seed=None):
    from act_host import Arenas
    from venue import RunJob
    from stock_train import Ledger
    from local_review import validate_steps
    from replay0 import Trace
    ledger,trace = Ledger(),Trace(False)
    require((reference is None)!=(seed is None),"provide exactly one of scored reference and diagnostic start")
    split = "diagnostic" if reference is None else "test"
    token = seed if reference is None else reference["team"]["seed"]
    def observe(t,f,g,q,b,j,z,choices,h,vocab):
        arguments = (t,f,g,q,b,j,z,choices,h,vocab)
        ledger(*arguments)
        trace(*arguments)
        s = trace.data[i][-1]
        if agent.room in agent.heads and any(x!=y for x,y in zip(z,agent.parent.raw,strict=True)):
            s["special"] = ROOM[agent.room]
            for o,w in zip(s["options"],agent.parent.raw,strict=True):
                o["before_resources"] = float(w)
    before = agent.calls
    task = RunJob(token,i,split,"greedy",0)
    with Arenas(root/k/"native",1,agent.perceive,MODE) as env:
        trials,stats = env.collect([task],agent,keep=False,audit=observe)
    ledger.attach(trials)
    agent.fixed()
    r = trials[0].row
    d.c.verify_native(root/k,[r],env.summaries)
    result = d.c.game(r,i,task.seed,split)
    require(r["steps"]==agent.calls-before==stats["events"] and len(agent.records)==1,"missing actor decision")
    summary = p.summarize(r,result,agent.records[0])
    require(reference is None or summary==reference,"different replay or public health timeline")
    steps = trace.data[i]
    validate_steps(r,steps)
    annotate(steps,agent.parent.parent)
    require(not any(not s.get("menu_fit") and any(o["score"]<=-9.e8 for o in s["options"])
                    for s in steps),"unexplained intervention")
    return r,dict(model=k,title=NAMES[k],tags=[f"第 {r['highest_floor']} 层",f"{r['steps']} 步"],
                  split=split,game=episode(r),steps=steps),agent.records[0]


def detail(items,names,i,diagnostic=False):
    page = reader(items,names,"diagnostic" if diagnostic else "factor",i)
    links = () if diagnostic else (("step-list.html","index.html"),(LABEL["factor"],"第一幕精英与首领"))
    for old,new in (*links,("修正前一列来自同一状态的冻结菜单分支。","修正前为同一步未叠加本轮战斗模块的分数。"),
                    ("'席 '+(1+i)","'猎手'+'甲乙'[i]")):
        require(old in page,"unknown page marker "+old[:12])
        page = page.replace(old,new)
    return page


def action_name(s,names):
    o = s["options"][s["selected"]]
    if o["verb"]=="END_TURN":
        return "结束回合"
    if o.get("card"):
        text = "打出"+names["cards"].get(o["card"],o["card"])+("+" if o.get("upgrade") else "")
    elif o.get("potion"):
        text = ("使用" if o["verb"]=="USE_POTION" else "丢弃")+names["potions"].get(o["potion"],o["potion"])
    else:
        text = o["verb"]
    target = o.get("target")
    if target and target["foe"]:
        text += " → "+names["monsters"].get(target["id"],target["id"])+f'（{1+target["pos"]}号）'
    return text


def ranking(keys,items,move,names):
    if move is None:
        return ""
    steps = [item["steps"][move] for item in items]
    def identity(step):
        return [{k:v for k,v in o.items() if k not in ("score","before_resources")} for o in step["options"]]
    require(identity(steps[0])==identity(steps[1]) and steps[0]["selected"]!=steps[1]["selected"],
            "different candidate lists at the fork")
    lines = ["<div class='scores'><table><thead><tr><th>同一步的候选</th>",
             *(f"<th>{NAMES[k]}</th>" for k in keys),"</tr></thead><tbody>"]
    for s in steps:
        sel = s["selected"]
        lines.append(f'<tr><td>{escape(action_name(s,names))}（选项 {1+sel}）</td>')
        for t in steps:
            score = t["options"][sel]["score"]
            require(t["options"][t["selected"]]["score"]>=score,"choice inconsistent with the scores")
            lines.append(f'<td>{"✓ " if t["selected"]==sel else ""}{score:.5g}</td>')
        lines.append("</tr>")
    return "".join(lines)+"</tbody></table></div>"


def row(title,i,keys,items,games,names,filename,panel=""):
    a,z = games
    move = next((j for j,(x,y) in enumerate(zip(a["moves"],z["moves"])) if x!=y),None)
    info = "两边行动相同"
    if move is not None:
        s = items[0]["steps"][move]
        require(s["room"] in ROOM and s["act"]==1,"unrelated fork")
        info = (f'第 {s["floor"]} 层 · {ROOM[s["room"]]}战 · 第 {s["round"]} 回合 · '
                f'猎手{"甲乙"[s["seat"]]} · 第 {move+1} 步')
    lines = [f'<article><small>{escape(panel)}#{i}　{escape(a["seed"])}</small><h2>{escape(title)}</h2><p>{info}</p><div class="pair">']
    for k,item,r in zip(keys,items,games,strict=True):
        why = "全程选择一致"
        local = ""
        if move is not None:
            why = action_name(item["steps"][move],names)
            f = next(x for x in r["fights"] if x["step"]<=move<x["end"])
            end = "胜利" if p.won(f) else ("战败" if f["status"]=="loss" else "撤离")
            foe = "、".join(dict.fromkeys(names["monsters"].get(v,v) for v in f["enemies"]))
            local = f'<p>{escape(foe)} · {f["rounds"]} 回合{end} · 战后生命 {sum(f["end_hp"])}'
            local += " · 有人倒地</p>" if f["first_down"] else " · 无人倒地</p>"
        lines.append(f'<section><strong>{NAMES[k]}</strong><h3>{escape(why)}</h3>{local}'
                     f'<p>第 {r["highest_act"]} 幕 · 第 {r["highest_floor"]} 层 · 赢了 {r["fights_won"]} 场</p></section>')
    lines += ['</div>',ranking(keys,items,move,names),f'<a href="{filename}#fork">查看这一步和完整对局 →</a></article>']
    return "".join(lines)


def index(parts):
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>两名猎手的第一幕复盘</title>
<style>
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f6f5ef;color:#172e2a;
font:16px/1.7 "Microsoft YaHei UI",system-ui,sans-serif}main{max-width:1010px;margin:auto;padding:28px}
header{padding:24px 4px 8px}h1,h2,h3,p{margin:6px 0 12px}h1{font-size:clamp(26px,5vw,42px)}
h2{font-size:22px}h3{font-size:19px}p{color:#445954}small,strong{color:#356451;letter-spacing:.05em}
article{margin:22px 0;padding:24px;border:1px solid #d9ded6;background:white;border-radius:16px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}section{background:#f6f6f1;border-radius:10px;padding:16px}
section+section{background:#e9f4ec}section p{margin:4px 0;font-size:14px}a{display:inline-block;color:#125241;
margin-top:18px;text-underline-offset:5px;font-weight:600}a:focus{outline:2px solid #22634b}
.scores{overflow:auto;margin-top:14px}table{font-size:14px;line-height:1.6;width:100%;text-align:right;border-collapse:collapse;
font-variant-numeric:tabular-nums;white-space:nowrap}th,td{border-bottom:1px solid #e2e5df;padding:8px}
th:first-child,td:first-child{text-align:left}th{font-size:14px;color:#445954}
@media(max-width:690px){main{padding:14px}article{padding:16px}.pair{grid-template-columns:1fr}}
</style><main><header><strong>双静默猎手　/　标准 A10　/　离线测试</strong>
<h1>第一幕，两种打法从哪里分开</h1>
<p><a href="turns.html">按回合对比敌我生命、出牌和药水用量 →</a></p>
<p>左右两边从同一局开始。卡片列出第一次不同的选择、当场结果与最终楼层。点开后可以来回切换队伍，查看手牌、意图、合法动作和模型分数。</p>
<p>表格只列出当时两种打法各自选中的动作。每列内分高者优先，勾号标出实际选择。分数代表偏好强弱，不代表通关概率。</p>
<p>这里特意挑选了正反例。后续很多选择也会变化，不能把胜负全归给第一张不同的牌。战后生命为两名猎手的总和，倒地后复起仍算倒过地。</p>
</header>"""+"".join(parts)+"</main></html>\n"


def run(a):
    from act_merged import Fused
    from act_duel_model import Agent
    from checks import checksum
    from names0 import build_names
    require(a.pck.is_file() and a.pck.name.lower()=="slaythespire2.pck","game label package required")
    if a.relative or a.selected:
        from act_relative_model import Combined
    if a.selected:
        import act_selected as paired
        from act_selected_stats import pool
        config = paired.freeze()
        identity,_,(_,assets,menu,nets,models,selected,_) = config
        panels,docs,locations = {},{},[]
        for panel in paired.REUSE:
            docs[panel],panels[panel] = paired.verified(panel,config)
            locations += [(panel,j) for j in range(len(panels[panel][d.PARENT]))]
        groups = pool(panels)
        references = {k:v["digest"] for k,v in docs.items()}
    elif a.relative:
        import act_relative_eval as second
        identity,assets,menu,nets,models,selected,_ = second.design("test")
        doc = d.load(rel.OUT/"test.json")
        groups = second.validate(doc,identity,selected)
    else:
        identity,assets,menu,nets,models,selected = ev.design("test")
        doc = d.load(d.OUT/"test.json")
        groups = p.validate(doc,identity,"test",selected)
    if a.keys or a.index>=0:
        require(a.keys and len(a.keys)==len(set(a.keys))==2 and set(a.keys)<=set(groups) and
                0<=a.index<len(groups[d.PARENT]),"choose an index and two different test deployments")
        chosen = [(a.index,*a.keys,"自选对照")]
    else:
        chosen = cases(groups,selected["winner"] if a.relative else None,ablation=a.selected)
    if not a.selected:
        references = doc["digest"]
    home = a.out/d.LOCAL
    root = home/(paired.SUB if a.selected else rel.SUB if a.relative else "")/("book-"+uuid.uuid4().hex[:10])
    pages = root/"pages"
    pages.mkdir(parents=True)
    headroom(home)
    base = Fused(a.parent,assets[0])
    cards,proof = [],[]
    with checksum(a.native):
        for g,x,y,title in chosen:
            panel,i = locations[g] if a.selected else ("",g)
            label = {"duel":"第一批　","relative":"第二批　","":""}[panel]
            traces = []
            runs = []
            items = []
            path = root/f"{g}-{x}-{y}"
            for key in (x,y):
                headroom(a.out)
                headroom(home)
                old = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
                if a.selected:
                    agent = Combined(Tap(old),*paired.policy(key,models,selected))
                elif a.relative:
                    agent = Combined(Tap(old),*second.policy(key,models,selected))
                else:
                    agent = Agent(Tap(old),ev.heads(key,models,selected),capture=True)
                r,item,trace = capture(path,agent,key,i,groups[key][g])
                runs.append(r)
                items.append(item)
                traces.append(trace)
            require(runs[0]["initial"]==runs[1]["initial"],"starting state differs")
            first = next((j for j,(v,w) in enumerate(zip(runs[0]["moves"],runs[1]["moves"])) if v!=w),None)
            change = None
            if first is None:
                require(runs[0]["trace"]==runs[1]["trace"],"same choices with different trace")
            else:
                room = items[0]["steps"][first]["room"]
                require(room in d.ROOMS,"wrong room")
                change = p.fork(*runs,*traces,room)
                require(change[0]==first,"wrong divergence")
            if a.selected:
                for key in (x+"|"+y,y+"|"+x):
                    if key in docs[panel]["edges"]:
                        require(change==docs[panel]["edges"][key][i],"different first change")
            names = segment_titles(a.pck,build_names(a.pck,items,[],runs))
            filename = f"{g}-{x}-{y}.html"
            page = detail(items,names["names"],i)
            (pages/filename).write_text(page,encoding="utf8",newline="\n")
            cards.append(row(title,i,(x,y),items,runs,names["names"],filename,label))
            proof.append(dict(keys=[x,y],panel=panel,index=i,position=g,fork=first,traces=[v["trace"] for v in runs],
                              steps=[v["steps"] for v in runs],page=digest(page),name_tables=names["sha256"]))
            print("Matched",panel,g,i,x,y,first,flush=True)
    base.fixed()
    (pages/"index.html").write_text(index(cards),encoding="utf8",newline="\n")
    atomic(root/"receipt.json",dict(scored=False,id=identity,reference=references,games=proof))
    from act_duel_turns import build
    build(root,True)
    print("PASS",len(cards),"verified comparisons",pages/"index.html")


if __name__=="__main__":
    parser = d.parser(__doc__)
    parser.add_argument("--pck",type=d.Path,required=True)
    parser.add_argument("--keys",nargs=2)
    parser.add_argument("--index",type=int,default=-1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--relative",action="store_true")
    group.add_argument("--selected",action="store_true")
    run(parser.parse_args())
