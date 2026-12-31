"""Reproduce any public follow-up pair locally with move-by-move seat observations and legal actions."""
import argparse
from html import escape
from pathlib import Path
import uuid

from act_base import ROOT,MODE,headroom,require,bind,atomic
import act_confirm as c
import act_choice as m
from act_choice_fit import dot,pick
from act_choice_world import Choice
from act_followup import NAMES
from act_followup_book import (LABEL,CSS,cases,sources,detail_name)
from act_replay import episode,ui
from act_story import segment_titles


def annotate(steps,agent):
    if not isinstance(agent,Choice):
        return
    require(not agent.capture and agent.plans is None and len(agent.events)==1,"unexpected probe")
    for event in agent.events[0]:
        s = steps[event["step"]]
        old = event["old"]
        k = event["scope"]
        w = agent.weights[k]
        opts = [(i["index"],i["x"]) for i in event["options"]]
        require(s["seat"]==event["seat"] and not s["combat"] and
                s["selected"]==event["chosen"]==pick(old,opts,w),"different menu decision")
        y = [None]*len(s["options"])
        y[old] = 0.
        for j,x in opts:
            require(y[j] is None,"duplicate candidate")
            y[j] = dot(x,w)
        s["menu_fit"] = dict(old=old,values=y)


MENU = """
 if(s.menu_fit){
  const {old,values}=s.menu_fit;
  let out='<table><thead><tr><th>动作</th><th>原首选</th><th>估计变化</th></tr></thead><tbody>';
  for(const [k,o] of s.options.entries()){
   let y=values[k];
   let shown=y==null?'未比较':y===0?'0':(y>0?'+':'')+y.toPrecision(4);
   out+='<tr class="'+(k===s.selected?'primary':'')+'"><td>'+(s.selected===k?'✓ ':'')+label(o)+'</td>'+
     '<td>'+(k===old?'是':'')+'</td><td class="mono">'+shown+'</td></tr>';
  }
  $('opts').innerHTML=out+'</tbody></table>';
  txt('head',s.options.length+' 个合法候选 · 菜单配对模型');
  txt('caption','原首选的变化为 0。新菜单模型只在估计收益为正时改选。估计值包含过幕、进度和连胜奖励，不能换算为胜率。');
  return;
 }
"""


def reader(items,names,part,i):
    custom = part=="diagnostic"
    page = ui(items,names,"diagnostic" if custom else "test")
    if custom:
        links = f'<p class="row">标准 A10　·　自选开局　·　编号 {i}　·　猎手{"甲乙"[i%2]}优先</p>'
    else:
        links = (f'<p class="row"><a href="step-list.html">← {LABEL[part]} · 逐步记录</a>'
                 f'<span>对局 #{i}　同一开局的两种策略</span></p>')
    for old,new in (
        ("<main>","<main>"+links),
        ("fill(0);","fill(0);\nif(location.hash==='#fork'&&fork>=0)move(fork);"),
        ("const has=s.options.some",MENU+" const has=s.options.some"),
        ("+m.hp+' 生命 · '","+(m.hp<0?'生命值未显示':m.hp+' 生命')+' · '"),
        ("$('jump').append(elem);","if(!elem.disabled)$('jump').append(elem);"),
        ("txt('head',s.options.length+' 个合法候选');",
         "txt('head',s.options.length+' 个合法候选'+(s.special?' · '+s.special+'专训':''));"),
        ("['选牌',s=>s.kind==='CARD_REWARD']",
         "['选牌',s=>s.kind==='CARD_REWARD'],['路线',s=>s.kind==='MAP'],"
         "['改选菜单',s=>s.menu_fit&&s.menu_fit.old!==s.selected],['专训出牌',s=>!!s.special]"),
        ("</style>","\nbody,code,td,p{overflow-wrap:anywhere}select,.row>*{min-width:0;max-width:100%}"
         ".grid{grid-template-columns:minmax(0,1fr) minmax(0,1.22fr)}"
         "@media(max-width:800px){.grid{grid-template-columns:1fr}}"
         "@media(max-width:485px){main,header>div{padding:12px}.box{padding:12px}td,th{padding:6px 3px}"
         "td.mono{font-size:11px}table{table-layout:fixed}#opts th:first-child{width:47%}}\n</style>")):
        require(page.count(old)==1,"unexpected timeline marker "+old[:30])
        page = page.replace(old,new)
    return page


def backend(a):
    from act_merged import Fused
    from act_prep_model import Prepared
    if a.part=="confirm":
        _,assets = c.study()
    elif a.part=="choices":
        identity,assets = m.study()
        _,coeff = m.deploy(identity)
    elif a.part=="factor":
        from act_factor import study,policy
        _,assets,coeff,nets = study()
    elif a.part=="cross":
        import act_cross as xcmp
        from act_encounter_actor import policy
        _,_,assets,coeff,nets = xcmp.binding()
    else:
        import act_encounter as e
        from act_encounter_actor import policy
        reg,assets = e.study()
        _,coeff,nets = e.deploy(reg)
    bank,route,x,policies = assets
    bind(a.out,bank)
    base = Fused(a.parent,bank)
    def make(key):
        if a.part=="confirm":
            return Prepared(c.PathAgent(c.controller(base,policies[key]),route,3),x,c.REF,a.out)
        if a.part=="choices":
            return m.agent(base,assets,key,a.out,coeff,None,False)
        if a.part=="cross" and key in xcmp.ARMS:
            return xcmp.agent(base,assets,a.out,key,coeff,nets)
        return policy(base,assets,a.out,key,coeff,nets)
    return make


def capture(root,agent,part,k,i,seed,reference):
    from act_host import Arenas
    from venue import RunJob
    from stock_train import Ledger
    from local_review import validate_steps
    from replay0 import Trace
    from act_encounter_report import CUE_NAMES
    custom = part=="diagnostic"
    require(custom==(reference is None) and (custom or part in LABEL),"missing reference replay")
    split = "diagnostic" if custom else "test"
    ledger,trace = Ledger(),Trace(False)
    def observer(*args):
        ledger(*args)
        trace(*args)
        if part in ("encounters","cross","factor","diagnostic"):
            model = agent.core.core.core
            if model.part is not None:
                trace.data[i][-1]["special"] = CUE_NAMES[model.used]
    before = agent.calls
    task = RunJob(seed,i,split,"greedy",0)
    with Arenas(root/k/"native",1,agent.perceive,MODE) as env:
        trials,stats = env.collect([task],agent,keep=False,audit=observer)
    ledger.attach(trials)
    agent.fixed()
    r = trials[0].row
    c.verify_native(root/k,[r],env.summaries)
    result = c.game(r,i,seed,split)
    require(r["steps"]==agent.calls-before==stats["events"] and
            (custom or result==reference),"different replay")
    steps = trace.data[i]
    validate_steps(r,steps)
    annotate(steps,agent)
    require(not any(not s.get("menu_fit") and any(o["score"]<=-9.e8 for o in s["options"])
                    for s in steps),"undocumented intervention marker")
    item = dict(model=k,title=NAMES.get(k,k)+"（"+k+"）",tags=[f"第 {r['highest_floor']} 层",f"{r['steps']} 步"],
                split=split,game=episode(r),steps=steps)
    return r,item,dict(key=k,trace=r["trace"],steps=r["steps"],native=env.summaries)


def exact(root,agent,part,k,i,reference):
    return capture(root,agent,part,k,i,reference["seed"],reference)


def render_pair(root,folder,a,i,x,y,tags,make,groups,identity):
    from names0 import build_names
    headroom(a.out)
    games,items,proof = [],[],[]
    rules = []
    home = root/f"{i}-{x}-{y}"
    for k in (x,y):
        r,item,receipt = exact(home,make(k),a.part,k,i,groups[k][i])
        games.append(r)
        items.append(item)
        proof.append(receipt)
        rules.append(f"{NAMES[k]}到第 {r['highest_floor']} 层")
    require(games[0]["initial"]==games[1]["initial"],"starting state differs")
    names = segment_titles(a.pck,build_names(a.pck,items,[],games))
    page = reader(items,names["names"],a.part,i)
    dest = folder/detail_name(i,x,y)
    dest.write_text(page,encoding="utf8",newline="\n")
    atomic(home/"receipt.json",dict(panel=a.part,study=identity,index=i,scored=False,
                                    replays=proof,tables=names["sha256"]))
    print("Verified",a.part,i,x,y,[r["steps"] for r in games],flush=True)
    return (f'<section><small>#{i}　<code>{escape(games[0]["seed"])}</code></small>'
            f'<h2><a href="{dest.name}">{escape(" · ".join(tags))} ↗</a></h2>'
            f'<p>{escape("，".join(rules))}</p></section>')


def play(a):
    require(a.pck.is_file() and a.pck.name.lower()=="slaythespire2.pck","game package required")
    identity,_,groups = sources(a.part)
    if a.keys or a.index>=0:
        require(a.keys and len(a.keys)==len(set(a.keys))==2 and set(a.keys)<=set(groups)
                and 0<=a.index<len(groups[a.keys[0]]),"choose an existing team and two distinct arms")
        chosen = {(a.index,*a.keys):["自选对照"]}
    else:
        chosen = cases(groups,a.part)
    headroom(a.out)
    from checks import checksum
    from act_model import torch
    make = backend(a)
    root = a.out/"replay"/("follow-"+uuid.uuid4().hex[:10])
    root.mkdir(exist_ok=False,parents=True)
    folder = a.out/"stories"/a.part
    if a.keys:
        folder = folder/f"extra-{a.index}-{'-'.join(a.keys)}"
    folder.mkdir(parents=True,exist_ok=True)
    index = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width,initial-scale=1'>",
             f"<title>{LABEL[a.part]} · 逐步复盘</title><style>{CSS}</style><main>",
             f"<small>双静默猎手　/　标准 A10　/　{LABEL[a.part]}</small>",
             "<h1>两名猎手，哪一步选得不同？</h1>",
             "<aside>从正式开局完整重跑，逐局核对动作和观测摘要。打开对局后点“首个分歧”，"
             "可以切换策略，查看当时的手牌、意图、合法选项和得分。"
             "例子按楼层和结果特意挑选，不用于另算通过率。</aside>"]
    if (folder/"index.html").is_file():
        index.append('<p><a href="index.html">返回逐层概览</a></p>')
    with checksum(a.native):
        for (i,x,y),tags in chosen.items():
            index.append(render_pair(root,folder,a,i,x,y,tags,make,groups,identity))
    require(not torch.cuda.is_initialized(),"unexpected GPU load")
    index.append("</main></html>")
    (folder/"step-list.html").write_text("\n".join(index),encoding="utf8",newline="\n")
    print("PASS",len(chosen),"pairs, unscored local reproduction",folder/"step-list.html")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part",choices=tuple(LABEL))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--pck",type=Path,required=True)
    p.add_argument("--native",type=Path)
    p.add_argument("--index",type=int,default=-1)
    p.add_argument("--keys",nargs=2)
    play(p.parse_args())
