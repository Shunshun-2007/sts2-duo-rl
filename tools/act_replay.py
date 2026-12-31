"""Local decision-by-decision reader for the published, frozen A10 policies."""
from pathlib import Path
import argparse
from act_base import ROOT,MODE,load,require,headroom,bind,token,validate,atomic
from act_scores import score
from act_proof import KEYS,RELEASE,state
from act_plan import training
from act_eval import controller,validate as checked,lock_test
from act_path_eval import PathAgent,FILE,path_test,base_key,PATH_KEYS
from act_continue import reserve,deploy,BUNDLE,LONG,seal as long_test
from act_prep_spec import SCOPES,reserve as prep_study
from act_prep import publish as prep_weights,seal as prep_test
from act_board import TITLES
from act_audit import ACTORS
import act_rescue as sil
import act_mirror as mirror
import act_visible as visible
import act_focus as focus
import act_adapt as adapt
from act_dev import expected,DEST as PILOT,FIRST,MAP


def model(lock,bank,key,split):
    """Resolve deployment from public numbers only. Local training records are optional."""
    published = None
    actor = None
    menus = None
    depth = None
    reg,route = reserve(lock,bank)
    test = split=="test"
    if key in KEYS:
        w = state(RELEASE,lock,key)
        if test:
            published = lock_test(lock)
    elif key in (*PATH_KEYS,"L-9901"):
        w = state(RELEASE,lock,base_key(key))
        depth = 1 if key=="L-9901" else 3
        if test:
            published = path_test(lock,load(FILE))
    else:
        depth = 3
        w = deploy(lock,reg,BUNDLE,key if key in LONG else "long-E")
        if key in (mirror.KEY,visible.KEY):
            exp = mirror if key==mirror.KEY else visible
            registered = exp.reserve(reg)
            w = exp.variant(w,registered)
            if test:
                published = exp.seal(lock,reg,registered)
        elif key in LONG:
            if test:
                published = long_test(lock,reg)
        else:
            ready = prep_study(reg)
            if key in SCOPES or key.startswith("ready-sil-"):
                actor = prep_weights(lock,reg,ready)
                menus = key if key in SCOPES else "ready-both"
            if key in adapt.KEYS:
                r = adapt.reserve(lock,reg,ready)
                actor = prep_weights(lock,reg,ready)
                w = adapt.variant(w,adapt.publish(r,w,actor),key)
                menus = adapt.REF
                if test:
                    published = adapt.seal(lock,reg,ready,r)
            elif key==focus.KEY:
                r = focus.reserve(lock,reg,ready)
                actor = focus.publish(r,w,prep_weights(lock,reg,ready))
                menus = focus.REF
                if test:
                    published = focus.seal(lock,reg,ready,r)
            elif key in sil.ARMS:
                r = sil.reserve(ready)
                w = sil.variant(w,sil.publish(r,w),key)
                if test:
                    published = sil.seal(lock,reg,ready,r)
            elif test:
                published = prep_test(lock,reg,ready)
    if test:
        require(published is not None,"unregistered test arm")
    else:
        published = expected(lock,bank,key)
    home = ACTORS[key][1] if test else PILOT
    scores = checked(load(home/"scores"/(key+".json")),published,key)
    return w,route,depth,actor,menus,scores,published["identity"]


def episode(r):
    return dict(index=r["index"],seed=r["seed"],region=r["terminal"]["region"],act=r["highest_act"],
                floor=r["highest_floor"],wins=r["fights_won"],elite_wins=r["elites_won"],
                boss_wins=r["bosses_won"],clear=int(r["result"]=="win"),steps=r["steps"],trace=r["trace"])


def ui(items,names,split):
    from local_review import render
    label = {"test":"独立留出","dev":"开发集","diagnostic":"自选种子"}[split]
    html = render(items,names,MODE,False)
    changes = [
       ('"diagnostic":"自选种子"',f'"{split}":"{label}"'),
       ("仅运行单进程参考策略。自选种子不计入正式成绩。",
          "本机自选开局，两名猎手在同一进程使用各自观察，不计入正式成绩。" if split=="diagnostic" else
          "已从头重跑并核对原对局的完整轨迹。这里的单进程重放只用于复盘，未再计分。"),
       ("分数是同一帧内的原始策略输出，不能解读为胜率。",
        "分数用于本次动作排序，含启用的策略修正，不能解读为胜率。"),
       ("['战后奖励',s=>s.kind==='REWARD']",
        "['战后奖励',s=>s.kind==='REWARD'],['选牌',s=>s.kind==='CARD_REWARD'],"
        "['用药',s=>s.options[s.selected].verb==='USE_POTION']"),
       ("['末步',(_,i)=>i===b-1]",
        "['第二幕战斗',s=>s.combat&&s.act===2],['末步',(_,i)=>i===b-1]"),
       ("move(spot);","move(spot);updatePair();"),
       ("function fill(n,spot=0){",PAIR_JS+"\nfunction fill(n,spot=0){"),
       ('<div class="grid">','<section id="pair" class="box" hidden></section><div class="grid">')]
    for old,new in changes:
        require(html.count(old)==1,"unknown timeline template token "+old[:36])
        html = html.replace(old,new)
    return html


PAIR_JS = """
function updatePair(){
 const el=$('pair');
 el.hidden=twin<0;
 if(el.hidden)return;
 const l=runs[index],r=runs[twin];
 const line=t=>{
   const s=t.steps[fork],choice=s.options[s.selected];
   return '<p><b>'+esc(t.title)+'</b>　'+label(choice)+'　·　走到第 '+t.game.floor+' 层</p>';
 };
 if(fork<0){el.textContent='两局全程选择相同。';return}
 const first=l.steps[fork];
 el.innerHTML='<h2>从第 '+(fork+1)+' 步开始分开</h2><p>第 '+first.act+' 幕第 '+first.floor+
    ' 层，'+seat(first.seat)+' 面对同一个选择。</p>'+line(l)+line(r)+
    '<div class="hint">可跳到首个分歧并切换策略。后续的每次行动都可能改变路径和战果。</div>';
}
"""


def play(a):
    require(len(a.keys) in (1,2) and len(set(a.keys))==len(a.keys),"choose one or two distinct policies")
    require(a.split=="dev" or "L-9901" not in a.keys,"development-only route")
    if a.split=="dev":
        require(all(k in (*FIRST,*MAP,*LONG,*SCOPES,*sil.ARMS,mirror.KEY,visible.KEY,focus.KEY,*adapt.KEYS) for k in a.keys),
                "no development record")
    require(a.pck.is_file() and a.pck.name.lower()=="slaythespire2.pck","base game package required")
    lock,bank = training()
    bind(a.out,bank)
    headroom(a.out)
    specs = {k:model(lock,bank,k,a.split) for k in a.keys}
    require(all(0<=a.index<len(spec[-2]) for spec in specs.values()),"index outside the panel")
    from act_host import Arenas
    from act_merged import Fused
    from act_prep_model import Prepared
    from checks import checksum
    from venue import RunJob
    from replay0 import Trace
    from stock_train import Ledger
    from stock_scoring import verify_native
    from names0 import build_names
    from local_review import validate_steps
    import uuid
    base = Fused(a.parent,bank)
    root = a.out/"replay"/("reading-"+uuid.uuid4().hex[:10])
    root.mkdir(parents=True)
    seed = token(a.split,a.index)
    games,items,receipts = [],[],[]
    with checksum(a.native):
        for k,(w,route,depth,actor,menus,rows,identity) in specs.items():
            headroom(a.out)
            pi = controller(base,w)
            if depth:
                pi = PathAgent(pi,route,depth)
            if menus:
                pi = Prepared(pi,actor,menus,a.out)
            ledger,trace = Ledger(),Trace(False)
            def observer(*args):
                ledger(*args)
                trace(*args)
            before = pi.calls
            jobs = [RunJob(seed,a.index,a.split,"greedy",0)]
            with Arenas(root/k/"native",1,pi.perceive,MODE) as env:
                trials,stats = env.collect(jobs,pi,keep=False,audit=observer)
            ledger.attach(trials)
            pi.fixed()
            r = trials[0].row
            validate(r,a.split,a.index)
            verify_native(root/k,[r],env.summaries)
            require(r["steps"]==stats["events"]==pi.calls-before and score(r)==rows[a.index],
                    "different score or full trajectory digest")
            states = trace.data[a.index]
            validate_steps(r,states)
            if games:
                require(r["initial"]==games[0]["initial"],"different starting observation")
            games.append(r)
            items.append(dict(model=k,title=TITLES.get(k,"只看眼前房间")+"（"+k+"）",
                     tags=[f"第 {r['highest_floor']} 层",f"{r['steps']} 步"],split=a.split,
                     game=episode(r),steps=states))
            receipts.append(dict(key=k,study=identity,trace=r["trace"],steps=r["steps"],native=env.summaries))
            print("Exact",k,r["steps"],"steps",r["trace"],flush=True)
    from act_story import segment_titles
    names = segment_titles(a.pck,build_names(a.pck,items,[],games))
    content = ui(items,names["names"],a.split)
    target = a.out/"stories"/("choices-"+a.split+"-"+str(a.index)+"-"+"-".join(a.keys)+".html")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(content,encoding="utf-8",newline="\n")
    atomic(root/"receipt.json",dict(index=a.index,split=a.split,replay=True,scored=False,
                                   games=receipts,tables=names["sha256"]))
    print("PASS localized decision review",target)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--keys",nargs="+",choices=tuple(ACTORS),required=True)
    p.add_argument("--pck",type=Path,required=True)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--native",type=Path)
    p.add_argument("--split",choices=("test","dev"),default="test")
    play(p.parse_args())
