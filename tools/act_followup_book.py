"""Create a private Chinese floor-by-floor reader from a completed follow-up panel."""
import argparse
from html import escape
from pathlib import Path
import act_confirm as c
import act_choice as m
from act_base import ROOT,BATCH,load,require,digest,agreement,read_rows
from act_story import (book_titles,render,confirmed_upgrades,POSITION,details,labels,pair)
from act_followup import NAMES,OLD,NEW,ENCOUNTERS,CROSS,FACTOR
from act_audit import first
from act_choice_world import check_fork

LABEL = dict(confirm="战斗复验",choices="选路和休息处",encounters="五种遭遇专训",cross="原路线的补充消融",
             factor="药水与选牌的独立复验")
KIND = {"Unassigned":"未指定","Unknown":"问号","Shop":"商店","Treasure":"宝箱",
        "Monster":"普通战","Elite":"精英战","RestSite":"休息处","Boss":"首领","Ancient":"先古之民"}


def cases(g,which):
    pairs = OLD[2:] if which=="confirm" else (NEW[0],NEW[2],NEW[3],NEW[1])
    if which=="encounters":
        pairs = ENCOUNTERS
    if which=="cross":
        pairs = CROSS
    if which=="factor":
        pairs = FACTOR
    indices = range(len(next(iter(g.values()))))
    out = {}
    def add(i,a,b,tag):
        out.setdefault((i,a,b),[]).append(tag)
    _,i,k = max((r["floor"],-j,k) for k,rows in g.items() for j,r in enumerate(rows))
    a,b,_,_ = next(v for v in (*pairs,("new-rest","joint","enter","选路对照"))
                   if k in v[:2] and all(name in g for name in v[:2]))
    add(-i,a,b,"这批走得最远的开局")
    for x,y,metric,title in pairs:
        for gain,name in ((1,"挽回"),(-1,"失去")):
            candidates = [j for j in indices if g[y][j][metric]-g[x][j][metric]==gain]
            if candidates:
                j = max(candidates,key=lambda j:((g[y][j]["floor"]-g[x][j]["floor"])*gain,-j))
                add(j,x,y,title+" · "+name+("二幕连胜" if metric=="both2" else "过幕"))
    return out


def sources(which):
    if which=="factor":
        import act_factor as f
        identity = f.study()[0]
        groups = f.validate(load(f.TARGET/"test.json"),identity)
        return identity,Path(f.LOCAL),groups
    if which=="cross":
        import act_cross as x
        identity,previous,_,_,_ = x.binding()
        groups = x.validate(load(x.TARGET/"test.json"),identity,previous)
        return identity,Path(x.LOCAL),groups
    if which=="encounters":
        import act_encounter as e
        reg,_ = e.study()
        identity,_,_ = e.deploy(reg)
        groups = e.validate(load(e.TARGET/"test.json"),identity)
        return identity,Path(e.ROOTDIR)/"test",groups
    if which=="confirm":
        identity,_ = c.study()
        groups = {k:c.validate(load(c.TARGET/"scores"/(k+".json")),identity,k) for k in c.KEYS3}
        return identity["identity"],Path(c.LOCAL),groups
    ref,_ = m.study()
    identity,_ = m.deploy(ref)
    groups = m.validate(load(m.file("test")),identity,"test")
    return identity,Path(m.LOCAL)/"test",groups


def get(root,identity,k,i,reference):
    offset = i//BATCH*BATCH
    where = root/k
    info = load(where/f"done-{i//BATCH:03}.json")
    public = reference[offset:offset+BATCH]
    require(info["id"]==identity and info["key"]==k and info["offset"]==offset and
            info["split"]=="test" and info["seeds"]==digest([r["seed"] for r in public]),"unregistered local batch")
    home = agreement(where,info)
    rows = read_rows(home/"games.jsonl.gz")
    c.verify_native(home,rows,[c.clean(public)])
    require([c.score(r) for r in rows]==public and info["calls"]==sum(x["steps"] for x in public),
            "changed local scores or trace")
    r = rows[i-offset]
    require(c.game(r,i,reference[i]["seed"],"test")==reference[i],"wrong example")
    return r


def first_change(which,x,y,a,b,text):
    if which=="confirm":
        diff = first(a,b,"boss" if x=="ready-deck" else "early")
    elif which=="factor":
        i = next((j for j,(u,v) in enumerate(zip(a["moves"],b["moves"])) if u!=v),None)
        if i is None:
            require(a["moves"]==b["moves"] and a["trace"]==b["trace"],"unmatched pair")
            return "两组整局的动作和轨迹相同。"
        u,v = a["moves"][i],b["moves"][i]
        require(u[1]==v[1] and u[3:]==v[3:] and u[0]!=v[0],"different decision")
        menu = next((m for m in a["menu"] if m["step"]==i),None)
        diff = (i,u[1],"menu" if menu else "battle")
    elif which in ("encounters","cross"):
        i = next((j for j,(u,v) in enumerate(zip(a["moves"],b["moves"])) if u!=v),None)
        menu = next((u for u in a["menu"] if u["step"]==i),None)
        if menu:
            require(x=="deck-E" or which=="cross","combat-only replacement changed a menu first")
            diff = check_fork(a,b,"route" if menu["kind"]=="MAP" else "resources")
        else:
            diff = first(a,b,"combat")
    else:
        rule = next(k for l,r,k in m.PAIRS if (l,r)==(x,y))
        diff = check_fork(a,b,rule)
    if not diff:
        return "两组整局的动作和轨迹相同。"
    j,seat,k = diff
    role = "猎手"+POSITION[seat]
    if k in ("boss","early","climb","battle"):
        f = next(f for f in a["fights"] if f["step"]<=j<f["end"])
        return (f"第 {j+1} 步，{role}在第 {f['floor']} 层对阵"+
                labels(text("monsters",n) for n in f["enemies"])+"时首次选择了不同动作。")
    def action(r):
        e = next(u for u in r["menu"] if u["step"]==j)
        move = e["move"]
        if move.startswith("TRAVEL/"):
            _,place,coord = move.split("/")
            return f"投给{KIND.get(place,place)}（节点 {escape(coord)}）"
        card = confirmed_upgrades(r).get(j)
        if card:
            return "确认升级「"+text("cards",card)+"」"
        if move.startswith("SELECT_CARD/"):
            return "选择「"+text("cards",move.split("/")[1].split("+")[0])+"」"
        if move=="PROCEED":
            return "离开"
        if move.startswith("CHOOSE_OPTION/REWARD_ITEM/"):
            item = {"Card":"卡牌","Potion":"药水","Gold":"金币","Relic":"遗物"}.get(move.split("/")[-1])
            if item:
                return "选择"+item+"奖励"
        if move.startswith("USE_POTION"):
            return "使用药水"
        if move.startswith("DISCARD_POTION"):
            return "丢弃药水"
        item = details(e,text)
        if item and move.startswith("CHOOSE_OPTION/SHOP_ENTRY/"):
            return "在商店选择"+item
        return item or "另选一项"
    e = next(u for u in a["menu"] if u["step"]==j)
    return (f"第 {j+1} 步，第 {e['floor']} 层的{role}有 {e['hp']} 点生命。"
            f"原策略{action(a)}，换策略后{action(b)}。")


def summary(r,text):
    last = r["fights"][-1] if r["fights"] else None
    if r["result"]=="win":
        end = "全局胜利"
    elif r["final_action"]["combat"] and last:
        foes = labels(text("monsters",k) for k in last["enemies"])
        end = f"在第 {last['rounds']} 回合败给{foes}"
    else:
        end = "战斗外结束"
    boss = next((f for f in r["fights"] if f["room"]=="Boss" and f["act"]==1),None)
    prefix = ("未到第一幕首领" if not boss else "第一幕首领入场生命 "+pair(boss["hp"])+"，"+
              ("战后 "+pair(boss["end_hp"]) if boss["status"]=="won" else "未获胜"))
    return (f'<p><b>第 {r["highest_floor"]} 层 · 赢下 {r["fights_won"]} 战</b></p>'
            f'<p>{prefix}</p><p>{end}</p>')


CSS = """
*{box-sizing:border-box}body{font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#153830;margin:0;background:#f3f4ee}
main{max-width:980px;margin:auto;padding:25px 18px 60px}h1{font-size:clamp(25px,4vw,38px);margin:3px 0}
h2{font-size:21px;margin:7px 0;text-wrap:balance}section{padding:23px;border-radius:15px;background:white;margin:14px 0}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0}a{color:#065d4d;font-weight:700;text-underline-offset:4px;overflow-wrap:anywhere}
aside{color:#4d665e}code,small{font-size:14px}p{margin:6px 0;overflow-wrap:anywhere}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}
article{padding:15px;background:#f4f4ef;border-radius:10px}article+article{background:#e1f2eb}
nav a{border-radius:18px;padding:4px 13px;border:1px solid #b9cbc5;text-decoration:none}section strong{color:#076352}
@media(max-width:650px){.pair{grid-template-columns:1fr}section{padding:15px}main{padding:15px 12px}}@media print{section{break-inside:avoid}}
"""


def detail_name(i,x,y):
    return f"steps-{i}-{x}-{y}.html"


def build(out,pck,which):
    identity,part,groups = sources(which)
    folder = out/"stories"/which
    folder.mkdir(exist_ok=True,parents=True)
    chosen = cases(groups,which)
    rows = {}
    for i,x,y in chosen:
        for k in (x,y):
            if (i,k) not in rows:
                c.headroom(out)
                if which=="cross" and k in ("deck-E","joint","vs-early"):
                    import act_encounter as e
                    rows[i,k] = get(out/e.ROOTDIR/"test",load(e.TEST)["identity"],k,i,groups[k])
                else:
                    rows[i,k] = get(out/part,identity,k,i,groups[k])
    text = book_titles(rows.values(),pck)
    for (i,k),r in rows.items():
        page = render(r,pck,k+" · "+LABEL[which],text)
        page = page.replace("<main>","<main><p><a style='color:#055c48' href='index.html#case-"+str(i)+
                            "'>← 回到本批复盘</a></p>",1)
        (folder/f"{i}-{k}.html").write_text(page,encoding="utf8",newline="\n")
    start = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width,initial-scale=1'>",
             f"<title>{LABEL[which]} · 双静默复盘</title><style>{CSS}</style><main>",
             f"<small>标准 A10　/　双静默猎手　/　{LABEL[which]}</small>",
             "<h1>换了策略，从哪一步开始不同？</h1>",
             f"<aside>从 {len(next(iter(groups.values()))):,} 个开局里选出走得最远的一局，"
             "再看每项比较里新增和失去达标的开局，优先展示楼层差距最大的。"
             "这是特意选的例子。首个分歧之后还会发生许多变化，不能用一次选择解释整局输赢。</aside>"]
    start.append("<nav>"+"".join(f'<a href="#case-{i}">#{i}</a>' for i in dict.fromkeys(t[0] for t in chosen))+"</nav>")
    seen = set()
    for (i,x,y),tags in chosen.items():
        a,b = rows[i,x],rows[i,y]
        anchor = "" if i in seen else f' id="case-{i}"'
        seen.add(i)
        start.append(f'<section{anchor}><small>#{i}　<code>{a["seed"]}</code></small><h2>{" · ".join(tags)}</h2>'
                     '<p>'+first_change(which,x,y,a,b,text)+'</p><div class="pair">')
        for name,k,r in (("原策略",x,a),("替换后",y,b)):
            start.append(f'<article><strong>{name} · {NAMES[k]}</strong>'+summary(r,text)+
                         f'<p><a href="{i}-{k}.html">查看 {k} 逐层记录 ↗</a></p></article>')
        start.append('</div>')
        target = detail_name(i,x,y)
        if (folder/target).is_file():
            start.append(f'<p><a href="{target}">逐步对照两局，跳到第一次不同选择 ↗</a></p>')
        start.append('</section>')
    start.append("<aside>所有成绩分别与公开记录核对。游戏中文名称只从本机读取，未上传游戏文件或原始轨迹。</aside></main></html>")
    (folder/"index.html").write_text("\n".join(start),encoding="utf8",newline="\n")
    print("PASS",which,len(chosen),"matched examples",len(rows),"local floor histories")
    print(folder/"index.html")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part",choices=tuple(LABEL))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--pck",type=Path,required=True)
    a = p.parse_args()
    build(a.out,a.pck,a.part)
