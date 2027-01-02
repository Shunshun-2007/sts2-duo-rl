"""Build a static, offline per-turn comparison from a checksum-verified pair of local replays."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path

from act_base import digest,load,require


def snapshot(step):
    hp = step["hp"]
    require(len(hp)==2 and all(type(n) is int for n in hp),"unrecognized seat health")
    enemy = [x["hp"] for x in step["enemies"]]
    visible = bool(enemy) and all(type(n) is int and n>=0 for n in enemy)
    return dict(team=sum(max(0,n) for n in hp),seats=hp,foes=sum(enemy) if visible else None,
                step=step["step"]+1)


def extract(run,fork):
    steps = run["steps"]
    target = steps[fork]
    require(target["combat"] and target["act"]==1 and target["room"] in ("Boss","Elite"),
            "not an Act 1 intervention")
    # The index of the fight is part of the observed record and independent of later room choices.
    frames = [s for s in steps if s["combat"] and s["act"]==1 and s["fight"]==target["fight"]
              and s["room"]==target["room"] and s["floor"]==target["floor"]]
    turns = {}
    for s in frames:
        r = s["round"]
        require(type(r) is int and r>=0 and (not turns or r>=next(reversed(turns))),"non-monotone turns")
        if r not in turns:
            turns[r] = snapshot(s)
            turns[r]["cards"] = turns[r]["uses"] = 0
        verb = s["options"][s["selected"]]["verb"]
        turns[r]["cards"]+=int(verb=="PLAY_CARD")
        turns[r]["uses"]+=int(verb=="USE_POTION")
    return dict(title=run["title"],turns=turns,after=frames[-1]["hp_after"],floor=run["game"]["floor"],
                opponents=[v["id"] for v in frames[0]["enemies"]],split=target["round"],
                at=target["floor"],room=target["room"])


def read_case(folder,rec):
    require(len(rec["keys"])==2,"not a pair")
    name = str(rec["position"])+"-"+"-".join(rec["keys"])+".html"
    path = folder/name
    require(path.resolve().parent==folder.resolve() and path.name==name,"unknown replay page")
    page = path.read_text(encoding="utf8")
    require(digest(page)==rec["page"],"modified local replay")
    raw = page.split('<script type="application/json" id="data">',1)[1].split("</script>",1)[0]
    data = json.loads(raw)
    runs = data["runs"]
    require([r["model"] for r in runs]==rec["keys"] and [r["game"]["trace"] for r in runs]==rec["traces"]
            and [len(r["steps"]) for r in runs]==rec["steps"] and runs[0]["game"]["seed"]==runs[1]["game"]["seed"],
            "different pair or missing steps")
    if rec["fork"] is None:
        return None
    sides = [extract(r,rec["fork"]) for r in runs]
    a,b = sides
    require(all(a[k]==b[k] for k in ("opponents","at","room","split")) and
            a["turns"][a["split"]]["team"]==b["turns"][b["split"]]["team"] and
            a["turns"][a["split"]]["foes"]==b["turns"][b["split"]]["foes"],
            "different opening before the first change")
    names = data["names"]["monsters"]
    enemies = "、".join(names.get(k,k)+(f" × {n}" if n>1 else "") for k,n in Counter(a["opponents"]).items())
    panel = {"duel":"第一批　","relative":"第二批　","":""}[rec["panel"]]
    return dict(link=name,position=rec["position"],label=panel+"#"+str(rec["index"]),
                seed=runs[0]["game"]["seed"],sides=sides,enemy=enemies or "未显示敌人名称",fork=rec["fork"]+1)


def meter(value,cap,cls):
    if value is None:
        return '<td class="muted">不可见</td>'
    return f'<td class="{cls}"><div><i style="width:{100*value/max(1,cap):.2f}%"></i><b>{value}</b></div></td>'


def hp(pair):
    return " + ".join(str(max(0,v)) for v in pair)


def card(c):
    a,b = sides = c["sides"]
    label = "精英" if a["room"]=="Elite" else "首领"
    parts = [f'<section id="game{c["position"]}"><p class="eyebrow">{c["label"]}　{escape(c["seed"])}'
             f'　·　第 {a["at"]} 层{label}</p><h2>{escape(c["enemy"])}</h2>',
             f'<p>第 {a["split"]} 回合首次选择不同。'
             f'<a href="{escape(c["link"])}#fork">跳到第 {c["fork"]} 步看手牌和评分 ↗</a></p>',
             '<div class="sides">']
    for r in sides:
        parts.append(f'<div><strong>{escape(r["title"])}</strong><span>最后记录在第 {max(r["turns"])} 回合</span>'
                     f'<span>战后生命 {hp(r["after"])}　合计 {sum(max(0,x) for x in r["after"])}</span>'
                     f'<span>这局最远到第 {r["floor"]} 层</span></div>')
    parts.append('</div><div class="wrap"><table><thead><tr><th rowspan="2">回合</th>')
    parts += [f'<th colspan="4">{escape(r["title"])}</th>' for r in sides]
    parts.append('</tr><tr>'+2*'<th>队伍生命</th><th>敌方生命</th><th>出牌</th><th>用药</th>'+'</tr></thead><tbody>')
    scale = {k:max([1]+[t[k] for r in sides for t in r["turns"].values() if t[k] is not None])
             for k in ("team","foes")}
    for turn in sorted(a["turns"].keys()|b["turns"].keys()):
        style = ' class="split"' if turn==a["split"] else ""
        parts.append(f'<tr{style}><th>{turn}{" ★" if style else ""}</th>')
        for r in sides:
            if turn not in r["turns"]:
                text = "已结束" if turn>max(r["turns"]) else "没有操作记录"
                parts.append(f'<td colspan="4" class="muted">{text}</td>')
                continue
            value = r["turns"][turn]
            parts.append(meter(value["team"],scale["team"],"team"))
            parts.append(meter(value["foes"],scale["foes"],"foes"))
            parts.append(f'<td>{value["cards"]}</td><td>{value["uses"]}</td>')
        parts.append("</tr>")
    parts.append('</tbody></table></div><a class="top" href="#list">返回对局列表 ↑</a></section>')
    return "".join(parts)


HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline'">
<title>双静默猎手 · 分回合看血量变化</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ee;color:#163330;font:16px/1.68 "Microsoft YaHei UI",system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{width:min(1100px,96vw);margin:auto;padding:38px 0 60px}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(27px,4vw,43px);line-height:1.4}p{color:#405e59}
header,section{padding:clamp(15px,3vw,32px)}section{margin:20px auto;background:white;border:1px solid #dadfd9;
border-radius:18px;scroll-margin-top:10px}.eyebrow,a{color:#006854;font-weight:650;text-underline-offset:4px}
nav{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0}nav a{background:#fff;border:1px solid #bbccc4;padding:8px 10px;
border-radius:9px;text-decoration:none;font-size:14px}nav a:hover{background:#e2eee7}a:focus{outline:2px solid #b66535}
.sides{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:20px 0}.sides>div{background:#f4f6f1;border-radius:12px;
padding:15px}.sides>div+div{background:#e6f1ea}strong,span{display:block}strong{font-size:18px;margin-bottom:3px}
span{color:#3c5350;font-size:14px}.wrap{overflow:auto}table{border-collapse:collapse;text-align:center;width:100%;min-width:740px;
font-size:14px;white-space:nowrap}th,td{padding:7px;border-bottom:1px solid #e1e6dd}th{background:#f5f6f1;color:#36534b}
thead tr:first-child th+th,tbody td:nth-child(6){border-left:2px solid #dbdfd6}.muted{color:#697d77;font-size:13px}
td div{position:relative;border-radius:4px;overflow:hidden;min-width:95px}td i{position:absolute;left:0;top:0;height:100%;background:#b8e3cf}
td b{position:relative;display:block;text-align:right;padding-right:5px;font-weight:600}.foes i{background:#f2d6be}
tr.split, tr.split th{background:#fff2c7}.top{font-size:14px;display:inline-block;margin-top:20px}
@media(max-width:650px){.sides{grid-template-columns:1fr;gap:6px}main{padding-top:10px}section{padding:14px}}
@media print{section{break-before:page}nav,.top{display:none}.wrap{overflow:visible}table{font-size:11px;min-width:0}td div{min-width:45px}}
</style></head><body><main><header id="list"><p class="eyebrow">双静默猎手　／　标准 A10　／　同开局复盘</p>
<h1>哪一个回合开始拉开差距？</h1>
<p>每组对照只看两种打法第一次选出不同动作的那场战斗。黄色星标指向首次分歧所在回合。点对局名称跳转，也可以<a href="index.html">回到整局记录</a>。</p>
<p>绿色代表两名猎手的合计生命，橙色代表可见敌人的合计生命。血量取每回合第一次记录到的数值，出牌与用药是两席整回合合计。敌人治疗、增援和复起都能影响血量变化。</p>
<p>同一场内，两边的队伍条使用相同刻度，两边的敌方条另用相同刻度。生命被隐藏时标成“不可见”。只有该回合存在记录才计数。战后生命取本场最后一步后的读数。</p><nav>"""


def build(root,write=False):
    folder = root/"pages"
    receipt = load(root/"receipt.json")
    require(receipt["scored"] is False and receipt["games"],"expected a local duel replay")
    cases = [v for r in receipt["games"] if (v:=read_case(folder,r)) is not None]
    require(len({c["position"] for c in cases})==len(cases),"ambiguous index")
    menu = "".join(f'<a href="#game{v["position"]}">{v["label"]}　{escape(v["enemy"])}</a>' for v in cases)
    if not cases:
        menu = "<p>这组对照从头到尾选择相同。</p>"
    text = HEAD+menu+"</nav></header>"+"".join(map(card,cases))+"</main></body></html>\n"
    path = folder/"turns.html"
    if write and not path.exists():
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
    require(path.read_text(encoding="utf8")==text,"turns page mismatch")
    print("PASS turn-by-turn local health comparison",len(cases),path,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,required=True)
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    build(args.folder,args.write)
