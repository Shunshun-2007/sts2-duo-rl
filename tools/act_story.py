"""Local, human-readable run books for completed baseline or greedy ablation games."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
from html import escape
import re
from act_base import ROOT, BATCH, agreement, read_rows, load, digest, validate, require
from act_scores import score
from stock_scoring import verify_native
from names import localized

ROOM = {"Monster":"普通战","Elite":"精英战","Boss":"首领战","Unknown":"未知房间","Map":"幕间",
        "Event":"事件","Shop":"商店","RestSite":"休息处","Treasure":"宝箱","Ancient":"先古之民"}
ITEM = {"POTION":"药水","RELIC":"遗物","CHARACTER_CARD":"角色牌","COLORLESS_CARD":"无色牌",
        "CARD_REMOVAL":"删牌"}
CAMP = {"HEAL":"休息","MEND":"帮助队友","SMITH":"升级"}
POSITION = ("甲","乙")


def find(out,split,key,size,index):
    require(re.fullmatch(r"(merged|base|potion|card|[GBEP]-990[1-3]|M|L-9901|long-[GBE]|ready-(deck|camp|both)|(ready-)?sil-[BE]|mirror-B|visible-B|focus-deck|deck-[BE])",key),"unknown key")
    if split=="train":
        require(key=="merged" and 0<=index<1024,"only baseline training games")
        folder = out/"bank"
    else:
        require(split in ("dev","test") and 0<=index<size,"evaluation index")
        root = out/"path" if key=="M" or key.startswith(("P-","L-")) else out
        if key.startswith("long-"):
            root = out/"continue"
        if key.startswith("ready-"):
            root = out/"ready"
        if "sil-" in key:
            root = out/"rescue"
        if key=="mirror-B":
            root = out/"mirror"
        if key=="visible-B":
            root = out/"visible"
        if key=="focus-deck":
            root = out/"focus"
        if key in ("deck-B","deck-E"):
            root = out/"adapt"
        folder = root/f"{split}-{size}"/key
    j = index//BATCH
    mark = load(folder/f"done-{j:03}.json")
    require(mark["offset"]==j*BATCH,"unexpected block")
    sub = agreement(folder,mark)
    rows = read_rows(sub/"games.jsonl.gz")
    verify_native(sub,rows,load(sub/"native/counters.json"))
    require(len(rows)==BATCH and mark["calls"]==sum(r["steps"] for r in rows),"incomplete source")
    for i,r in enumerate(rows,j*BATCH):
        validate(r,split,i)
    r = rows[index%BATCH]
    if split=="train":
        b = load(folder/"summary.json")
        require(b["identity"]==mark["identity"] and digest([x["trace"] for x in rows])==b["batches"][j][0],
                "unexpected training record")
    else:
        reference = load(folder.parent/"share"/(key+".json"))
        require(reference["key"]==key and reference["id"]==mark["id"] and
                score(r)==reference["rows"][index],"different evaluation trajectory")
    return r


def segment_titles(pck,table):
    # These three observed instances share a single name in the game's label table.
    missing = table["unknown"].get("monsters",[])
    parts = {"DECIMILLIPEDE_SEGMENT_"+s:t for s,t in
             (("FRONT","前段"),("MIDDLE","中段"),("BACK","后段"))}
    need = sorted(set(missing)&parts.keys())
    if need:
        base = "DECIMILLIPEDE_SEGMENT"
        text = localized(pck,{"monsters":{base}})["names"]["monsters"].get(base)
        if text:
            for key in need:
                table["names"]["monsters"][key] = f"{text}（{parts[key]}）"
                missing.remove(key)
    # Floor logs have the card ID but no upgrade level for the last play. The step viewer
    # already resolves the exact variant and must never be overwritten here.
    if "DINGY_DAGGER" in table["unknown"].get("cards",[]):
        import hashlib,json
        from names0 import relic_table
        raw = relic_table(pck,"cards")
        require(hashlib.sha256(raw).hexdigest()==table["sha256"]["cards"],"wrong title table")
        table["names"]["cards"]["DINGY_DAGGER"] = json.loads(raw)["DINGY_DAGGER.title.dingy"]+"（基础名）"
        table["unknown"]["cards"].remove("DINGY_DAGGER")
    return table


def collect_titles(r,seen):
    for f in r["fights"]:
        seen["monsters"].update(f["enemies"])
        if f["last_action"].startswith("PLAY_CARD/"):
            seen["cards"].add(f["last_action"].split("/")[1])
    for floor in r["floors"]:
        seen["events"].update(floor["events"])
        seen["acts"].add(floor["region"])
    for m in r["menu"]:
        if m["move"].startswith(("PICK_OFFER_CARD/","SELECT_CARD/")):
            seen["cards"].add(m["move"].split("/")[1].split("+")[0])


def book_titles(rows,pck):
    seen = defaultdict(set)
    for r in rows:
        collect_titles(r,seen)
    names = segment_titles(pck,localized(pck,dict(seen)))["names"]
    def get(k,key):
        return escape(names.get(k,{}).get(key,key))
    return get


def titles(r,pck):
    return book_titles([r],pck)


def pair(values):
    return " / ".join(map(str,values))


def labels(lines):
    return "、".join(k+(f" ×{v}" if v>1 else "") for k,v in Counter(lines).items())


def confirmed_upgrades(row):
    """Match only unambiguous, confirmed one-card selections on the same seat and floor."""
    pending,result = {},{}
    for m in row["menu"]:
        key = m["act"],m["floor"],m["seat"]
        move = m["move"]
        if move=="CHOOSE_OPTION/REST_OPTION/SMITH":
            pending[key] = [m["step"],[]]
        elif key in pending:
            step,picks = pending[key]
            if m["kind"]=="CARD_SELECT" and move.startswith("SELECT_CARD/"):
                picks.append(move.split("/")[1].split("+")[0])
            else:
                if m["kind"]=="CARD_SELECT" and move=="CONFIRM_SELECTION" and len(picks)==1:
                    result[step] = picks[0]
                pending.pop(key)
    return result


def details(m,text):
    move = m["move"]
    pieces = move.split("/")
    if move.startswith("PICK_OFFER_CARD/"):
        name,_,level = pieces[1].partition("+")
        return "拿到"+text("cards",name)+("+" if level and level!="0" else "")
    if move.startswith("CHOOSE_OPTION/REST_OPTION/"):
        delta = m["after_hp"]-m["hp"]
        return CAMP.get(pieces[-1],"使用营火")+(f"（恢复 {delta}）" if delta>0 else "")
    if move.startswith("CHOOSE_OPTION/SHOP_ENTRY/"):
        cost = m["gold"]-m["after_gold"]
        return ITEM.get(pieces[-1],"购物")+(f"（{cost} 金）" if cost>0 else "")
    if move.startswith("CHOOSE_OPTION/CARD_REWARD_ALT/SKIP"):
        return "点击跳过"
    return ""


STYLE = """
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#20392f;background:#f2f4ef}
*{box-sizing:border-box}body{margin:0}main{max-width:1010px;margin:auto;padding:22px}
header{background:#143b30;color:#fbfffb;padding:28px 34px;border-radius:16px}
h1{font-size:clamp(22px,4vw,37px);margin:14px 0 8px}h2{margin:30px 0 10px}
p{line-height:1.7;margin:6px 0}small,footer{font-size:13px;color:#547064;line-height:1.8}
header small{color:#bbead5}header p{color:#e0f1e6}.pale{color:#5d7369}
.panel{margin:12px 0 18px;padding:17px 20px;background:white;border-radius:12px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}
button{font:inherit;padding:7px 14px;border-radius:18px;border:1px solid #ced9d3;background:#fff;color:#294236;cursor:pointer}
button[aria-pressed="true"]{background:#23634a;color:#fff;border-color:#23634a}
ol{list-style:none;margin:0;padding:0}li{padding:14px 18px;margin-bottom:7px;border-radius:11px;background:white;break-inside:avoid}
li.boss{border-left:4px solid #bd8227;background:#fff9ed}li.loss{border-left:4px solid #ba543a;background:#fff3ed}
.line{display:grid;grid-template-columns:78px minmax(0,1fr) auto;align-items:start;gap:10px}
strong,.meta,.panel{overflow-wrap:anywhere}
.num{font-weight:600;color:#557665}.hp{font-variant-numeric:tabular-nums;white-space:nowrap}
strong{color:#15563c}.loss strong{color:#992d1c}.meta{padding-left:88px;color:#5b695f;font-size:14px}
footer{overflow-wrap:anywhere;margin-top:20px}code{font-family:monospace}
@media(max-width:640px){main{padding:12px}header{padding:20px}.line{grid-template-columns:56px minmax(0,1fr)}.meta{padding-left:0}.hp{grid-column:2;white-space:normal}}
@media print{nav{display:none}body{background:white}li[hidden]{display:block!important}header,header small,header p{color:#16221c}}
"""


def render(r,pck,key,text=None):
    if text is None:
        text = titles(r,pck)
    title = f"第 {r['highest_floor']} 层 · "+("整局胜利" if r["result"]=="win" else
        "止步第"+("一二三"[r["highest_act"]-1])+"幕"+ROOM.get(r["final_action"]["room"],""))
    split = {"train":"训练库样本","dev":"开发集样本","test":"留出测试样本"}[r["split"]]
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             f'<title>{title} · {r["seed"]}</title><style>{STYLE}</style><main><header>',
             f'<small>标准 A10　/　双静默猎手　/　{split}　/　{escape(key)}</small><h1>{title}</h1>',
             f'<p>种子 <code>{r["seed"]}</code>　·　赢下 {r["fights_won"]} 战　·　击败 {r["elites_won"]} 组精英'
             f'　·　确认用药 {len(r["confirmed_use"])} 次　·　共 {r["steps"]} 步</p></header>']
    bosses = [f for f in r["fights"] if f["room"]=="Boss"]
    if bosses:
        parts.append('<div class="panel">')
        for f in bosses:
            foes = labels(text("monsters",k) for k in f["enemies"])
            verdict = "打赢" if f["status"]=="won" else "落败" if f["status"]=="loss" else "离开"
            parts.append(f'<p><strong>第 {f["floor"]} 层 · {foes}</strong>　入场血量 {pair(f["hp"])}，'
                         f'{f["rounds"]} 回合后{verdict}，结束时 {pair(f["end_hp"])}。</p>')
        parts.append('</div>')
    parts.extend(['<p class="pale">血量按猎手甲 / 猎手乙排列。战斗显示入场到结算，其他楼层显示到达时血量。</p>',
                  '<nav><button data-filter="all" aria-pressed="true">全部楼层</button>'
                  '<button data-filter="fight" aria-pressed="false">只看战斗</button>'
                  '<button data-filter="boss" aria-pressed="false">只看首领</button>'
                  '<button data-filter="choice" aria-pressed="false">选牌、商店与休息处</button></nav>'])
    menus,fights = defaultdict(list),defaultdict(list)
    confirmed = confirmed_upgrades(r)
    for m in r["menu"]:
        item = details(m,text)
        if m["step"] in confirmed:
            item = "确认升级「"+text("cards",confirmed[m["step"]])+"」"
        if item:
            menus[m["act"],m["floor"],m["seat"]].append(item)
    for f in r["fights"]:
        fights[f["act"],f["floor"]].append(f)
    current = 0
    for floor in r["floors"]:
        a,n = floor["act"],floor["floor"]
        if current!=a:
            parts.append(("</ol>" if current else "")+f'<h2>第{"一二三"[a-1]}幕 · {text("acts",floor["region"])}</h2><ol>')
            current = a
        if floor["room"]=="Map" and not fights[a,n]:
            continue
        entries = fights[a,n] or [None]
        for i,f in enumerate(entries):
            tags,extra = [],[]
            kind = ROOM.get(floor["room"],"房间")
            name = labels(text("events",e) for e in floor["events"]) or kind
            health = pair(floor["hp"])
            if f:
                tags.append("fight")
                if f["room"]=="Boss":
                    tags.append("boss")
                if f["status"]=="loss":
                    tags.append("loss")
                outcome = {"won":"胜","loss":"败","departed":"离开"}.get(f["status"],"结束")
                name = f'{ROOM.get(f["room"],"战斗")} · '+labels(text("monsters",k) for k in f["enemies"])
                health = f'{pair(f["hp"])}　→　{pair(f["end_hp"])}'
                used = [sum(f["step"]<=j<f["end"] and seat==s for j,seat in r["confirmed_use"]) for s in (0,1)]
                extra.append(f'{outcome} · {f["rounds"]} 回合　打牌 {pair(f["cards"])} 张　用药 {pair(used)} 次')
                if f["first_down"]:
                    x = f["first_down"]
                    extra.append(f'第 {x["round"]} 回合，猎手{"和".join(POSITION[u] for u in x["indices"])}先倒下。')
                if f["last_action"].startswith("PLAY_CARD/"):
                    who = POSITION[r["moves"][f["end"]-1][1]]
                    extra.append(f'最后一次动作是猎手{who}打出「{text("cards",f["last_action"].split("/")[1])}」。')
            if not i:
                for seat in (0,1):
                    items = menus[a,n,seat]
                    if items:
                        tags.append("choice")
                        extra.append(f"猎手{POSITION[seat]}　"+labels(items))
            parts.append(f'<li class="{" ".join(dict.fromkeys(tags))}"><div class="line"><span class="num">{n} 层</span>'
                         f'<strong>{name}</strong><div class="hp">{health}</div></div>')
            parts.extend(f'<p class="meta">{s}</p>' for s in extra)
            parts.append("</li>")
    parts.append(f'</ol><footer>来源为本机完整队局，单步贪心，未进行真实联机。战斗按开场敌人命名。'
                 '“点击跳过”是菜单动作，奖励窗口可能再次打开。结束动作记录只表示最后一次被接受的输入。'
                 f'<br>索引 {r["index"]}　轨迹摘要 <code>{r["trace"]}</code></footer></main>')
    parts.append("""<script>
for (const button of document.querySelectorAll('button')) button.onclick=()=>{
  for (const b of document.querySelectorAll('button')) b.setAttribute('aria-pressed',String(b===button))
  const tag=button.dataset.filter
  for(const el of document.querySelectorAll('li')) el.hidden=tag!=='all'&&!el.classList.contains(tag)
}
</script></html>""")
    return "\n".join(parts)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--split",choices=("train","dev","test"),required=True)
    p.add_argument("--size",type=int,default=128)
    p.add_argument("--key",default="merged")
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--pck",type=Path,required=True)
    args = p.parse_args()
    row = find(args.out,args.split,args.key,args.size,args.index)
    page = render(row,args.pck,args.key)
    dest = args.out/"stories"/f"{args.split}-{args.key}-{row['seed']}.html"
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(page,encoding="utf-8")
    print("OK",row["trace"],dest)
