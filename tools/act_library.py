"""Build a private, searchable index of the paired local step readers, without copying game text to git."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path

from act_base import ROOT,require,headroom
from act_followup_book import LABEL,KIND,detail_name,cases,sources

VERBS = {"PLAY_CARD":"打出","USE_POTION":"使用","DISCARD_POTION":"丢弃","END_TURN":"结束回合",
         "PICK_OFFER_CARD":"拿牌","SELECT_CARD":"选择","PROCEED":"继续","CONFIRM_SELECTION":"确认选择"}
MENU = {"HEAL":"休息","MEND":"帮助队友","SMITH":"升级","SKIP":"跳过","Gold":"拿金币","Potion":"拿药水",
        "Card":"查看卡牌","Relic":"拿遗物","POTION":"买药水","COLORLESS_CARD":"买无色牌",
        "CHARACTER_CARD":"买角色牌","RELIC":"买遗物","CARD_REMOVAL":"删牌"}
ROOM = {"REWARD":"战后奖励","CARD_REWARD":"选牌","SHOP":"商店","REST":"休息处",
        "MAP":"地图","EVENT":"事件","CARD_SELECT":"选牌","TREASURE":"宝箱"}
TOPICS = {"no-extra":"关两项增量","potions-only":"只加药水","offers-only":"只加选牌",
          "rest-combat":"原路线＋休息处＋专训","vs-early":"新路线＋休息处＋专训",
          "ready-deck":"已改练选牌","deck-B":"重练一幕首领","deck-E":"再练二幕开头",
          "joined":"整备","new-rest":"整备＋休息处","new-route":"整备＋路线","joint":"新路线和休息处",
          "vs-elite":"再练两种精英","vs-boss":"再练两种首领","joined-combat":"整备＋专训"}


def pick(s):
    return s["options"][s["selected"]]


def title(names,group,key):
    return names.get(group,{}).get(key,key)


def fight(names,enemies):
    count = Counter(title(names,"monsters",v) for v in enemies)
    return "、".join(k+(f" ×{n}" if n>1 else "") for k,n in count.items())


def action(steps,pos,names):
    s = steps[pos]
    item = pick(s)
    kind = item["verb"]
    labels = item["label"].split("/")
    if kind=="TRAVEL":
        return f"投票去{KIND.get(labels[1],labels[1])}（{labels[2]}）"
    if kind=="CHOOSE_OPTION":
        k = labels[-1]
        desc = MENU.get(k,"选择 "+k)
        if k=="SMITH" and labels[1]=="REST_OPTION":
            # Report a card only for the same seat's one-card selection and confirmation.
            follow = []
            for v in steps[pos+1:]:
                if (v["act"],v["floor"])!=(s["act"],s["floor"]):
                    break
                if s["seat"]==v["seat"]:
                    if v["kind"]!="CARD_SELECT":
                        break
                    follow.append(pick(v))
                    if follow[-1]["verb"]=="CONFIRM_SELECTION":
                        break
            if (len(follow)==2 and follow[0]["verb"]=="SELECT_CARD" and follow[0].get("card") and
                    follow[-1]["verb"]=="CONFIRM_SELECTION"):
                desc += "「"+title(names,"cards",follow[0]["card"])+"」"
        if k=="HEAL" and s["hp_after"][s["seat"]]>s["hp"][s["seat"]]>=0:
            desc += f"（恢复 {s['hp_after'][s['seat']]-s['hp'][s['seat']]} 点）"
    else:
        desc = VERBS.get(kind,kind)
        if item.get("card"):
            level = item.get("upgrade",0)
            key = item["card"]
            phase = "@6" if level>=6 else "@3" if level>=3 else ""
            label = names.get("cards",{}).get(key+phase,title(names,"cards",key))
            desc += "「"+label+(f"+{level}" if level else "")+"」"
        if item.get("potion"):
            desc += "「"+title(names,"potions",item["potion"])+"」"
    if item.get("item"):
        group,key = item["item"]
        desc += "「"+title(names,group+"s",key)+"」"
    if item.get("price",-1)>0:
        desc += f"（{item['price']} 金）"
    target = item.get("target")
    if target:
        desc += " → "+(title(names,"monsters",target["id"])+f" #{target['pos']+1}" if target["foe"]
                       else "猎手"+"甲乙"[target["seat"]])
    return desc


def divergence(a,b):
    for i,(l,r) in enumerate(zip(a,b)):
        require(l["step"]==r["step"]==i and all(l[k]==r[k] for k in
                ("seat","act","floor","kind","combat","round","hp","block","energy","gold","enemies")) and
                [o["native"] for o in l["options"]]==[o["native"] for o in r["options"]],"unequal opening")
        if pick(l)["native"]!=pick(r)["native"]:
            return i
    require(len(a)==len(b),"broken common prefix")
    return None


def ref(run,scored,key):
    g = run["game"]
    require(run["model"]==key and run["split"]=="test" and
            all(g[t]==scored[t] for t in ("index","seed","trace","floor","steps")) and
            g["steps"]==len(run["steps"]) and g["wins"]==scored["battles"] and
            (int(g["act"]>=2),int(g["act"]>=3),g["clear"])==(scored["enter"],scored["act3"],scored["win"]),
            "unrecognized local replay")


def preview(page,which,i,x,y,groups,tags):
    marker = '<script type="application/json" id="data">'
    require(page.count(marker)==1,"unknown step viewer")
    data = json.loads(page.split(marker)[1].split("</script>",1)[0])
    left,right = data["runs"]
    names = data["names"]
    a,b = groups[x][i],groups[y][i]
    ref(left,a,x)
    ref(right,b,y)
    require(a["seed"]==b["seed"],"different starts")
    j = divergence(left["steps"],right["steps"])
    require((j is None)==(a["trace"]==b["trace"]),"unmatched decision")
    if j is None:
        moment = "整局选择相同"
    else:
        s = left["steps"][j]
        where = (fight(names,[v["id"] for v in s["enemies"]])+" · 第 "+str(s["round"])+" 回合"
                 if s["combat"] else ROOM.get(s["kind"],s["kind"]))
        hp = " 和 ".join(str(t) if t>=0 else "未知" for t in s["hp"])
        moment = (f"第 {j+1} 步 · 第 {s['act']} 幕 · 全局第 {s['floor']} 层 · "+where+
                  " · 猎手"+"甲乙"[s["seat"]]+"行动 · 甲乙生命分别为 "+hp)
    sides = []
    for key,r,run in ((x,a,left),(y,b,right)):
        end = ("通关" if r["win"] else "止于"+fight(names,r["last_enemy"].split("+"))
               if r["last_enemy"] else "战斗外结束")
        stage = ("进入三幕" if r["act3"] else "二幕连胜两战" if r["both2"] else
                 "进入二幕" if r["enter"] else "见到首领" if r["boss"] else "未见首领")
        sides.append(dict(key=key,name=TOPICS[key],floor=r["floor"],detail=f"{r['battles']} 胜 · {stage} · {end}",
                          act=action(run["steps"],j,names) if j is not None else "相同选择"))
    return dict(which=which,i=i,seed=a["seed"],moment=moment,tags=" · ".join(tags),sides=sides,
                enter=b["enter"]-a["enter"],early=b["both2"]-a["both2"],far=max(a["floor"],b["floor"]),
                gap=abs(a["floor"]-b["floor"]),file=detail_name(i,x,y))


def article(case,folder):
    c = case
    which,i = c["which"],c["i"]
    local = folder/which
    out = [f'<article data-panel="{which}" data-id="{i}" data-enter="{c["enter"]}" data-early="{c["early"]}" '
           f'data-gap="{c["gap"]}" data-far="{c["far"]}">',
           f'<div class="meta"><b>{LABEL[which]}　#{i}</b><code>{escape(c["seed"])}</code></div>',
           f'<h2>{escape(c["tags"])}</h2><p class="where">{escape(c["moment"])}</p><div class="pair">']
    for who,r in zip(("原策略","替换后"),c["sides"],strict=True):
        out += [f'<section><p class="meta">{who} · {escape(r["name"])}<small>{escape(r["key"])}</small></p>',
                f'<h3>{escape(r["act"])}</h3><p><strong>第 {r["floor"]} 层</strong>　{escape(r["detail"])}</p>']
        path = f'{i}-{r["key"]}.html'
        if (local/path).is_file():
            out.append(f'<a href="{which}/{path}">看{who}的逐层记录</a>')
        out.append("</section>")
    out += ['</div>',f'<a class="replay" href="{which}/{c["file"]}#fork">逐步对照两局　↗</a></article>']
    return "\n".join(out)


def render(all_cases,folder):
    require(all_cases,"no selected examples")
    options = "".join(f'<option value="{k}">{t}</option>' for k,t in LABEL.items()
                      if any(v["which"]==k for v in all_cases))
    rows = "\n".join(article(c,folder) for c in sorted(all_cases,key=lambda c:(-c["far"],-c["gap"],c["i"])))
    template = (Path(__file__).with_suffix(".html")).read_text(encoding="utf8")
    return template.replace("@@OPTIONS@@",options).replace("@@CARDS@@",rows)


def build(a):
    folder = a.out/"stories"
    records = []
    for k in a.parts:
        headroom(a.out)
        group = sources(k)[2]
        selected = cases(group,k)
        for (i,x,y),tags in selected.items():
            path = folder/k/detail_name(i,x,y)
            records.append(preview(path.read_text(encoding="utf8"),k,i,x,y,group,tags))
        print("PASS",k,len(selected),"reviewed pairs",flush=True)
    page = render(records,folder)
    target = folder/"matchups.html"
    if not a.check:
        target.write_text(page,encoding="utf8",newline="\n")
    require(target.read_text(encoding="utf8")==page,"stale local index")
    print("PASS",len(records),"pairs",target)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts",choices=tuple(LABEL),nargs="+",default=list(LABEL))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    require(len(a.parts)==len(set(a.parts)),"duplicate parts")
    build(a)
