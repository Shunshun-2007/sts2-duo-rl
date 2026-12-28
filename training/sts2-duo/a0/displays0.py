"""Build stand-alone HTML documents. No network, third party scripts or host process required."""
from compare0 import *
import json

CN={"baseline":"原模型","focus":"完整训练","uniform":"不加权","no_status":"不输入新增状态",
    "old_economy":"冻结资源分支","old_combat":"冻结战斗分支","win_only":"仅通关奖励",
    "restricted":"仅修正金币与遗物","off_reward":"撤回战后奖励修正","off_treasure":"撤回宝箱修正",
    "off_rest":"撤回休息处修正","off_shop":"撤回商店修正","mask_status":"遮蔽新增状态",
    "off_economy":"撤回资源分支","off_combat":"换回旧战斗分支",
    "scoped_fit":"训练期限定 · 防护 1.6","guard_equal":"训练期限定 · 防护 1.0"}
TAGS={"deepest":"新模型最远","old_best":"原模型最远","gain":"楼层增幅最大","loss":"楼层降幅最大",
      "elite":"新赢精英","non_end":"末步非结束回合","diagnostic":"本机复盘"}
SPLIT={"test":"主留出","dev":"开发集","confirm":"独立复验","diagnostic":"诊断局","refine":"防护权重复验"}


def title(name):
    if name in CN:
        return CN[name]
    base,rep=name.rsplit("-",1)
    return f"{CN[base]} · {rep}"


def embed(path,template,items):
    body=(HOME0/template).read_text(encoding="utf-8")
    literal=json.dumps(items,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    literal=literal.replace("<",r"\u003c").replace("\u2028",r"\u2028").replace("\u2029",r"\u2029")
    require(body.count("<!--DATA-->")==1,"template data tag")
    path.write_text(body.replace("<!--DATA-->",literal),encoding="utf-8",newline="\n")


def timeline(path,cases,names,single=False):
    stripped=[]
    for row in cases:
        steps=[]
        for step in row["steps"]:
            basic={k:v for k,v in step.items() if k not in ("options","family","group")}
            basic["options"]=[{k:v for k,v in a.items() if k not in ("verb_id","verb")} for a in step["options"]]
            steps.append(basic)
        stripped.append(dict(split=row["split"],model=row["model"],title=title(row["model"]),
                  tags=[TAGS[t] for t in row["tags"]],game=row["game"],steps=steps))
    stripped.sort(key=lambda x:(x["split"]!="test","新模型最远" not in x["tags"],x["game"]["index"],x["model"]=="baseline"))
    embed(path,"timeline.html",dict(runs=stripped,names=names,single=single,splits=SPLIT))


def dashboard(path,report,details,checks,risk):
    names=list(dict.fromkeys(k for group in report["panels"].values() for k in group))
    titles={k:title(k) for k in names+list(report["groups"])}
    fields=("index","seed","floor","wins","four","any_elite","a2","a3","clear","cause","last_move","steps","gold",
            "picks","potions","shop","left_gold","relic","boss_seen","elite_n")
    teams={split:{name:[[r[k] for k in fields] for r in gs] for name,gs in section.items()}
           for split,section in details.items()}
    data=dict(panels=report["panels"],groups=report["groups"],paired=report["comparisons"],names=titles,
              fields=fields,teams=teams,splits=SPLIT,main=MAIN,methods=list(ARMS),off=list(OFF),fix=FIX[0],
              validation=checks["checks"][MAIN]["fixed_states"],mutations=checks["mutations"],direct=report["direct"],
              risk=len(risk["cases"]),replicas=R,
              monitors=report["monitor"]+report["extra"]["monitor"],models=report["models"]+report["extra"]["models"],training=[
                {k:e[k] for k in ("name","epoch","n","steps","mean_wins","mean_floor","four","elite","clears",
                                 "combat_kl","menu_kl","samples_s")} for e in report["history"]+report["extra"]["history"]])
    embed(path,"dashboard.html",data)
