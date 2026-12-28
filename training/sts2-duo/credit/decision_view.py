"""Turn saved native replays into local, audited score examples. No training or search."""
from base import HOME,OUT,PLAN,REPS,require,load,dump,FAMILIES,scope,sha,GATE,PICK,ROUTE
from records import read_rows
from effects import table
from audit_two import reconcile
import math


# Display only. Names checked in the local 0.115.0 zh-Hans language tables.
# Nothing from this module is imported by the actor, sampler or optimizer.
NAMES = dict(ACCURACY="精准",BACKFLIP="后空翻",DAGGER_THROW="投掷匕首",DEADLY_POISON="致命毒药",
             ESCAPE_PLAN="逃脱计划",FADE="消影",FLICK_FLACK="翻越撑击",INFINITE_BLADES="无尽刀刃",
             LEADING_STRIKE="先制打击",POISONED_STAB="带毒刺击",POWER_POTION="能力药水",
             PREPARED="早有准备",REFLEX="本能反应",REGEN_POTION="再生药水",SKILL_POTION="技能药水",
             SLICE="切割",STRIKE_SILENT="打击",SWIFT_POTION="迅捷药水")


def label(s):
    if s.startswith(PICK):
        name,_,level=s[len(PICK):].partition("+")
        return "拿 "+NAMES.get(name,name)+("+"+level if level not in ("0","") else "")
    if s.startswith(ROUTE):
        _,kind,target = s.split("/",2)
        t = {"Monster":"普通战","Unknown":"未知","RestSite":"休息处","Shop":"商店",
             "Elite":"精英","Treasure":"宝箱"}.get(kind,kind)
        return f"投票 {t} ({target})"
    if s.startswith("DISCARD_POTION/"):
        name=s.split("/",1)[1]
        return "丢弃 "+NAMES.get(name,name)
    return {GATE:"打开卡牌奖励","PROCEED":"继续","CHOOSE_OPTION/REWARD_ITEM/Gold":"拿金币",
            "CHOOSE_OPTION/REWARD_ITEM/Potion":"拿药水",
            "CHOOSE_OPTION/CARD_REWARD_ALT/SKIP":"跳过"}.get(s,s)


def probabilities(z):
    a = [math.exp(v-max(z)) for v in z]
    return [p/sum(a) for p in a]


def scores(item,out):
    g = load(item)
    r = g["row"]
    name = g["case"]
    trial = out/"eval"/g["method"]/name
    ref = load(trial/"done.json")
    require(ref["rows_sha256"]==sha(trial/"rows.json") and ref["ema"]==g["ema"] and
            g["prior"]==PLAN["prior_actor"] and g["type"]=="replay" and g["calibrated_delta"] is None and
            g["counters"]==reconcile(item.parent/"hosts",[r]),"replay mismatch")
    saved = read_rows(trial/"rows.json")[r["index"]-PLAN["preview"]]
    require(all(saved[k]==r[k] for k in ("seed","menu","trace","result","starts","end_hp","method")) and
            name.split("-")[0] in ("mc_h","paired_h") and g["method"]==r["method"],"example drift")
    groups = []
    for entry,(i,f,lp,base) in zip(g["details"],r["targets"],strict=True):
        m = r["menu"][i]
        code,active = scope(m["kind"],m["choices"])
        require(entry["menu"]==i and f==code and entry["family"]==FAMILIES[f] and
                entry["seat"]==m["seat"] and entry["selected"]==m["selected"] and
                entry["choices"]==m["choices"] and entry["unchanged_head"]==base,"mismatched example")
        old = entry["prior_with_count"]
        extra = entry["residual"]
        new = [a+b for a,b in zip(old,extra,strict=True)]
        o,p = probabilities(old),probabilities(new)
        j = m["selected"]
        require(abs(math.log(p[j])-lp)<1.e-6 and all(abs(u-v)<1.e-7 for u,v in
                zip(p,entry["softmax"],strict=True)),"incorrect probabilities")
        if g["method"]=="greedy":
            require(base==max(range(len(old)),key=old.__getitem__) and
                    j==max(range(len(new)),key=new.__getitem__),"argmax mismatch")
        data = []
        for k,(c,a,h) in enumerate(zip(m["choices"],active,entry["repeats"],strict=True)):
            require(a or extra[k]==0.,"changed an out-of-scope score")
            data.append(dict(action=c,label=label(c),active=a,prior=old[k],delta=extra[k],final=new[k],
                             prior_mass=o[k],mass=p[k],previous=int(h),old_choice=(k==base),taken=(k==j)))
        groups.append(dict(index=i,seat=m["seat"]+1,floor=m["floor"],family=FAMILIES[f],options=data))
    return dict(index=r["index"],seed=r["seed"],case=name,method=r["method"],outcome=r["result"],
                hp=r["end_hp"],trace=r["trace"],groups=groups)


def gather(out=OUT,dest=None):
    directory = (HOME/"results" if out.resolve()==OUT.resolve() else out)/"replays"
    files = sorted(directory.glob("*/game.json"))
    if not files:
        return []
    examples = sorted((scores(p,out) for p in files),
                      key=lambda x:(x["method"],x["index"],not x["case"].startswith("paired_h")))
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        rows = []
        for ex in examples:
            for m in ex["groups"]:
                for k,d in enumerate(m["options"]):
                    rows.append(dict(case=ex["case"],method=ex["method"],index=ex["index"],seed=ex["seed"],
                                result=ex["outcome"],menu=m["index"],floor=m["floor"],seat=m["seat"],
                                family=m["family"],position=k,**d))
        table(dest/"replay-scores.csv",rows)
    return examples


if __name__=="__main__":
    ex = gather()
    print("Verified",len(ex),"replays,",sum(len(v["groups"]) for v in ex),"trainable prompts")
