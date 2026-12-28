"""Recompute behavioral diagnostics from native evidence, with no model calls or training access."""
from campaign import *
from platform_duo import read_rows
from merge_duo import portable,aggregate
from compare_scores import confirmed,simplified
from analyze import check
from statistics import mean,median
from collections import defaultdict
import argparse


def read_games(root,key,mode,split):
    folder=root/"eval"/split/mode/key
    obj=confirmed(load(folder/"scores.json"))
    sig=obj["identity"]
    require(sig["key"]==key and sig["mode"]==mode and sig["split"]==split,"misplaced evaluation")
    stem=f"{key}-{mode}-{split}-00-of-01"
    require(obj==aggregate([load(folder/f"{stem}.json")]),"different accepted scores")
    counts=Counter()
    steps=0
    for start in range(0,len(obj["rows"]),32):
        mark=load(folder/f"{stem}-{start:03}.ok")
        require(mark["identity"]==sig and mark["dist"]==obj["builds"][0] and
                Path(mark["dir"]).name==mark["dir"] and mark["dir"].startswith(stem+"-"),"wrong block")
        block=folder/mark["dir"]
        require(sha(block/"traces.jsonl.gz")==mark["traces"] and
                sha(block/"native/counters.json")==mark["counts"],"changed evaluation block")
        rows=read_rows(block/"traces.jsonl.gz")
        require([portable(r) for r in rows]==obj["rows"][start:start+32],"trace digest mismatch")
        for j,c in enumerate(load(block/"native/counters.json")):
            games=[r for r in rows if r["worker"]==j]
            log=(block/"native"/f"host-{j}.log").read_text(encoding="utf-8-sig",errors="replace")
            require(c["mode"]==mode and c["teams"]==len(games)==len({r["episode"] for r in games})
                    and c["wins"]==sum(g["result"]=="win" for g in games) and
                    c["decisions"]==sum(g["steps"] for g in games) and "serve done: exit 0" in log
                    and ("DREAD MODE" in log)==(mode=="Dread") and "; manual gold; wire round trip" in log,
                    "native counters or modes")
            counts.update({k:v for k,v in c.items() if k!="mode"})
        require(mark["speed"]["events"]==sum(r["steps"] for r in rows),"policy call count")
        for r in rows:
            check(r)
            require(r["split"]==split and r["mode"]==mode and r["method"]=="greedy" and not r["retry"]
                    and r["ascension"]==10 and r["characters"]==PLAN["seats"] and r["age"]==0
                    and r["accepted"]==r["steps"]==len(r["latency_us"]) and not r["prefix_actions"],
                    "invalid inference")
            yield r
        steps+=mark["speed"]["events"]
    require(dict(counts)==obj["native"] and obj["report"]["events"]==steps,"evaluation not reconciled")


def pct(v):
    return v[0]/v[1] if v[1] else None


def quantiles(values):
    data=sorted(values)
    return [data[round((len(data)-1)*p)] for p in (.50,.95,.99)] if data else []


def team(r):
    f=r["fights"]
    menu=r["menu"]
    c=Counter()
    for m in menu:
        k,x=m["kind"],m["move"]
        require(m["options"][m["selected"]]==x and m["n"]==len(m["options"]),"menu receipt")
        if k=="SHOP" and x.startswith("CHOOSE_OPTION/SHOP_ENTRY/"):
            c["shop"]+=1
            c["shop_gold"]+=max(0,m["gold"]-m["after_gold"])
            c["buy_"+x.split("/")[-1].lower()]+=1
        if k=="REWARD":
            for tag in ("Gold","Potion","Card","Relic"):
                option="CHOOSE_OPTION/REWARD_ITEM/"+tag
                c["take_"+tag.lower()]+=int(x==option)
                c["left_"+tag.lower()]+=int(x=="PROCEED" and option in m["options"])
        if x.startswith("CHOOSE_OPTION/REST_OPTION/") and k=="REST":
            c["rest"]+=1
            c[x.split("/")[-1].lower()]+=1
        if x.startswith("CHOOSE_OPTION/TREASURE_RELIC/"):
            c["treasure"]+=1
        if x.startswith("TRAVEL/"):
            c["travel"]+=1
            c["travel_"+x.split("/")[1]]+=1
        c["pick"]+=int(x.startswith("PICK_OFFER_CARD/"))
        c["menu_use"]+=int(x.startswith("USE_POTION/"))
        c["menu_discard"]+=int(x.startswith("DISCARD_POTION/"))
        c["repeat"]+=int(m["chosen_before"]>0)
    c["energy_left"]=sum(sum(b["energy_at_end"]) for b in f)
    c["rounds"]=sum(b["rounds"] for b in f)
    c["bottle_battle"]=sum(sum(b["potions"]) for b in f)
    # The pinned 0.115.0 wire protocol encodes USE_POTION as 4 and DISCARD_POTION as 5.
    c["battle_discard"]=sum(r["moves"][j][2]==5 for b in f for j in range(b["step"],b["end"]))
    c["total_discard"]=c["battle_discard"]+c["menu_discard"]
    c["boss_use"]=sum(sum(b["potions"]) for b in f if b["room"]=="Boss")
    c["elite_use"]=sum(sum(b["potions"]) for b in f if b["room"]=="Elite")
    require(c["total_discard"]==sum(m[2]==5 for m in r["moves"]) and
            c["bottle_battle"]+c["menu_use"]==sum(m[2]==4 for m in r["moves"]),"unreconciled potion action")
    c["cards"]=sum(sum(b["cards"]) for b in f)
    c["early_loss"]=sum(sum(b["hp"])-sum(b["end_hp"]) for b in f[:3])
    c["early_n"]=min(3,len(f))
    c["fights"]=len(f)
    c["first_three"]=int(r["fights_won"]>=3)
    c["first"]=int(r["fights_won"]>=1)
    c["f4_reached"]=int(len(f)>=4)
    c["f4_death"]=int(len(f)>=4 and f[3]["status"]=="loss")
    c["elite_reached"]=int(any(b["room"]=="Elite" for b in f))
    c["boss_reached"]=int(any(b["room"]=="Boss" for b in f))
    c["any_down"]=int(any(b["first_down"] is not None for b in f))
    return dict(**simplified(portable(r)),**c)


def battle_row(b,i,r):
    return dict(index=r["index"],seed=r["seed"],number=i,room=b["room"],floor=b["floor"],act=b["act"],
        lineup="+".join(sorted(b["enemies"])),hp=sum(b["hp"]),max_hp=sum(b["max_hp"]),
        health=sum(b["hp"])/max(1,sum(b["max_hp"])),end_hp=sum(b["end_hp"]),rounds=b["rounds"],
        potions=sum(b["potions"]),energy=sum(b["energy_at_end"]),cards=sum(b["cards"]),win=int(b["status"]=="won"),
        loss=int(b["status"]=="loss"),down=int(b["first_down"] is not None))


def battle_rate(rows):
    return dict(n=len(rows),wins=sum(b["win"] for b in rows),losses=sum(b["loss"] for b in rows),
                mean_hp=mean(b["health"] for b in rows) if rows else None,
                mean_net_loss=mean(b["hp"]-b["end_hp"] for b in rows) if rows else None,
                potions=sum(b["potions"] for b in rows))


def diagnostic(games):
    trials=[]
    fights=[]
    lag=[]
    actions=[0,0]
    coverage=Counter()
    reasons=Counter()
    priorities=[[],[]]
    totals=Counter()
    for r in games:
        result=team(r)
        trials.append(result)
        priorities[r["priority"]].append(result)
        totals.update({k:v for k,v in result.items() if type(v) is int and k not in ("index","priority")})
        fights.extend(battle_row(b,i+1,r) for i,b in enumerate(r["fights"]))
        lag.extend(r["latency_us"])
        coverage.update(r["prompts"])
        for j in range(2):
            actions[j]+=sum(x[j] for x in r["actions"])
        if r["result"]=="loss":
            last=r["fights"][-1] if r["fights"] and r["final_action"]["combat"] else None
            reasons["+".join(sorted(last["enemies"])) if last else "outside/"+r["final_action"]["kind"]]+=1
    require(sum(actions)==len(lag)==totals["steps"],"seat actions")
    rates={k:battle_rate([b for b in fights if b["room"]==k]) for k in ("Monster","Elite","Boss")}
    for n in (1,2,3,4,5,6):
        g=[b for b in fights if b["number"]==n]
        rates[f"battle{n}"]=battle_rate(g)
        if n in (3,4):
            for kind in ("Monster","Elite","Boss"):
                rates[f"battle{n}_{kind}"]=battle_rate([b for b in g if b["room"]==kind])
            for lo,hi in ((0,.3),(.3,.5),(.5,.7),(.7,2)):
                rates[f"battle{n}_hp{int(lo*100)}"]=battle_rate([b for b in g if lo<=b["health"]<hi])
    return dict(n=len(trials),summary=dict(totals),latency_us_p50_p95_p99=quantiles(lag),seats=actions,
        first_priority=[dict(teams=len(lane),wins=sum(v["win"] for v in lane),
                        mean_floor=mean(v["floor"] for v in lane) if lane else None) for lane in priorities],
        coverage=dict(coverage),last_encounter=dict(reasons.most_common()),rates=rates),trials,fights


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--mode",choices=MODES,default="Standard")
    p.add_argument("--split",choices=("dev","test"),default="dev")
    p.add_argument("--result",type=Path,required=True)
    a=p.parse_args()
    parse(a.model)
    require(not a.result.exists(),"provide a new diagnostic path")
    d,_,_=diagnostic(read_games(a.out,a.model,a.mode,a.split))
    a.result.parent.mkdir(exist_ok=True,parents=True)
    dump(a.result,d)
    print("PASS",a.model,a.mode,a.split,d["n"],d["summary"]["steps"],"fourth battle",d["rates"]["battle4"])


if __name__=="__main__":
    main()
