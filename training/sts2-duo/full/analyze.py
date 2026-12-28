"""Offline audit for frozen Standard A10 runs. Only the Python standard library."""
from protocol import (HOME,OUT,PLAN,CASE,QA,QA_IDS,label,Path,require,load,dump,digest,sha,verified,OLD,PRIOR,TRAIN,
                      skill_row,skill_score,wilson)
from runner import review,blocks,clean_game
from collections import Counter,defaultdict
from statistics import mean,median
from math import ceil
import csv
import json
import argparse

ACTS = (1,2,3)
KINDS = ("Monster","Elite","Boss","other_combat","outside")
RESULTS = {"win":"WIN","loss":"DEATH"}


def ratio(a,b):
    return a/b if b else None


def rate(w,n):
    require(0<=w<=n,"invalid fraction")
    return dict(n=n,count=w,rate=ratio(w,n),ci=list(wilson(w,n)) if n else None)


def quantile(counts,q):
    need = ceil(sum(counts.values())*q)
    for t,n in sorted(counts.items()):
        need -= n
        if need<=0:
            return t
    raise ValueError("no observations")


def distribution(xs):
    values = Counter(xs)
    return dict(n=len(xs),mean=mean(xs),median=median(xs),min=min(xs),max=max(xs),
                p10=quantile(values,.1),p90=quantile(values,.9),p95=quantile(values,.95),
                histogram={str(k):v for k,v in sorted(values.items())})


def check_qa(path,doc):
    meta = load(path/"summary.json")
    key = doc["interface"]
    require(sha(path/"summary.json")==doc["qa"] and meta["identity"]==key and meta["clean"]
            and len(QA_IDS)==meta["seeds"] and meta["replayed"]==4,"QA mismatch")
    jobs = [(label(QA[i]),i,"qa") for i in QA_IDS]
    a,x = review(path/"initial",key,jobs)
    b,y = review(path/"repeat",key,jobs[:4])
    require(x["counts"]==meta["before"] and y["counts"]==meta["repeat"] and
            all(clean_game(p)==clean_game(q) for p,q in zip(a[:4],b,strict=True))
            and all(r["result"] in RESULTS for r in a),"QA replay mismatch")
    for r in a:
        check(r)
    return meta


def check_extra_logging(path,doc):
    """The v1 QA panel predated saving menu alternatives and local balances."""
    old=path.parent/"qa-v1"
    if not old.exists() or path.resolve()!=(HOME/"qa").resolve():
        return None
    ref=load(old/"summary.json")
    require(ref["clean"] and ref["identity"]==
        "4e209ce7d0bcc4cd98e9760380396bba421ab48a9a7ec6a4554e2f6401ae3931","old QA identity")
    total=Counter()
    for k,ids in (("initial",QA_IDS),("repeat",QA_IDS[:4])):
        tasks=[(label(QA[i]),i,"qa") for i in ids]
        before,bd=review(old/k,ref["identity"],tasks)
        after,ad=review(path/k,doc["interface"],tasks)
        require(bd["counts"]==ad["counts"],"extra logging changed work")
        for x,y in zip(before,after,strict=True):
            for m in y["menu"]:
                for f in ("hp","after_hp","gold","after_gold","options"):
                    del m[f]
            require(clean_game(x)==clean_game(y),"extra logging changed a trajectory")
        total.update(bd["counts"])
    return dict(previous=ref["identity"],current=doc["interface"],matched=total["teams"],counts=dict(total))


def check(r):
    """Check scheduling, action receipts, location, HP and native victory counters."""
    n = r["steps"]
    require(n==len(r["moves"])==sum(r["prompts"].values())==sum(map(sum,r["actions"])) and n>0
        and len(r["trace"])==64 and r["priority"]==r["index"]%2,"length or priority")
    if r["result"] in RESULTS:
        require(r["reason"]==RESULTS[r["result"]] and r["abort_code"]==0,"wrong terminal")
    else:
        require(r["result"] in ("cap","abort"),"unknown terminal")
    floors,fs = r["floors"],r["fights"]
    require(floors[0]["act"]==1 and floors[0]["step"]==0 and floors[0]["wins"]==[0,0,0] and
            r["highest_act"]==max(f["act"] for f in floors) and
            r["highest_floor"]==max(f["floor"] for f in floors) and
            set(f["act"] for f in floors)==set(range(1,1+r["highest_act"])) and
            r["highest_act"] in ACTS and r["terminal"]["act"]==r["highest_act"]
            and r["terminal"]["floor"]==floors[-1]["floor"]
            and all(f["step"]<g["step"] and f["act"]<=g["act"] for f,g in zip(floors,floors[1:])),
            "inconsistent reached floor/act")
    require(r["final_action"]["step"]==n-1 and len(r["hp"])==2
            and len(r["victories"])==r["fights_won"],"wrong end of run")
    require(len(r["menu"])==sum(r["actions"][1]) and
            sum(1 for row in r["moves"] if row[4]>1)==r["free"],"menu or action counts")
    seat_totals = Counter()
    for native,seat,verb,joint,legal in r["moves"]:
        require(native>=0 and seat in (0,1) and joint in (0,1) and legal>0,"invalid receipt")
        seat_totals[seat]+=1
    require(all(seat_totals[k]==r["actions"][0][k]+r["actions"][1][k] for k in (0,1)),"seat mismatch")
    times = set()
    for m in r["menu"]:
        idx = m["step"]
        require(0<=idx<n and idx not in times and r["moves"][idx][1]==m["seat"] and
                r["moves"][idx][4]==m["n"] and 0<=m["selected"]<m["n"],"menu mismatch")
        if m["kind"] in ("REST","CARD_REWARD","REWARD"):
            require(len(m["options"])==m["n"] and m["options"][m["selected"]]==m["move"],
                    "visible menu receipt changed")
        times.add(idx)
    wins = [0,0,0]
    receipts = set()
    for v in r["victories"]:
        require(0<v["step"]<=n and v["step"] not in receipts,"repeated victory")
        wins[0]+=1
        wins[1]+=int(v["room"]=="Elite")
        wins[2]+=int(v["room"]=="Boss")
        require(v["counters"]==wins,"native victory counters")
        receipts.add(v["step"])
    require(wins==[r["fights_won"],r["elites_won"],r["bosses_won"]],"terminal victory totals")
    for f in fs:
        require(0<=f["step"]<f["end"]<=n and f["end"]-f["step"]==sum(f["actions"])
                and (f["status"]=="won")== (f["end"] in receipts),"combat boundaries")
        ids = range(f["step"],f["end"])
        require(times.isdisjoint(ids) and sum(f["max_hp"])>0 and
                sum(r["moves"][i][1] for i in ids)==f["actions"][1],"reused combat action")
        times.update(ids)
    require(len(times)==n and all(sum(x["actions"][i] for x in fs)==r["actions"][0][i] for i in (0,1)),
            "incomplete timeline")
    if r["result"]=="loss" and r["final_action"]["combat"]:
        require(fs and fs[-1]["end"]==n and fs[-1]["status"]=="loss","combat death attribution")
    if r["result"]=="win":
        require(r["highest_act"]==3,"unexpected early WIN")
    return True


def outcome(r):
    if r["result"]!="loss":
        return r["result"]
    if not r["final_action"]["combat"]:
        return "outside"
    kind = r["fights"][-1]["room"]
    return kind if kind in KINDS[:3] else "other_combat"


def lineup(f):
    return "+".join(sorted(f["enemies"])) or "(empty)"


def low(f):
    return sum(f["hp"])*2<=sum(f["max_hp"])


def early(f):
    d = f["first_down"]
    return bool(d and d["step"]<f["end"] and len(d["indices"])==1)


def entrance(r,f):
    """Identify the last local votes, only if the committed coordinate matches."""
    if "coord" not in f:
        return "unmatched","",0
    key=",".join(map(str,f["coord"]))
    moves=[m for m in r["menu"] if m["step"]<f["step"] and m["act"]==f["act"] and
            m["move"].startswith("TRAVEL/")][-2:]
    if len(moves)!=2 or {m["seat"] for m in moves}!={0,1} or len({m["floor"] for m in moves})!=1:
        return "unmatched","",0
    found=[m for m in moves if m["move"].split("/")[-1]==key]
    if not found or len({m["move"].split("/")[1] for m in found})!=1:
        return "unmatched","",0
    node=found[0]["move"].split("/")[1]
    if all(m["family"]==-1 for m in moves) and len(found)==2:
        return "only_path",node,2
    if all(m["family"]==2 for m in moves):
        return ("fork_agree" if len(found)==2 else "fork_split"),node,len(found)
    return "ambiguous",node,len(found)


def path_summary(rows):
    by_key=defaultdict(list)
    fatal=Counter()
    for r in rows:
        for f in r["fights"]:
            mode,node,_ = entrance(r,f)
            by_key[(f["act"],f["room"],node,mode)].append(f)
            if f["room"]=="Elite" and f["status"]=="loss":
                fatal[mode]+=1
    splits=[dict(act=act,room=room,node=node,branch=mode,encounters=len(fs),
            deaths=sum(f["status"]=="loss" for f in fs),low_entry=sum(low(f) for f in fs),
            median_start_hp=median(sum(f["hp"]) for f in fs))
            for (act,room,node,mode),fs in sorted(by_key.items())]
    return dict(rows=splits,elite_losses=dict(fatal))


def act_results(rows):
    def reached(r,k):
        return r["highest_act"]>=k
    def cleared(r,k):
        return r["result"]=="win" or r["highest_act"]>k
    data=[]
    for a in ACTS:
        enter = [r for r in rows if reached(r,a)]
        n = len(enter)
        passed = sum(cleared(r,a) for r in enter)
        lost = sum(r["result"]=="loss" and not cleared(r,a) for r in enter)
        seen = sum(any(f["room"]=="Boss" and f["act"]==a for f in r["fights"]) for r in enter)
        dead = sum(outcome(r)=="Boss" and r["highest_act"]==a for r in enter)
        defeated = sum(any(v["room"]=="Boss" and v["act"]==a for v in r["victories"]) for r in enter)
        data.append(dict(act=a,reached=n,passed=passed,lost=lost,unresolved=n-lost-passed,
                    reach_rate=rate(n,len(rows)),conditional=rate(passed,n),cumulative=rate(passed,len(rows)),
                    boss_seen=seen,boss_loss=dead,beat_at_least_one_boss=defeated))
    require(sum(v["lost"] for v in data)==sum(r["result"]=="loss" for r in rows) and
            all(x["passed"]==y["reached"] for x,y in zip(data,data[1:])),"inconsistent act transitions")
    return data


def combat_stats(rows):
    combat = [f for r in rows for f in r["fights"]]
    records = defaultdict(list)
    rooms = defaultdict(list)
    for f in combat:
        records[f["act"],f["room"],lineup(f)].append(f)
        rooms[f["act"],f["room"]].append(f)
    def stats(items):
        losses = [f for f in items if f["status"]=="loss"]
        return dict(exposures=len(items),deaths=len(losses),
                victories=sum(f["status"]=="won" for f in items),
                other=len(items)-len(losses)-sum(f["status"]=="won" for f in items),
                fatality=ratio(len(losses),len(items)),early_down=sum(early(f) for f in losses),
                low_start=sum(low(f) for f in losses),start_frac=mean(sum(f["hp"])/sum(f["max_hp"]) for f in items))
    def mass(kv):
        return (-sum(x["status"]=="loss" for x in kv[1]),-len(kv[1]),kv[0])
    groups = [dict(act=act,room=room,lineup=group,**stats(fs))
                for (act,room,group),fs in sorted(records.items(),key=mass)]
    byroom = [dict(act=a,room=b,**stats(v)) for (a,b),v in sorted(rooms.items())]
    failed = [f for f in combat if f["status"]=="loss"]
    require(len(failed)==sum(outcome(r) in KINDS[:-1] for r in rows),"death count")
    deaths = [r for r in rows if r["result"]=="loss"]
    causes = Counter(outcome(r) for r in deaths)
    n = len(failed)
    return dict(fights=len(combat),fight_outcomes=dict(Counter(f["status"] for f in combat)),
                fought_deaths=n,causes={k:causes[k] for k in KINDS},lineups=groups,rooms=byroom,
                early_down=sum(early(f) for f in failed),
                one_hp=sum(min(f["hp"])==1 for f in failed),
                forced_end_turn=sum(r["final_action"]["move"]=="END_TURN" and
                    r["final_action"]["legal"]==1 and r["final_action"]["combat"] for r in deaths),
                end_turn=sum(r["final_action"]["move"]=="END_TURN" and r["final_action"]["combat"] for r in deaths),
                terminal_both_zero=sum(r["hp"]==[0,0] for r in deaths),
                low_start=sum(low(f) for f in failed),
                low_deaths=stats([f for f in combat if low(f)]) if any(map(low,combat)) else None,
                high_deaths=stats([f for f in combat if not low(f)]) if any(not low(f) for f in combat) else None,
                death_rounds=distribution([f["rounds"] for f in failed]) if n else None,
                death_start_frac=mean(sum(f["hp"])/sum(f["max_hp"]) for f in failed) if n else None,
                last_moves=dict(Counter(r["final_action"]["move"].split("/")[0] for r in deaths)),
                final_enemy_counts=dict(Counter(str(sum(u["alive"]==1 for u in r["final_action"]["enemies"]))
                             for r in deaths if r["final_action"]["combat"])),
                outside_kinds=dict(Counter(r["final_action"]["kind"] for r in deaths if outcome(r)=="outside")))


def progression(rows):
    """Descriptive exposure by combat order. Do not pool separate seats as observations."""
    groups = defaultdict(list)
    regions = defaultdict(list)
    for r in rows:
        for j,b in enumerate(r["fights"],1):
            groups[j].append(b)
        regions[r["floors"][0].get("region","unknown")].append(r)
    stages = []
    breakdown=[]
    for j,fs in sorted(groups.items()):
        wins = [b for b in fs if b["status"]=="won"]
        losses = [b for b in fs if b["status"]=="loss"]
        net = [sum(b["hp"])-sum(b["end_hp"]) for b in wins]
        stages.append(dict(battle=j,entered=len(fs),won=len(wins),deaths=len(losses),
           other=len(fs)-len(wins)-len(losses),fatality=ratio(len(losses),len(fs)),
           median_hp=median(sum(b["hp"]) for b in fs),low=sum(low(b) for b in fs),
           mean_hp_ratio=mean(sum(b["hp"])/sum(b["max_hp"]) for b in fs),
           mean_hp_change_on_win=mean(net) if net else None,
           elite=sum(b["room"]=="Elite" for b in fs),boss=sum(b["room"]=="Boss" for b in fs),
           one_hp=sum(min(b["hp"])==1 for b in fs)))
        for kind in sorted({f["room"] for f in fs}):
            here=[f for f in fs if f["room"]==kind]
            for band in ("all","at_most_half","above_half"):
                xs=[f for f in here if band=="all" or low(f)==(band=="at_most_half")]
                if not xs:
                    continue
                deaths=sum(f["status"]=="loss" for f in xs)
                breakdown.append(dict(battle=j,room=kind,hp=band,entered=len(xs),deaths=deaths,
                         fatality=deaths/len(xs),median_hp=median(sum(f["hp"]) for f in xs)))
    region_counts=[]
    for key,rs in sorted(regions.items()):
        region_counts.append(dict(region=key,teams=len(rs),
            first_act_cleared=sum(r["highest_act"]>1 for r in rs),
            first_boss_reached=sum(any(b["room"]=="Boss" and b["act"]==1 for b in r["fights"]) for r in rs),
            mean_floor=mean(r["highest_floor"] for r in rs),
            mean_wins=mean(r["fights_won"] for r in rs),max_floor=max(r["highest_floor"] for r in rs)))
    require(sum(t["entered"] for t in breakdown if t["hp"]=="all")==sum(len(r["fights"]) for r in rows)
            and sum(t["deaths"] for t in breakdown if t["hp"]!="all")==sum(x["deaths"] for x in stages),
            "fight-by-room stratification")
    return dict(stages=stages,regions=region_counts,battle_room=breakdown)


def hallway(rows):
    """Post-hoc diagnostic: observable proxy for ordinary Act 1 encounter order.
    Keep event combat, actual battle order, and raw room labels distinct."""
    groups=defaultdict(list)
    sequence=[]
    event_counts=Counter()
    for r in rows:
        k=0
        for j,f in enumerate(r["fights"],1):
            if f["act"]!=1 or f["room"]!="Monster":
                continue
            event=any(m["kind"]=="EVENT" and m["act"]==1 and m["floor"]==f["floor"] and
                     m["step"]<f["step"] for m in r["menu"])
            if event:
                event_counts["seen"]+=1
                event_counts["deaths"]+=int(f["status"]=="loss")
            else:
                k+=1
                groups[k].append(f)
            sequence.append(dict(index=r["index"],seed=r["seed"],floor=f["floor"],battle=j,
                 same_floor_event=event,normal_no=None if event else k,lineup=lineup(f),hp=f["hp"],
                 max_hp=f["max_hp"],low_start=low(f),result=f["status"]))
    def describe(fs):
        good=[f for f in fs if not low(f)]
        return dict(entered=len(fs),deaths=sum(f["status"]=="loss" for f in fs),above=len(good),
                    above_deaths=sum(f["status"]=="loss" for f in good),median_hp=median(sum(f["hp"]) for f in fs),
                    lineups=len({lineup(f) for f in fs}))
    weak={lineup(f) for k,fs in groups.items() for f in fs if k<=3}
    rest={lineup(f) for k,fs in groups.items() for f in fs if k>=4}
    require(sum(len(v) for v in groups.values())+event_counts["seen"]==len(sequence),"normal fight count")
    result=dict(groups=[dict(ordinal=k,**describe(fs)) for k,fs in sorted(groups.items())],
                first_three=len(weak),after_three=len(rest),overlap=sorted(weak&rest),
                event_seen=event_counts["seen"],event_deaths=event_counts["deaths"])
    return result,sequence


def coverage(rows):
    """Overlap with the logged two-fight PPO phase that actually trained warm1.
    This does not attempt to infer foes absent from older first-combat logs."""
    path=OLD/"train/warm1"
    meta=load(path/"meta.json")
    last=load(path/"final.json")
    require(meta["contract"]==load(OLD/"registration.json")["interface"] and meta["name"]=="warm1"
            and last["model_sha"]==sha(PRIOR)==TRAIN["prior_sha256"] and
            last["model"]["actor_sha256"]==TRAIN["prior_actor"],"combat training provenance")
    enemies=Counter()
    seeds=set()
    checks={}
    for ep in range(1,last["model"]["epoch"]+1):
        fn=path/f"epoch-{ep:02}.json"
        checks[fn.name]=sha(fn)
        section=load(fn)
        require(section["epoch"]==ep and (ep<last["model"]["epoch"] or
                section["ema"]==TRAIN["prior_actor"]),"training epoch provenance")
        for x in section["rows"]:
            require(x["split"]=="train" and x["seed"] not in seeds and len(x["starts"]) in (1,2),"train origin")
            seeds.add(x["seed"])
            enemies.update(lineup(f) for f in x["starts"])
    require(len(seeds)==last["model"]["episodes"] and seeds.isdisjoint(r["seed"] for r in rows),
            "warm1 team denominator")
    overlap=Counter()
    grouped=defaultdict(list)
    for r in rows:
        for j,b in enumerate(r["fights"],1):
            match=lineup(b) in enemies
            grouped[j,match].append(b)
            if b["status"]=="loss":
                overlap["seen" if match else "unseen"]+=1
    detail=[dict(ordinal=j,appeared_in_warm1=match,fights=len(fs),
                 losses=sum(v["status"]=="loss" for v in fs)) for (j,match),fs in sorted(grouped.items())]
    return dict(approach="Exact initial monster ID multiset, warm1 two-combat PPO only",episodes=len(seeds),
       fights=sum(enemies.values()),lineups=dict(sorted(enemies.items())),sources=checks,
       losses=dict(overlap),by_battle=detail)


def selected(r):
    p = r["terminal"]
    v = r["final_action"]
    f = r["fights"][-1] if v["combat"] and r["fights"] else None
    mode,node,matches=entrance(r,f) if f else ("","",0)
    return dict(index=r["index"],seed=r["seed"],outcome=r["result"],reason=r["reason"],category=outcome(r),
                act=r["highest_act"],region=p["region"],floor=r["highest_floor"],act_floor=p["local"],
                terminal_floor=p["floor"],terminal_room=p["room"],last_prompt=v["kind"],
                last_move=v["move"],last_seat=v["seat"]+1,last_hp=v["hp"],last_block=v["block"],
                legal_on_last_prompt=v["legal"],remaining_enemies=v["enemies"],
                hp=r["hp"],lineup=lineup(f) if f else "",start_hp=f["hp"] if f else None,
                approach=mode,visible_map_type=node,matching_votes=matches,
                start_max_hp=f["max_hp"] if f else None,early_down=early(f) if f else None,
                low_start=low(f) if f else None,rounds=f["rounds"] if f else None,
                fights=len(r["fights"]),victories=r["fights_won"],elites=r["elites_won"],bosses=r["bosses_won"],
                steps=r["steps"],multi_choice=r["free"],combat_actions=r["actions"][0],
                menu_actions=r["actions"][1],priority=r["priority"],trace=r["trace"])


def step_stats(rows):
    reward = "CHOOSE_OPTION/REWARD_ITEM/"
    rest = "CHOOSE_OPTION/REST_OPTION/"
    def left(m,kind):
        return m["kind"]=="REWARD" and m["move"]=="PROCEED" and reward+kind in m["options"]
    totals = Counter()
    for r in rows:
        for m in r["menu"]:
            totals[m["move"]]+=1
            if m["kind"]=="REWARD" and m["move"]=="PROCEED":
                totals["proceed"]+=1
                for t in ("Gold","Card","Relic","Potion"):
                    totals["left_"+t]+=int(left(m,t))
                if left(m,"Gold"):
                    totals["left_gold_no_increase"]+=int(m["after_gold"]<=m["gold"])
    assets = {k:dict(taken=totals[reward+k],left=totals["left_"+k]) for k in ("Gold","Card","Relic","Potion")}
    return dict(hist=distribution([r["steps"] for r in rows]),actions=sum(r["steps"] for r in rows),
        multi_choice=sum(r["free"] for r in rows),
        combat_actions=[sum(r["actions"][0][i] for r in rows) for i in (0,1)],
        menu_actions=[sum(r["actions"][1][i] for r in rows) for i in (0,1)],
        upgrades=totals[rest+"SMITH"],heals=totals[rest+"HEAL"],mends=totals[rest+"MEND"],
        reward_actions=assets,reward_exits=totals["proceed"],
        gold_no_increase=totals["left_gold_no_increase"],
        games_leaving_gold=sum(any(left(m,"Gold") for m in r["menu"]) for r in rows),
        games_using_potions=sum(any(sum(b["potions"]) for b in r["fights"]) for r in rows),
        potions_in_combat=sum(sum(b["potions"]) for r in rows for b in r["fights"]),
        cards_taken=sum(m["move"].startswith("PICK_OFFER_CARD/") for r in rows for m in r["menu"]),
        repeats=sum(m["chosen_before"]>0 for r in rows for m in r["menu"]),
        menus=dict(Counter(m["kind"] for r in rows for m in r["menu"])),
        targeted_menus=dict(Counter(("open","card","fork")[m["family"]] for r in rows for m in r["menu"]
                                   if m["family"]>=0)))


def aggregate(rows):
    far = max(r["highest_floor"] for r in rows)
    picks = sorted([r for r in rows if r["highest_floor"]==far],key=lambda r:r["index"])
    return dict(teams=len(rows),outcomes=dict(Counter(r["result"] for r in rows)),acts=act_results(rows),
                distribution=distribution([r["highest_floor"] for r in rows]),
                fights_won=distribution([r["fights_won"] for r in rows]),
                bosses_won=distribution([r["bosses_won"] for r in rows]),
                elites_won=distribution([r["elites_won"] for r in rows]),
                two_wins=rate(sum(r["fights_won"]>=2 for r in rows),len(rows)),
                at_least_three=rate(sum(r["fights_won"]>=3 for r in rows),len(rows)),
                deepest=[selected(r) for r in picks],combat=combat_stats(rows),decisions=step_stats(rows),
                routes=path_summary(rows),hallway=hallway(rows)[0],**progression(rows))


def read_games(out,doc,p):
    rows,counts,latency,wall = [],Counter(),Counter(),0
    jobs = blocks(p)
    require({f.name for f in (out/"games").iterdir()}=={name for name,_ in jobs},"missing/unknown block")
    for name,tasks in jobs:
        data,log = review(out/"games"/name,doc["interface"],tasks)
        for r in data:
            check(r)
        rows.extend(data)
        counts.update(log["counts"])
        latency.update({int(k):n for k,n in log["latency_us"].items()})
        wall+=log["wall_s"]
    require(len(rows)==len({r["seed"] for r in rows})==counts["teams"]==PLAN["n"] and
            sum(latency.values())==counts["decisions"],"denominator")
    entries = sorted(out.glob("session-*/done.json"))
    sessions = [load(d) for d in entries]
    require(sessions and all(v["interface"]==doc["interface"] for v in sessions) and
            sessions[-1]["complete_blocks"]==len(jobs) and not any(sessions[-1]["exits"]),"unfinished batch")
    seconds = sum(s["wall_s"] for s in sessions)
    performance = dict(blocks=len(jobs),sessions=sessions,elapsed=seconds,lane_s=wall,
             teams_per_s=len(rows)/seconds,steps_per_s=counts["decisions"]/seconds,
             infer_us={f"p{k}":quantile(latency,k/100) for k in (50,90,95,99)})
    return rows,dict(counts),performance


def check_replay(folder,rows,doc,indices):
    jobs = [(rows[i]["seed"],i,"dev") for i in indices]
    again,report = review(folder,doc["interface"],jobs)
    identities = []
    for i,x in zip(indices,again,strict=True):
        require(clean_game(x)==clean_game(rows[i]),"replay mismatch")
        identities.append(dict(index=i,seed=x["seed"],trace=x["trace"],result=x["result"],
                               highest_floor=x["highest_floor"]))
    scored=(folder/"scores.json").is_file()
    unusual=[]
    if scored:
        from score_replay import verify_scores,rare_endings
        unusual=rare_endings(verify_scores(folder,rows,doc,indices),rows)
        require({r["index"] for r in rows if r["result"]=="loss" and r["final_action"]["combat"]
                and (r["final_action"]["legal"]>1 or r["final_action"]["move"]!="END_TURN")}==
                {r["index"] for r in unusual},"missed exceptional termination")
    return dict(checks=identities,counts=report["counts"],scores=scored,unusual=unusual)


def replay_plan(rows):
    """Purposeful checks, never extra trials. Cover the depth range and registered outcome categories."""
    ids = [0,max(rows,key=lambda r:r["highest_floor"])["index"]]
    ids.append(min(rows,key=lambda r:r["highest_floor"])["index"])
    ids.append(max(rows,key=lambda r:r["fights_won"])["index"])
    for k in (*KINDS,"win","cap","abort"):
        candidates = [r for r in rows if outcome(r)==k]
        if candidates:
            ids.append(max(candidates,key=lambda r:r["highest_floor"])["index"])
    for a in ACTS:
        for r in rows:
            if r["highest_act"]==a:
                ids.append(r["index"])
                break
    fatal=[r for r in rows if outcome(r) in KINDS[:-1]]
    if fatal:
        modal=Counter(len(r["fights"]) for r in fatal).most_common(1)[0][0]
        ids.append(next(r["index"] for r in fatal if len(r["fights"])==modal))
        # Inspect every exceptional last prompt. Filtering is only for replay,
        # never for the official per-team denominator or weight selection.
        ids.extend(r["index"] for r in fatal if r["final_action"]["legal"]>1
                   or r["final_action"]["move"]!="END_TURN")
    return list(dict.fromkeys(ids))


def write_csv(file,rows):
    def cell(v):
        if isinstance(v,(list,dict,tuple)):
            return json.dumps(v,ensure_ascii=False,separators=(",",":"))
        return v
    with file.open("w",encoding="utf-8-sig",newline="") as fp:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(fp,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow({k:cell(v) for k,v in row.items()})


def flat_game(rows,key):
    for r in rows:
        for i,s in enumerate(r[key]):
            yield dict(index=r["index"],seed=r["seed"],ordinal=i+1,**s)


def export(dest,summary,rows,scoring):
    dest.mkdir(parents=True,exist_ok=True)
    dump(dest/"summary.json",summary)
    dump(dest/"score.json",summary["score"])
    dump(dest/"replay-plan.json",summary["replay_plan"])
    with (dest/"rows.jsonl").open("w",encoding="utf-8") as fp:
        for item in scoring:
            fp.write(json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    write_csv(dest/"games.csv",map(selected,rows))
    write_csv(dest/"deaths.csv",(selected(r) for r in rows if r["result"]=="loss"))
    write_csv(dest/"floors.csv",flat_game(rows,"floors"))
    write_csv(dest/"fights.csv",flat_game(rows,"fights"))
    write_csv(dest/"menus.csv",flat_game(rows,"menu"))
    write_csv(dest/"acts.csv",([dict(act=a["act"],entered=a["reached"],cleared=a["passed"],lost=a["lost"],
                outstanding=a["unresolved"],reached_boss=a["boss_seen"],boss_deaths=a["boss_loss"],
                killed_a_boss=a["beat_at_least_one_boss"],
                given_entry=a["conditional"]["rate"],given_entry_ci=a["conditional"]["ci"],
                all_runs=a["cumulative"]["rate"],all_runs_ci=a["cumulative"]["ci"]) for a in summary["acts"]]))
    write_csv(dest/"lineups.csv",summary["combat"]["lineups"])
    write_csv(dest/"rooms.csv",summary["combat"]["rooms"])
    write_csv(dest/"stages.csv",summary["stages"])
    write_csv(dest/"battle-room.csv",summary["battle_room"])
    write_csv(dest/"hallway.csv",summary["hallway"]["groups"])
    write_csv(dest/"hallway-games.csv",hallway(rows)[1])
    write_csv(dest/"coverage.csv",summary["coverage"]["by_battle"])
    write_csv(dest/"warm1-lineups.csv",(dict(lineup=k,appearances=v) for k,v in summary["coverage"]["lineups"].items()))
    write_csv(dest/"regions.csv",summary["regions"])
    write_csv(dest/"routes.csv",summary["routes"]["rows"])
    if summary["replay"] and summary["replay"]["unusual"]:
        write_csv(dest/"exceptions.csv",summary["replay"]["unusual"])
    write_csv(dest/"depth.csv",(dict(floor=k,teams=n,
            reached_or_further=sum(r["highest_floor"]>=int(k) for r in rows))
            for k,n in summary["distribution"]["histogram"].items()))


def audit(out=OUT,qa=HOME/"qa",replays=None):
    doc,p = verified(out)
    quality = check_qa(qa,doc)
    rows,counts,performance = read_games(out,doc,p)
    scoring = [skill_row(r,doc,p) for r in rows]
    if counts["caps"]+counts["aborts"]:
        try:
            skill_score(scoring,p,PLAN["split"],"Standard","greedy@1")
        except ValueError as exc:
            require("unclean evaluation" in str(exc),"unexpected scoring failure")
            score = dict(withheld=True,reason=str(exc))
        else:
            raise RuntimeError("unclean benchmark accepted")
    else:
        score,labels = skill_score(scoring,p,PLAN["split"],"Standard","greedy@1")
        require(labels==[int(r["result"]=="win") for r in rows] and score["successful_seeds"]==counts["wins"]
                and score["team_attempts"]==len(rows),"skill scorer disagreement")
    indices = replay_plan(rows)
    proof = check_replay(replays,rows,doc,indices) if replays else None
    summary = dict(protocol=doc["interface"],panel=p["sha256"],policy=CASE,extra_logging=check_extra_logging(qa,doc),
                   coverage=coverage(rows),
                   registered=doc["utc"],qa=quality,native=counts,score=score,
                   performance=performance,replay_plan=indices,replay=proof,**aggregate(rows))
    require(sum(summary["coverage"]["losses"].values())==summary["combat"]["fought_deaths"],
            "unclassified observed enemy composition")
    return summary,rows,scoring


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--dest",type=Path,default=HOME/"results")
    parser.add_argument("--qa",type=Path,default=HOME/"qa")
    parser.add_argument("--replays",type=Path)
    args = parser.parse_args()
    data,rows,scoring = audit(args.out,args.qa,args.replays)
    export(args.dest,data,rows,scoring)
    print("Native",data["native"])
    print("Maximum",data["distribution"]["max"],"ties",len(data["deepest"]),data["deepest"][0])
    print("Through acts",[(a["reached"],a["passed"]) for a in data["acts"]])
    print("Causes",data["combat"]["causes"])
    print("Replay indices",*data["replay_plan"])
