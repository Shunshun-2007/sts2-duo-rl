"""Paired, per-seed analysis. Keep the primary and supplementary holdouts distinct."""
from registry import *
from audit0 import for_model,panel_metrics
from metrics0 import (aggregate,fight_rows,showgame,paired,csv_file,mean,median,COMPARE,BINARY,
                      same_encounter,GOLD,RELIC,SHOP,REST)
from evaluate0 import ALL,OFF,MAIN,eval_signature,prepare_test
from scope0 import FIX,SUP,PARTS,verified as checked_scope,read_scope,config as scope_config

DEFAULT=HOME0/"results"


def training_report(main,identity,panels,expect_resume):
    status,epochs_all,mon=[],[],[]
    for arm,rep in combos():
        d,es,ts=for_model(arm,rep,identity,panels,main,expect_resume)
        status.append(d)
        epochs_all+=es
        mon+=ts
    # First sampled batch equality is a direct control for the paired random streams.
    equal={}
    for rep in R:
        seq={}
        for arm in ARMS:
            f=main/"train"/key(arm,rep)/"block-00/e00.jsonl.gz"
            seq[arm]=[r["trace"] for r in read_rows(f)]
        equal[rep]={arm:sum(x==y for x,y in zip(seq["focus"],q,strict=True)) for arm,q in seq.items()}
    return status,epochs_all,mon,equal


def scope_summary(name,split,scope,main,out):
    group,score=read_scope(name,split,scope,main,out)
    gs=[showgame(r) for r in group]
    fs=[v for r in group for v in fight_rows(r)]
    summary=aggregate(gs,fs)
    counts=Counter()
    states,choices=[],[]
    for file in sorted((scope/split/name).glob("part-*/after.jsonl.gz")):
        v,=read_rows(file)
        counts.update(v["counts"])
        states+=v["states"]
        choices+=v["resources"]
    require(counts["steps"]==summary["totals"]["steps"] and counts["offered"]==len(states),"scope action stats")
    summary.update(name=name,split=split,policy=score["policy_sha256"],audit=dict(counts=dict(counts)))
    return summary,gs,fs,states,choices


def columns(name,s):
    h=s["totals"]
    return dict(model=name,n=s["n"],clear=h["clear"],act2=h["a2"],act3=h["a3"],boss_seen=h["boss_seen"],
          floor=s["mean_floor"],median_floor=s["median_floor"],max_floor=s["max_floor"],mean_wins=s["mean_wins"],
          two=h["two"],four=h["four"],entered4=h["fight4_seen"],won4=h["fight4_win"],
          elite_teams=h["elite_seen"],won_elite_teams=h["any_elite"],elite_n=h["elite_n"],elite_won=h["elite_wins"],
          hp_change_first3=h["damage_early"]/max(1,h["first_n"]),
          gold=h["gold"],left_gold=h["left_gold"],reward_relic=h["relic"],left_relic=h["left_relic"],
          picks=h["picks"],potions=h["potions"],treasure=h["treasure_votes"],heal=h["heal"],mend=h["mend"],
          smith=h["smith"],shop=h["shop"],shop_relic=h["buy_relic"],shop_rm=h["buy_card_removal"],
          steps=h["steps"],decisions=h["choices"],policy=s["policy"])


def pooled(results,methods):
    src=[results[m] for m in methods]
    n=sum(s["n"] for s in src)
    h=Counter()
    for d in src:
        h.update(d["totals"])
    return dict(arms=methods,n=n,seeds=src[0]["n"],totals=dict(h),mean_floor=sum(s["mean_floor"]*s["n"] for s in src)/n,
            mean_wins=h["wins"]/n,best=max(s["max_floor"] for s in src),
            rounds=sum(b["rounds"]*b["n"] for s in src for b in s["stages"].values() if b["n"])/h["fought"],
            fired=sum(s["audit"]["counts"].get("attack",0) for s in src),
            offered=sum(s["audit"]["counts"].get("offered",0) for s in src))


def compare(sets,cohort):
    dev=sets["dev"]
    pairs={}
    def add(name,split,base,new):
        a=[sets[split][m] for m in base]
        b=[sets[split][m] for m in new]
        pairs[name]=dict(section=split,before=base,after=new,metrics=paired(a,b),matched=same_encounter(a,b))
    focuses=cohort["focus"]
    for arm in ("baseline","uniform","no_status","old_economy","old_combat","win_only"):
        add("focus_vs_"+arm,"dev",["baseline"]*len(R) if arm=="baseline" else cohort[arm],focuses)
    for ablate in OFF:
        add("retain_vs_"+ablate,"dev",[ablate],[MAIN])
    add("restricted_vs_focus","dev",focuses,FIX)
    add("restricted_vs_baseline","dev",["baseline"]*len(R),FIX)
    add("restricted_vs_off_reward","dev",["off_reward"],[FIX[0]])
    add("heldout","test",["baseline"],[MAIN])
    add("confirm_repair","confirm",[MAIN],[FIX[0]])
    add("confirm_vs_baseline","confirm",["baseline"],[FIX[0]])
    add("confirm_focus","confirm",["baseline"],[MAIN])
    return pairs


def item_counts(stats,items):
    h=stats["totals"]
    gold=[x for x in items if x["move"]==GOLD]
    relic=[x for x in items if x["move"]==RELIC]
    shop=[x for x in items if x["move"].startswith(SHOP)]
    rest=[x for x in items if x["move"].startswith(REST)]
    vote=[x for x in items if x["move"].startswith("CHOOSE_OPTION/TREASURE_RELIC/")]
    require([len(lst) for lst in (gold,relic,shop,rest,vote)]==
            [h[z] for z in ("gold","relic","shop","camp","treasure_votes")],"resource actions")
    require(sum(v["gold_diff"] for v in gold)==h["gold_delta"] and
            sum(max(-v["gold_diff"],0) for v in shop)==h["paid_now"],"receipt value")
    return dict(gold_gain=sum(v["gold_diff"]>0 for v in gold),
                relic_gain=sum(v["relic_diff"]>0 for v in relic),
                shop_paid=sum(v["gold_diff"]<0 for v in shop),
                treasure_self_gain=sum(v["relic_diff"]>0 for v in vote),
                rest_counts=dict(Counter(v["move"][len(REST):] for v in rest)),
                shop_counts=dict(Counter(v["move"][len(SHOP):] for v in shop)))


def analyze(main=OUT0,out=EVID,proof=PROOF,scope=SUP,dest=DEFAULT,expect_resume=True):
    uid,panels=verified0(main,out,proof)
    sid=checked_scope(scope,main)
    require(load(scope/"holdout.json")["hashes"]==
            {n:scope_config(n,scope,main,out,"test")[1] for n in PARTS},"confirmation lock")
    prepare_test(main,out)
    runs,history,monitor,equal=training_report(main,uid,panels,expect_resume)
    dest.mkdir(exist_ok=True,parents=True)
    csv_file(dest/"training.csv",history)
    csv_file(dest/"monitors.csv",monitor)
    csv_file(dest/"models.csv",runs)
    results,sets={},{}
    for split,names in (("dev",["baseline",*ALL,*OFF,*FIX]),("test",["baseline",MAIN]),("confirm",PARTS)):
        section={}
        details={}
        battles,thorns,menus=[],[],[]
        print("Checking",split,len(names),"conditions",flush=True)
        for name in names:
            if split=="confirm" or name in FIX:
                data=scope_summary(name,"test" if split=="confirm" else split,scope,main,out)
            else:
                data=panel_metrics(name,split,main,out)
            info,gs,fs,st,items=data
            info["receipts"]=item_counts(info,items)
            section[name]=info
            details[name]=gs
            battles.extend(dict(model=name,**x) for x in fs)
            thorns.extend(dict(model=name,**x) for x in st)
            menus.extend(dict(model=name,**x) for x in items)
        csv_file(dest/(split+"-models.csv"),[columns(k,v) for k,v in section.items()])
        csv_file(dest/(split+"-teams.csv"),(dict(model=k,**row) for k,seq in details.items() for row in seq))
        csv_file(dest/(split+"-fights.csv"),battles)
        csv_file(dest/(split+"-thorns.csv"),thorns)
        csv_file(dest/(split+"-actions.csv"),menus)
        results[split]=section
        sets[split]=details
        del battles,thorns,menus
    cohort={"baseline":["baseline"],**{name:[key(name,r) for r in R] for name in ARMS},"restricted":FIX}
    stats={name:pooled(results["dev"],ms) for name,ms in cohort.items()}
    for r in runs:
        if r["arm"]=="win_only" and not r["wins"]:
            before=sets["dev"]["baseline"]
            after=sets["dev"][r["name"]]
            require(before==after,"no-signal inference differed from old model")
    comparisons=compare(sets,cohort)
    csv_file(dest/"paired.csv",(dict(comparison=name,line=arm["section"],metric=m,before=arm["before"],
              after=arm["after"],**item) for name,arm in comparisons.items() for m,item in arm["metrics"].items()))
    csv_file(dest/"matched.csv",(dict(comparison=name,stage=stage,same=x["same"],both=x["both"],
            gain=x["gain"],loss=x["loss"],won_old=x["base"]["wins"],won_new=x["new"]["wins"],
            hp_old=x["base"]["hp"],hp_new=x["new"]["hp"],turns_old=x["base"]["rounds"],
            turns_new=x["new"]["rounds"]) for name,pair in comparisons.items() for stage,x in pair["matched"].items()))
    report=dict(core=uid,eval=eval_signature(main),supplement=sid,models=runs,history=history,monitor=monitor,
                initial_traces=equal,panels=results,groups=stats,comparisons=comparisons)
    dump(dest/"summary.json",report)
    return report,sets
