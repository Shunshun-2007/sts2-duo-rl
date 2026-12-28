"""Paired effects on shared development seeds. Standard library, no fitting."""
from base import (ARMS,E,REPS,FAMILIES,PLAN,OUT,HOME,Path,require,load,dump,K,GB,S,
                  PICK,ROUTE,scope,cases)
from assign import same_prefix,first_divergence
from audit import audit,eval_dir
from records import read_rows
from trace_guard import observed
from stats_two import count,outcome
from duo_eval import wilson
from behavior_two import behavior,move,features
from collections import Counter,defaultdict
from statistics import mean,median
import random
import csv
import math
import argparse

CONTRASTS = [
    ("credit_h","mc_h","paired_h"),
    ("learn_h","frozen_h","paired_h"),
    ("total","frozen_0","paired_h"),
    ("history_retrain","paired_0","paired_h"),
    ("credit_0","mc_0","paired_0"),
    ("history_mc","mc_0","mc_h"),
    ("learn_mc_h","frozen_h","mc_h"),
    ("learn_mc_0","frozen_0","mc_0"),
    ("learn_0","frozen_0","paired_0"),
    ("prior_count","frozen_0","frozen_h"),
    ("gate","no_gate","paired_h"),
    ("pick","no_pick","paired_h"),
    ("route","no_route","paired_h"),
    ("history_switch","no_history","paired_h"),
    ("rich_history","count_only","paired_h"),
    ("count_switch","no_history","count_only"),
]


def rows_for(out,method,key,rep):
    name = key if key.startswith("frozen_") else f"{key}-{rep}"
    return read_rows(eval_dir(out,name,method)/"rows.json")


def bootstrap(values,n=5000):
    """Resample one index per team-seed. A repeated rollout or replica never
    creates another independent seed. Degenerate intervals are marked."""
    if not values:
        return None
    s = len(values)
    mu = mean(values)
    hist = Counter(values)
    if len(hist)==1:
        return dict(n=s,mean=mu,lo=mu,hi=mu,degenerate=True)
    keys = sorted(hist)
    rng = random.Random(12053)
    weights = [hist[x] for x in keys]
    # Identical to resampling indices here as there is exactly one value per seed.
    from itertools import accumulate
    c = list(accumulate(weights))
    dist = sorted(sum(rng.choices(keys,cum_weights=c,k=s))/s for _ in range(n))
    return dict(n=s,mean=mu,lo=dist[int(n*.025)],hi=dist[int(n*.975)-1],degenerate=False)


def cluster(groups):
    """Each group is one aligned panel for a separately fitted replica."""
    require(groups and all(len(g)==len(groups[0])>0 for g in groups),"misaligned differences")
    values = [mean(col) for col in zip(*groups,strict=True)]
    up,down = sum(x>0 for x in values),sum(x<0 for x in values)
    return dict(**bootstrap(values,E["bootstrap"]),positive_seeds=up,negative_seeds=down,
                no_net_change=len(values)-up-down,replicate_means=[mean(v) for v in groups],
                any_difference=sum(any(x!=0 for x in a) for a in zip(*groups,strict=True)))


def changed_type(m,n):
    f = scope(m["kind"],m["choices"])[0]
    a,b = move(m),move(n)
    if f==1:
        if a.startswith(PICK) and b.startswith(PICK):
            return "pick_same_name" if a==b else "pick_identity"
        return "pick_vs_other"
    if f==2 and a.startswith(ROUTE) and b.startswith(ROUTE):
        return "same_node_type" if a.split("/")[1]==b.split("/")[1] else "different_node_type"
    return FAMILIES[f] if f>=0 else "other"


def departure(a,b,out=OUT,verify_numeric=False,certify=None):
    if certify is not None and a["menu"]==b["menu"] and a["trace"]!=b["trace"]:
        certify(a,b)
        return "same",None
    f = observed(a,b,out) if verify_numeric else first_divergence(a,b)
    if f is None:
        return "same",None
    for x,y in zip(a["menu"],b["menu"]):
        if x!=y:
            return changed_type(x,y),dict(family=FAMILIES[f] if f>=0 else "other",seat=x["seat"],
                 floor=x["floor"],kind=x["kind"],control=move(x),treatment=move(y))
    raise RuntimeError("cannot locate changed menu")


def contrast(groups,key,out=OUT,*,certify=None):
    diffs,resolved,lower,upper = [],[],[],[]
    signs,detail,eligible = Counter(),Counter(),Counter()
    modified,hpd = [],[]
    w_left,w_right = [],[]
    example = []
    family = FAMILIES.index(key) if key in FAMILIES else None
    for rep,a,b in groups:
        d,ok,l,h,hp,left,right = [],[],[],[],[],[],[]
        for u,v in zip(a,b,strict=True):
            same_prefix(u,v)
            x,y = outcome(u),outcome(v)
            r = int(y==1)-int(x==1)
            d.append(r)
            left.append(int(x==1))
            right.append(int(y==1))
            ok.append(None not in (x,y))
            l.append(r-int(x is None))
            h.append(r+int(y is None))
            hp.append(sum(v["end_hp"])-sum(u["end_hp"]))
            typ,first = departure(u,v,out,verify_numeric=key=="rich_history",certify=certify)
            signs["events"]+=1
            signs["menus"]+=int(first is not None)
            signs["decks"]+=int(u["b2_decks"]!=v["b2_decks"])
            signs["encounter"]+=int([t["enemies"] for t in u["starts"]]!=
                                      [t["enemies"] for t in v["starts"]])
            signs["second_start"]+=int(len(u["starts"])!=len(v["starts"]))
            signs["cap_left"]+=int(x is None)
            signs["cap_right"]+=int(y is None)
            if family is not None:
                a_has = any(e[1]==family for e in u["targets"])
                b_has = any(e[1]==family for e in v["targets"])
                require(a_has==b_has and (not first or first["family"]==key),"ablation scope")
                eligible["teams"]+=int(a_has)
                eligible["changed"]+=int(first is not None)
            turn = "censored" if None in (x,y) else ("plus" if r>0 else "minus" if r<0 else "tie")
            signs[turn]+=1
            if first:
                detail[typ]+=1
                detail[typ+"_"+turn]+=1
                example.append(dict(rep=rep,index=u["index"],seed=u["seed"],change=turn,
                                    outcome_a=x,outcome_b=y,type=typ,**first))
        diffs.append(d)
        resolved.append(ok)
        lower.append(l)
        upper.append(h)
        w_left.append(left)
        w_right.append(right)
        hpd.append(hp)
    clean = [i for i,mask in enumerate(zip(*resolved,strict=True)) if all(mask)]
    complete = [[seq[i] for i in clean] for seq in diffs]
    return (dict(delta=cluster(diffs),complete=cluster(complete) if clean else None,
                 hp_delta=mean(h[i] for h in hpd for i in clean) if clean else None,
                 left_rate=mean(map(mean,w_left)),right_rate=mean(map(mean,w_right)),
                 identified=[mean(map(mean,lower)),mean(map(mean,upper))],
                 outcomes=dict(signs),types=dict(detail),exposure=dict(eligible),
                 zero_change_upper=wilson(0,len(diffs[0]))[1] if
                 all(not any(row) for row in diffs) else None),example)


def interaction(arms):
    z = []
    for rep in REPS:
        rows = [arms[k][rep] for k in ("paired_h","mc_h","paired_0","mc_0")]
        z.append([int(a["wins"]==2)-int(b["wins"]==2)-int(c["wins"]==2)+int(d["wins"]==2)
                  for a,b,c,d in zip(*rows,strict=True)])
    return cluster(z)


def score(rows):
    c = count(rows)
    b = behavior(rows)
    hp = [sum(r["end_hp"]) for r in rows if outcome(r) is not None]
    retried = [t for r in rows for t in r["repeats"]]
    start = [r for r in rows if r["first_hp"] is not None]
    target = Counter()
    for r in rows:
        for i,f,_,ref in r["targets"]:
            target[FAMILIES[f]]+=1
            target[FAMILIES[f]+"_altered"]+=int(r["menu"][i]["selected"]!=ref)
    ret = dict(n=c["teams"],wins=c["wins"],deaths=c["deaths"],caps=c["capped"],
               first=c["first_wins"],second=c["started_second"],rate=c["rate"],
               observed95=wilson(c["wins"],c["teams"]),limit=c["limit_bounds"],
               first_death=c["first_losses"],intervening=c["intervening_floor"],
               open=sum(c["decisions"]["open_card"]),offers=sum(c["decisions"]["offers"]),
               picks=b["picked"],skips=sum(c["decisions"]["skips"]),took=b["took_card"],
               saw_offer=b["has_offer"],net=b["visible_net_gain"],reaches=b["picks_with_second"],
               forks=sum(c["decisions"]["forks"]),teams_fork=b["teams_with_fork"],
               fork_pairs=b["eligible_fork_pairs"],disagree=b["conflicts"],
               unknown=b["forks_by_type"]["Unknown"],monster=b["forks_by_type"]["Monster"],
               hp=mean(hp) if hp else None,first_hp=b["first_hp"],second_hp=b["second_hp"],
               b2_after_pick=sum(len(r["starts"])==2 and bool(features(r)["picks"]) for r in rows),
               both_pick=sum(len({m["seat"] for m in r["menu"] if move(m).startswith(PICK)})==2 for r in rows),
               repeated_menus=len(retried),repeating_teams=sum(bool(r["repeats"]) for r in rows),
               repeated_same=sum(x[2]>0 for x in retried),max_menu=max(len(r["menu"]) for r in rows),
               menu_total=sum(len(r["menu"]) for r in rows),event_count=c["accepted"],
               card_names=b["common_cards"],fork_types=dict(b["forks_by_type"]),seats=c["decisions"])
    for k in FAMILIES:
        ret[k+"_eligible"] = target[k]
        ret[k+"_altered"] = target[k+"_altered"]
    return ret


def table(dest,rows):
    require(rows,"empty table")
    with dest.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def pooled(arms):
    result = {}
    for k,rep in arms.items():
        group = [score(v) for v in rep.values()]
        avg = {t:mean(s[t] for s in group) for t in group[0] if
               all(isinstance(s[t],(int,float)) for s in group)}
        r = cluster([[int(x["wins"]==2) for x in seq] for seq in rep.values()])
        result[k] = dict(mean=avg,replicates=group,ci95=[r["lo"],r["hi"]])
    return result


def training_stats(out,arm,rep):
    directory = out/"train"/f"{arm}-{rep}"
    curve,epochs,previews = [],[],[]
    for ep in range(S["epochs"]+1):
        if ep%S["preview_every"]==0:
            v = load(directory/f"preview-{ep:02}.json")
            previews.append(dict(arm=arm,rep=rep,epoch=ep,
                                 **{k:x for k,x in score(v["rows"]).items()
                                    if type(x) in (int,float)}))
        if not ep:
            continue
        entry = load(directory/f"epoch-{ep:02}.json")
        u = entry["update"]
        c = u["credit"]
        rec = dict(arm=arm,rep=rep,epoch=ep,groups=c["groups"],mixed=c["mixed"],
                   teams=entry["timing"]["episodes"],wins=entry["wins"],v=c["prior"],
                   events=entry["timing"]["events"],choices=entry["timing"]["eligible"],
                   prefix_events=entry["timing"]["with_prefix"]-entry["timing"]["events"],
                   targets=entry["timing"]["targets"],sample_s=entry["timing"]["wall_s"],
                   inference_s=entry["timing"]["infer_s"],read_s=entry["timing"]["host_read_and_verify_s"],
                   loop_s=entry["loop_s"],optimizer_s=entry["optimizer_s"],
                   updates=len(u["steps"]),ratio_error=(u["initial"] or {}).get("max_ratio_error",0),
                   kl=(u["steps"] or [{}])[-1].get("kl",0),clip=(u["steps"] or [{}])[-1].get("clipped",0))
        for f,name in enumerate(FAMILIES):
            for key in ("edges","changed","discordant","active","mc_squares","used_squares"):
                rec[name+"_"+key] = c[key][f]
            for j in (0,1):
                rec[f"{name}_seat{j}"] = c["actions"][f][j]
            rec[name+"_grad"] = u["grad"][f]
            rec[name+"_any"] = int(c["discordant"][f]>0)
        rows = entry["rows"]
        types = Counter()
        for k in range(0,len(rows),K):
            g = rows[k:k+K]
            for f,name in enumerate(FAMILIES):
                touched = 0
                for cell in range(K):
                    peer = cell^(1<<f)
                    if peer<=cell:
                        continue
                    x,y = g[cell],g[peer]
                    typ,first = departure(x,y)
                    if first:
                        types[typ]+=1
                    if x["result"]!=y["result"]:
                        types[typ+"_discordant"]+=1
                        touched=1
                types[name+"_seeds"]+=touched
        for key in ("pick_identity","pick_identity_discordant","pick_vs_other","pick_vs_other_discordant",
                    "same_node_type","same_node_type_discordant","different_node_type",
                    "different_node_type_discordant","gate_seeds","pick_seeds","route_seeds"):
            rec[key] = types[key]
        curve.append(rec)
    meters = [load(d/"done.json") for d in sorted(directory.glob("session-*"))]
    total = summarized_curve(curve)
    total["meters"] = [m["telemetry"]["range"] for m in meters]
    total["session_s"] = sum(m["wall_s"] for m in meters)
    return total,curve,previews


def summarized_curve(rows):
    exclude = {"arm","rep","epoch","v","ratio_error","kl","clip"} | {k+"_grad" for k in FAMILIES}
    out = {k:sum(x[k] for x in rows) for k in rows[0] if k not in exclude}
    out.update(kl_mean=mean(r["kl"] for r in rows),kl_max=max(r["kl"] for r in rows),
               clip_mean=mean(r["clip"] for r in rows),ratio_error_max=max(r["ratio_error"] for r in rows),
               early_stops=sum(0<r["updates"]<S["ppo_epochs"] for r in rows),
               sample_events_s=out["events"]/out["sample_s"],
               target_events_s=out["targets"]/out["sample_s"],learn_events_s=out["events"]/out["loop_s"],
               train_teams_s=out["teams"]/out["loop_s"])
    for k in FAMILIES:
        out[k+"_mean_grad"] = mean(r[k+"_grad"] for r in rows)
        out[k+"_n"] = out[k+"_seat0"]+out[k+"_seat1"]
        out[k+"_rms"] = math.sqrt(out[k+"_used_squares"]/max(1,out[k+"_n"]))
        out[k+"_rms_mc_same_rows"] = math.sqrt(out[k+"_mc_squares"]/max(1,out[k+"_n"]))
    return out


def describe_performance(meters):
    keys = ("ram_free","commit_free","python_rss","hosts_rss","aggregate_rss","vram_free","gpu_util")
    return {k:[min(m[k][0] for m in meters if k in m),max(m[k][1] for m in meters if k in m)]
            for k in keys if any(k in m for m in meters)}


def entry(out,dest,qa=True):
    checks = audit(out,with_qa=qa)
    dest.mkdir(parents=True,exist_ok=True)
    dump(dest/"audit.json",checks)
    curves,previews,training,meters = [],[],{},[]
    for arm in ARMS:
        tr = {}
        arm_curve = []
        for rep in REPS:
            stats,c,p = training_stats(out,arm,rep)
            tr[str(rep)] = stats
            curves.extend(c)
            arm_curve.extend(c)
            previews.extend(p)
            meters.extend(stats["meters"])
        training[arm] = dict(total=summarized_curve(arm_curve),runs=tr)
    data = dict(interface=checks["interface"],training=training,training_all=summarized_curve(curves),
                training_memory=describe_performance(meters),previews=previews,eval={},
                test_episodes=0)
    table(dest/"training.csv",curves)
    table(dest/"preview.csv",previews)
    raw,contrasts,changes = [],[],[]
    for method in E["modes"]:
        arms,eval_meters = {},[]
        elapsed = 0
        for name,arm,rep,kind in cases():
            key = name if rep is None else name.rsplit("-",1)[0]
            folder = eval_dir(out,name,method)
            info = load(folder/"done.json")
            eval_meters.append(info["telemetry"]["range"])
            elapsed+=info["wall_s"]
            rows = read_rows(folder/"rows.json")
            arms.setdefault(key,{})[rep] = rows
            s = score(rows)
            raw.append(dict(mode=method,name=key,rep=rep,
                **{k:v for k,v in s.items() if k not in ("seats","observed95","limit","card_names","fork_types")},
                wilson_lo=s["observed95"][0],wilson_hi=s["observed95"][1],
                outcome_lo=s["limit"][0],outcome_hi=s["limit"][1]))
        diff = {}
        for key,left,right in CONTRASTS:
            def get(k,r):
                return arms[k][None if k.startswith("frozen_") else r]
            ids = REPS if not (left.startswith("frozen_") and right.startswith("frozen_")) else [None]
            pairs = [(r,get(left,r),get(right,r)) for r in ids]
            d,examples = contrast(pairs,key,out)
            diff[key] = d
            n = d["outcomes"]
            delta = d["delta"]
            contrasts.append(dict(mode=method,key=key,control=left,treatment=right,
                seeds=delta["n"],replicas=len(ids),a=d["left_rate"],b=d["right_rate"],
                effect=delta["mean"],lo=delta["lo"],hi=delta["hi"],degenerate=delta["degenerate"],
                complete_seeds=d["complete"]["n"] if d["complete"] else 0,
                bound_lo=d["identified"][0],bound_hi=d["identified"][1],
                plus=n.get("plus",0),minus=n.get("minus",0),censored=n.get("censored",0),
                changed=n["menus"],exposed=d["exposure"].get("teams"),hp_delta=d["hp_delta"]))
            changes.extend(dict(mode=method,comparison=key,**x) for x in examples)
        data["eval"][method] = dict(scores=pooled(arms),contrasts=diff,
                                    interaction=interaction(arms),wall_s=elapsed,
                                    memory=describe_performance(eval_meters))
    table(dest/"scores.csv",raw)
    table(dest/"contrasts.csv",contrasts)
    if changes:
        table(dest/"changed.csv",changes)
    dump(dest/"effects.json",data)
    return data


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--dest",type=Path,default=HOME/"results")
    ap.add_argument("--skip-qa",action="store_true")
    opt = ap.parse_args()
    data = entry(opt.out,opt.dest,not opt.skip_qa)
    for mode,m in data["eval"].items():
        print(mode,m["contrasts"]["credit_h"]["delta"],m["contrasts"]["learn_h"]["delta"])
