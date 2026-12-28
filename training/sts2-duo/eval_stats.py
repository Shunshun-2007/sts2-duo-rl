"""Development-only endpoint analysis. A capped decision stream is unresolved, never a team death."""
from statistics import mean
from project import require
from metrics import summary as finished_summary, compare as finished_compare, total
from duo_eval import wilson, paired_ci

CAP=2048


def reached(rows):
    require(rows and all(r["result"] in ("first_win","team_death","decision_cap") for r in rows),
            "unrecognized evaluation event")
    return [int(x["result"]=="first_win") for x in rows]


def summary(rows):
    cap=[r for r in rows if r["result"]=="decision_cap"]
    if not cap: return finished_summary(rows)
    n=len(rows)
    require(len({r["seed"] for r in rows})==n and
            all(r["split"]=="dev" and sum(r["seats"])+r["prefix_actions"]==CAP and
                r["terminal"] is False for r in cap),"invalid censored row")
    valid=[r for r in rows if r["result"]!="decision_cap"]
    require(valid,"no resolved rows available for secondary endpoints")
    a=finished_summary(valid)
    count=sum(reached(rows))
    require(count==a["first_wins"],"impossible win accounting")
    # HP, rounds and phase breakdowns refer only to observed endings.
    a.update(teams=n,rate=count/n,wilson95=wilson(count,n),unresolved=len(cap),
             resolved_teams=len(valid),resolved_rate=count/len(valid),
             unresolved_indices=[r["index"] for r in cap],unlimited_bounds=[count/n,(count+len(cap))/n],
             horizon_including_prefix=CAP,secondary_endpoints="resolved only",
             actor_steps=total(rows,"seats"),free_steps=total(rows,"choices"),
             cards_played=total(rows,"plays"),ended=total(rows,"ends"),
             prefix_actions=sum(r["prefix_actions"] for r in rows),
             env_wall_s=sum(r["wall_s"] for r in rows))
    a["combat_events"]=sum(a["actor_steps"])
    a["eligible"]=sum(a["free_steps"])
    a["forced"]=a["combat_events"]-a["eligible"]
    return a


def compare(left,right):
    a,b=left["rows"],right["rows"]
    if not any(r["result"]=="decision_cap" for r in a+b):
        return finished_compare(left,right)
    require(len(a)==len(b)>0 and all(left[k]==right[k] for k in
            ("interface","panel","scope","method","sampling_root")),"evaluation mismatch")
    pairs=[]
    skipped=[]
    for x,y in zip(a,b,strict=True):
        require(all(x[k]==y[k] for k in ("seed","index","priority","split","method","opening",
                                          "first_floor","start_hp")),"unaligned censored evaluation")
        if "decision_cap" in (x["result"],y["result"]):
            skipped.append(x["index"])
        else: pairs.append((x,y))
    require(pairs,"no adjudicated pairs")
    good,best=[list(q) for q in zip(*pairs,strict=True)]
    resolved=finished_compare(dict(left,rows=good),dict(right,rows=best))
    decision=paired_ci(reached(a),reached(b))
    decision.update(matched_openings=len(a),horizon_including_prefix=CAP,unresolved_pair_indices=skipped,
                    mean_team_hp_change=resolved["mean_team_hp_change"],
                    resolved_pairs=dict(n=len(good),before=sum(reached(good)),after=sum(reached(best)),
                                        before_hp=mean(sum(x["end_hp"]) for x in good),
                                        after_hp=mean(sum(x["end_hp"]) for x in best),**resolved))
    return decision
