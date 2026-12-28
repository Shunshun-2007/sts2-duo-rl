"""First-combat team summaries and paired intervals. Never score these as completed runs."""
import math
import random
from statistics import mean

from project import require
from duo_eval import wilson, paired_ci


def wins(rows):
    require(rows and all(x["result"] in ("first_win","team_death") for x in rows),"unresolved outcome")
    return [int(x["result"]=="first_win") for x in rows]


def total(rows, field):
    return [sum(x[field][i] for x in rows) for i in (0,1)]


def summary(rows):
    n = len(rows)
    require(len({x["seed"] for x in rows}) == n, "duplicate base seed")
    y = wins(rows)
    s = sum(y)
    d = total(rows,"seats")
    free = total(rows,"choices")
    wall = sum(x["wall_s"] for x in rows)
    return dict(teams=n,first_wins=s,team_deaths=n-s,rate=s/n,wilson95=wilson(s,n),
                end_team_hp=mean(sum(x["end_hp"]) for x in rows),
                hp_if_won=mean(sum(x["end_hp"]) for x in rows if x["result"]=="first_win") if s else None,
                start_team_hp=mean(sum(x["start_hp"]) for x in rows),
                rounds=mean(x["rounds"] for x in rows),actor_steps=d,combat_events=sum(d),
                free_steps=free,eligible=sum(free),forced=sum(d)-sum(free),
                prefix_actions=sum(x["prefix_actions"] for x in rows),
                cards_played=total(rows,"plays"),ended=total(rows,"ends"),env_wall_s=wall,
                per_phase_s={key:sum(x[key] for x in rows)
                             for key in ["opening_s","host_combat_s","project_s","actor_s"]})


def compare(left,right):
    a,b=left["rows"],right["rows"]
    require(len(a)==len(b)>0 and left["interface"]==right["interface"]
            and left["panel"]==right["panel"] and left["scope"]==right["scope"]
            and left["method"]==right["method"] and left["sampling_root"]==right["sampling_root"],
            "incomparable evaluation")
    for x,y in zip(a,b,strict=True):
        for field in ("seed","index","priority","split","method","opening","first_floor","start_hp"):
            require(x[field]==y[field],f"unmatched {field} for index {x['index']}")
    ans = paired_ci(wins(a),wins(b))
    delta = [sum(y["end_hp"])-sum(x["end_hp"]) for x,y in zip(a,b,strict=True)]
    ans.update(mean_team_hp_change=mean(delta),matched_openings=len(a))
    return ans
