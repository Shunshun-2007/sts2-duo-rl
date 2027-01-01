"""Portable quality gates for natural runs, public battle summaries and paired ablations."""
from fractions import Fraction
from math import isfinite
import re

import act_duel as u
import act_duel_bank as d
from act_base import BATCH,digest,require
from act_proof import valid_hash

CONTROL = d.PARENT
CHECKS = (str(u.MID),str(u.EPOCHS))
ISOLATED = {k.lower()+"-"+t:(k,t) for k in d.ROOMS for t in CHECKS}
DEV = (CONTROL,*ISOLATED,"duo")
SQUARE = ((CONTROL,"elite","Elite"),("boss","duo","Elite"),
          (CONTROL,"boss","Boss"),("elite","duo","Boss"))
PRIMARY = ((CONTROL,"duo","entry"),(CONTROL,"elite","survival"),(CONTROL,"boss","fast"),
           (CONTROL,"elite","entry"),(CONTROL,"boss","entry"),("elite","duo","entry"),("boss","duo","entry"))
NUM = ("step","end","floor","turns","hp","cap","left","down","plays","uses")
PUBLIC = ("opening","after4")


def appearance(r,j,steps):
    f = r["fights"][j]
    begin,end = f["step"],f["end"]
    require(f["act"]==1 and f["room"] in d.ROOMS and len(steps)==end-begin>0 and
            [x[0] for x in steps]==list(range(begin,end)) and
            all(x[1]==f["room"] and type(x[2]) is int and x[2]>=0 and
                (x[3] is None or type(x[3]) is int and x[3]>=0) for x in steps) and
            max(x[2] for x in steps)==f["rounds"],"incomplete public encounter timeline")
    down = [v for v in r["downs"] if v["combat"] and begin<v["step"]<=end]
    require((down[0] if down else None)==f["first_down"],"unmatched knockdown")
    after = next((x[3] for x in steps if x[2]>=5),
                 0 if f["rounds"]<=4 and f["status"]=="won" else None)
    return dict(step=begin,end=end,anchor=digest(r["starts"][j]),enemy="+".join(f["enemies"]),
                floor=f["floor"],turns=f["rounds"],hp=sum(f["hp"]),cap=sum(f["max_hp"]),
                left=sum(max(x,0) for x in f["end_hp"]),down=sum(len(x["indices"]) for x in down),
                plays=sum(f["cards"]),uses=sum(f["potions"]),status=f["status"],
                opening=steps[0][3],after4=after)


def summarize(r,score,entries):
    result = dict(team=score,Elite=[],Boss=[])
    pos = 0
    for j,f in enumerate(r["fights"]):
        if f["act"]==1 and f["room"] in d.ROOMS:
            n = f["end"]-f["step"]
            result[f["room"]].append(appearance(r,j,entries[pos:pos+n]))
            pos += n
    require(pos==len(entries),"monitor outside Act 1 elite or boss")
    shape(result,r["index"],r["seed"])
    return result


def shape(r,i,seed):
    require(set(r)=={"team","Elite","Boss"} and all(type(r[k]) is list for k in d.ROOMS),"bad team entry")
    s = r["team"]
    d.c.shape(s,i,seed)
    start = 0
    for room in d.ROOMS:
        for f in r[room]:
            require(set(f)=={*NUM,*PUBLIC,"status","anchor","enemy"} and
                    all(type(f[k]) is int and f[k]>=0 for k in NUM) and
                    all(f[k] is None or type(f[k]) is int and f[k]>=0 for k in PUBLIC) and
                    start<=f["step"]<f["end"]<=s["steps"] and f["turns"]>=1 and
                    f["cap"]>=f["hp"]>0 and f["floor"]>=1 and f["floor"]<=s["floor"] and
                    f["uses"]+f["plays"]<=f["end"]-f["step"] and valid_hash(f["anchor"]) and
                    type(f["enemy"]) is str and re.fullmatch("[A-Z0-9_+]+",f["enemy"]) and
                    f["status"] in ("won","loss","departed") and (f["status"]!="loss" or
                    (f["end"]==s["steps"] and not s["enter"])) and
                    (f["turns"]>4 or f["after4"]==(0 if f["status"]=="won" else None)),
                    "bad battle summary")
            start = f["end"]
    require(len(r["Boss"])==s["boss"] and
            (not any(won(f) for f in r["Elite"]) or s["elite"]),"unmatched reach")
    if r["Boss"]:
        boss = r["Boss"][0]
        require(boss["status"]!="departed" and
                (boss["anchor"],boss["enemy"],boss["turns"],boss["hp"],int(won(boss)))==
                tuple(s[k] for k in ("boss_prefix","boss_enemy","boss_turns","boss_hp","boss_win")),
                "different boss result")


def won(f):
    return f["status"]=="won"


def fast(f):
    return won(f) and f["turns"]<=12


def budget(f):
    return min(16,f["turns"]) if won(f) else 16


def merit(rows,room):
    require(room in d.ROOMS and rows,"nothing to compare")
    total = Fraction(0)
    for r in rows:
        if room=="Elite":
            total += r["team"]["enter"]
        if not r[room]:
            continue
        f = r[room][0]
        if not won(f):
            continue
        total += 4
        if room=="Elite":
            total += int(f["down"]==0)+Fraction(f["left"],f["cap"])
        else:
            total += int(fast(f))+Fraction(16-budget(f),8)
    return total


def pick(rows):
    return {room:max(CHECKS,key=lambda t:(merit(rows[room.lower()+"-"+t],room),int(t))) for room in d.ROOMS}


def chosen_key(room,selected):
    return room.lower()+"-"+selected[room]


def edges(split,selected=None):
    if split=="test":
        return SQUARE
    require(split=="dev","unknown panel")
    first = tuple((CONTROL,k,v[0]) for k,v in ISOLATED.items())
    if selected is None:
        return first
    return first+((chosen_key("Boss",selected),"duo","Elite"),(chosen_key("Elite",selected),"duo","Boss"))


def fork(r,z,trace1,trace2,room):
    """Recheck identical initial state and prefix through the first changed legal play."""
    require(all(r[k]==z[k] for k in ("index","seed","initial","priority","ascension","mode","characters")),
            "unpaired reset")
    i = next((i for i,(a,b) in enumerate(zip(r["moves"],z["moves"])) if a!=b),None)
    if i is None:
        require(r["moves"]==z["moves"] and r["trace"]==z["trace"] and trace1==trace2,
                "changed trajectory with identical moves")
        return None
    a,b = r["moves"][i],z["moves"][i]
    def where(x):
        return next(((j,digest(x["starts"][j])) for j,f in enumerate(x["fights"]) if
                     f["act"]==1 and f["room"]==room and f["step"]<=i<f["end"]),None)
    point = where(r)
    require(point and point==where(z) and a[0]!=b[0] and a[1]==b[1] and a[3:]==b[3:] and
            3 in (a[2],b[2]) and a[-1]>1 and
            [x for x in trace1 if x[0]<=i]==[x for x in trace2 if x[0]<=i] and
            any(x[0]==i and x[1]==room for x in trace1),"intervention outside the registered scope")
    return [i,a[1],room,point[1]]


def matched(a,b,room):
    require((a["team"]["index"],a["team"]["seed"])==(b["team"]["index"],b["team"]["seed"]) and
            bool(a[room])==bool(b[room]),"selection changed before intervention")
    if a[room]:
        x,y = a[room][0],b[room][0]
        require(all(x[k]==y[k] for k in ("step","floor","anchor","enemy","hp","cap","opening")),
                "unmatched encounter")
        return x,y


def check_difference(a,b,delta,room):
    pair = matched(a,b,room)
    if room=="Boss":
        require(a["Elite"]==b["Elite"],"boss residual changed an earlier encounter")
    if delta is None:
        require(a==b,"unexplained change")
        return
    step,seat,trigger,anchor = delta
    require(pair is not None and trigger==room and type(step) is int and step>0 and
            type(seat) is int and seat in (0,1) and valid_hash(anchor) and a["team"]["trace"]!=b["team"]["trace"],
            "bad first divergence")
    def before(r):
        i = next((i for i,f in enumerate(r[room]) if f["step"]<=step<f["end"] and f["anchor"]==anchor),None)
        require(i is not None,"missing divergence location")
        return r[room][:i]
    require(before(a)==before(b),"divergent earlier battle")


def check_square(diffs):
    for row in zip(*diffs,strict=True):
        changes = [v for v in row if v is not None]
        if not changes:
            continue
        step = min(t[0] for t in changes)
        first = [j for j,v in enumerate(row) if v is not None and v[0]==step]
        require(first in ([0,1],[2,3]) and row[first[0]]==row[first[1]],"inconsistent parallel changes")


def validate(doc,identity,split,selected=None):
    names = d.ARMS if split=="test" else DEV
    panel = d.tokens(split)
    n = len(panel)
    require(set(doc)=={"id","split","groups","edges","digest","selected"} and doc["id"]==identity and
            doc["split"]==split and set(doc["groups"])==set(names) and set(doc["selected"])==set(d.ROOMS)
            and all(v in CHECKS for v in doc["selected"].values()) and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}),"bad panel")
    rows = {}
    for k in names:
        p = doc["groups"][k]
        require(set(p)=={"rows","batches"} and len(p["rows"])==n==len(p["batches"])*BATCH,"bad batch count")
        rows[k] = p["rows"]
        for i,r in enumerate(rows[k]):
            shape(r,i,panel[i])
        for j,(proof,seconds) in enumerate(p["batches"]):
            require(d.c.clean([r["team"] for r in rows[k][j*BATCH:(j+1)*BATCH]])==proof and
                    type(seconds) in (float,int) and isfinite(seconds) and seconds>0,"host mismatch")
    require(doc["selected"]==(pick(rows) if split=="dev" else selected),"unregistered selection")
    es = edges(split,doc["selected"])
    require(set(doc["edges"])=={x+"|"+y for x,y,_ in es},"missing contrast")
    for x,y,room in es:
        for a,b,move in zip(rows[x],rows[y],doc["edges"][x+"|"+y],strict=True):
            check_difference(a,b,move,room)
    four = SQUARE if split=="test" else (
        (CONTROL,chosen_key("Elite",doc["selected"]),"Elite"),es[-2],
        (CONTROL,chosen_key("Boss",doc["selected"]),"Boss"),es[-1])
    check_square([doc["edges"][x+"|"+y] for x,y,_ in four])
    return rows
