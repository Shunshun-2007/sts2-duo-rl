"""Synthetic regression for pre-encounter pairing, departures and conditional denominators."""
from copy import deepcopy
from act_base import require,digest
from act_encounters import panel,inspect,count,extract,verify_panel,FOCUS


def row(i,first,second=None,variant="same"):
    fights = [dict(act=2,enemies=[FOCUS],status=first,hp=[60,60])]
    starts = [dict(prefix=digest(i))]
    if second:
        fights.append(dict(act=2,enemies=["EXAMPLE"],status=second,hp=[10,20]))
        starts.append(dict(prefix=digest([i,variant])))
    item = extract(dict(index=i,trace=digest([i,variant,first,second]),fights=fights,starts=starts))
    flags = inspect(item)
    score = dict(index=i,trace=item[1],a2_prefix=digest(starts[0]),a2_enemy=FOCUS,fight2=1,
                 first2=int(first=="won"),both2=int(first==second=="won"),
                 last_enemy=item[2][-1][0] if flags.endswith("0") else "")
    return item,score


def test():
    one = [row(0,"won","loss"),row(1,"loss"),row(2,"departed","won"),row(3,"won")]
    two = [row(0,"won","won","other"),row(1,"loss"),row(2,"departed","won"),row(3,"won")]
    data = {k:[r[0] for r in pairs] for k,pairs in (("B-9901",one),("E-9901",two))}
    scores = {k:dict(rows=[r[1] for r in pairs]) for k,pairs in (("B-9901",one),("E-9901",two))}
    text = panel(data,scores).decode("utf-8")
    require("4 | 2 | 2 | 1 | 1 | 0 |" in text and count(data["B-9901"])[2,"appear"]==2,
            "initial, conditional or departure denominator")
    for idx in range(3):
        broken = deepcopy(data)
        x = broken["E-9901"][0]
        if idx==0:
            x[2][0][2] += 1
        if idx==1:
            x[2][1][1] = "loss"
        if idx==2:
            x[1] = digest(0)
        try:
            panel(broken,scores)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("mismatched encounter accepted")
    verify_panel([],[])
    print("PASS second encounter denominators, exact prefixes, non-wins and tamper rejection")


if __name__=="__main__":
    test()
