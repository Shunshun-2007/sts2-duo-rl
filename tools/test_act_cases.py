"""Case selection is separate from outcome analysis. No game installation is required."""
from act_base import require
from act_cases import select,markdown
from unittest.mock import patch
from act_story import segment_titles


def test():
    keys = ("base","potion","card","merged","G-9901","B-9901","long-E","ready-deck","deck-B","deck-E")
    obj = {k:[dict(seed=str(i),priority=i%2,battles=2,floor=8,trace=k,boss=0,enter=0,first2=0,both2=0,
                   fight2=0,act3=0,win=0) for i in range(9)] for k in keys}
    obj["deck-E"][0].update(floor=36,enter=1,act3=1)
    obj["merged"][1].update(floor=28,enter=1)
    obj["merged"][2].update(floor=18,enter=1)
    for k in keys[:3]:
        obj[k][2].update(boss=1)
    obj["G-9901"][3].update(floor=26,enter=1)
    obj["ready-deck"][4].update(floor=19,enter=1)
    obj["ready-deck"][5].update(boss=1)
    obj["deck-B"][5].update(floor=22,enter=1)
    obj["deck-B"][6].update(fight2=1)
    obj["deck-E"][6].update(floor=22,both2=1)
    obj["deck-B"][7].update(floor=26,both2=1)
    cases = select(obj)
    require([t["index"] for t in cases]==[0,2,3,4,5,6,7],"case order or tie break")
    require(len({t["seed"] for t in cases})==7 and markdown(cases,obj).count(b"Phase='review'")==7,
            "duplicate or missing case")
    obj["deck-E"][6]["both2"] = 0
    require(len(select(obj))==6,"missing example should be omitted")
    segment = "DECIMILLIPEDE_SEGMENT"
    table = dict(names={"monsters":{segment+"_FRONT":"existing"}},
                 unknown={"monsters":[segment+"_BACK","OTHER"]})
    with patch("act_story.localized",return_value={"names":{"monsters":{segment:"test"}}}) as source:
        segment_titles(None,table)
        source.assert_called_once_with(None,{"monsters":{segment}})
    require(table["names"]["monsters"]=={segment+"_FRONT":"existing",segment+"_BACK":"test（后段）"}
            and table["unknown"]["monsters"]==["OTHER"],"fallback for a shared monster title")
    import hashlib
    raw = b'{"DINGY_DAGGER.title.dingy":"example"}'
    table = dict(names=dict(cards={}),unknown=dict(cards=["DINGY_DAGGER","OTHER"]),
                 sha256=dict(cards=hashlib.sha256(raw).hexdigest()))
    with patch("names0.relic_table",return_value=raw) as source:
        segment_titles(None,table)
        segment_titles(None,table)
        source.assert_called_once_with(None,"cards")
    require(table["names"]["cards"]["DINGY_DAGGER"]=="example（基础名）" and
            table["unknown"]["cards"]==["OTHER"],"level-free card label")
    print("PASS longest run, positive and negative switches, no duplicate seed, missing case")


if __name__=="__main__":
    test()
