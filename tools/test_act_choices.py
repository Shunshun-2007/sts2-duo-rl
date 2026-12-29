"""Regression for first-change attribution. Later actions never get a second vote."""
from collections import Counter
from act_choices import action,report,update,verify
from act_base import require


def main():
    def row(v,label=None):
        return dict(moves=[[0,1,v,0,2]],menu=[] if not label else [dict(step=0,move=label)])
    def score(i):
        return dict(boss=1,enter=i,both2=i,floor=16+6*i)
    a,b = score(0),score(1)
    x,y = row(11,"CHOOSE_OPTION/CARD_REWARD_ALT/SKIP"),row(12,"PICK_OFFER_CARD/TEST+0")
    require(action(row(1),0)=="结束回合" and action(row(3),0)=="出牌" and
            action(row(4),0)=="使用药水" and action(row(5),0)=="丢弃药水","wrong combat category")
    c = {}
    update(c,x,y,0,1,a,b)
    update(c,y,x,0,1,b,a)
    update(c,y,y,0,1,b,b)
    scope = Counter(changed=3,seat1=3)
    scores = {"old":dict(rows=[a,b,b,a]),"new":dict(rows=[b,a,b,a])}
    text = report(dict(choices={"old_new":c},scope={"old_new":scope}),[("old","new")],scores)
    require("跳过 → 拿牌" in text.decode("utf-8") and c["拿牌 → 跳过"]["enter_loss"]==1,
            "missed first choice")
    c["跳过 → 拿牌"]["enter_gain"] = 0
    try:
        verify(c,scope,scores["old"]["rows"],scores["new"]["rows"])
    except RuntimeError:
        print("PASS paired gain, loss, selection family and inconsistent-score rejection")
        return
    raise RuntimeError("wrong switch count accepted")


if __name__=="__main__":
    main()
