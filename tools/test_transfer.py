"""Check matching, tamper rejection, and the direction of the paired difference in effects."""
from copy import deepcopy
import mode_probe as m


def insist_rejected(fn):
    try:
        fn()
    except (ValueError, KeyError, RuntimeError, TypeError, AssertionError, IndexError):
        return
    raise AssertionError("accepted an invalid evidence packet")


def candidate(mode, key):
    active = int(mode=="Dread" and key.startswith("convert-"))
    rows = [dict(index=i,seed=s,priority=i%2,trace=m.digest([i,key,mode]),
                 four=active,floor=4+active,elite=0,boss=0,a2=0,a3=0,win=0,use=active,boss_use=0,steps=150)
            for i,s in enumerate(m.seeds())]
    counter = dict(mode=mode,teams=m.BATCH,wins=0,deaths=m.BATCH,decisions=m.BATCH*150,**dict.fromkeys(m.ZERO,0))
    result = dict(id="fixture",key=key,mode=mode,native=[counter.copy() for _ in range(m.N//m.BATCH)],rows=rows)
    return result


def main():
    if m.RESERVED.is_file():
        m.plan()
    root = {q:{k:candidate(q,k) for k in m.KEYS} for q in m.MODES}
    for mode,group in root.items():
        for key,item in group.items():
            item["digest"]=m.digest(item)
            m.validate(item,mode,key,"fixture")
    ref = root["Dread"][m.PARENT]
    for change in (lambda v:v["rows"].reverse(),lambda v:v["rows"].pop(),
                   lambda v:v["rows"][0].update(priority=1),lambda v:v.update(mode="Standard"),
                   lambda v:v["rows"][0].update(win=1),lambda v:v["rows"][1].update(use=-1),
                   lambda v:v["rows"][0].update(trace="invalid"),
                   lambda v:v["native"][0].update(debug=1),lambda v:v["native"][0].update(decisions=0)):
        value=deepcopy(ref)
        change(value)
        value.pop("digest")
        value["digest"]=m.digest(value)
        insist_rejected(lambda:m.validate(value,"Dread",m.PARENT,"fixture"))
    insist_rejected(lambda:m.validate(ref,"Dread",m.PARENT,"stale"))
    result=m.differences(root)
    assert result["interaction"]["four"]["change"]==1
    assert result["interaction"]["four"]["ci95"]==[1,1]
    assert result["Dread"]["team~convert"]["floor"]["change"]==1
    assert result["Standard"]["team~convert"]["floor"]["change"]==0
    assert result["Dread"]["team~convert"]["win"]["change"]==0
    print("PASS transfer statistics, pairing and negative cases")


if __name__=="__main__":
    main()
