"""Small portable adversarial examples for reuse across published tables."""
from pathlib import Path
from tempfile import TemporaryDirectory

from act_accounting import count,costs,require
from test_act_choice import reject


def test():
    d = dict(teams=2,steps=9,seconds=1.,rate=9.)
    require(costs(d,prefix=5)["steps"]==9,"unexpected cost")
    for bad in (dict(d,rate=5.),dict(d,seconds=0),dict(d,steps=1),dict(d,seconds=float("nan"))):
        reject(lambda:costs(bad))
    reject(lambda:costs(d,prefix=10))
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"teams.csv"
        head = "policy,index,seed,priority,steps,trace\n"
        group = "a,0,ONE,0,3,g\na,1,TWO,1,6,h\n"
        new = group.replace("a,","b,")
        def rows(data):
            path.write_text(head+data,encoding="utf-8-sig")
        rows(group)
        seen,starts = {},{}
        require(count(path,["a"],seen,starts,2)==(9,0),"actual rows")
        for bad in (group.replace(",g",",x")+new,group+group+new,group+new.splitlines()[0],
                    group+new.replace("ONE","TWO"),group+new.replace("TWO,1","TWO,0")):
            rows(bad)
            reject(lambda:count(path,["b"],dict(seen),dict(starts),2))
        rows(group+new)
        require(count(path,["b"],seen,starts,2)==(9,2),"reference counted twice")
        reject(lambda:count(path,["b"],seen,starts,2))
    print("PASS workload checks reject altered, repeated and missing runs")


if __name__=="__main__":
    test()
