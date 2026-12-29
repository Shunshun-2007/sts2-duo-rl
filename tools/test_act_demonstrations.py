"""Small portable test of the teaching denominator and retry ordering."""
from copy import deepcopy
from act_demonstrations import audit,metrics,digest,L


def main():
    rows = []
    for i in range(4):
        lanes = [[digest([i,j]),32,int(j<i),2,1] for j in range(L)]
        rows.append([i,digest([i,"opening"]),10,digest([i,"source"]),1,"TARGET",lanes])
    tag = dict(study="s",parent="p",goal="early",initial="i",available=4,sources=4,
               pool=digest([x[:4] for x in rows]))
    # Across four seeds there are 0, 1, 2 and 3 wins. The last one contributes only 2.
    total = dict(teams=32,prefix=320,steps=1024,eligible=96,wins=6,recovered=3,kept=5,
                 groups=3,taught=15,seat0=10,seat1=5)
    example = dict(tag,totals=total,proof=[[digest([x[0] for r in rows for x in r[-1]]),
                dict(decisions=1024,teams=32),digest([dict(tag,batch=0),total,{}])]])
    assert audit(example,[[rows,{}]])==rows
    z = deepcopy(rows[-1])
    for lane in z[-1]:
        lane[-2:] = [0,0]
    v = metrics(z,"early")
    assert (v["recovered"],v["kept"],v["groups"],v["taught"])==(1,0,0,0)
    for col,value in ((0,"bad"),(1,31),(2,0),(3,7),(4,-1)):
        copy = deepcopy(rows)
        copy[-1][-1][0][col] = value
        try:
            audit(example,[[copy,{}]])
        except RuntimeError:
            pass
        else:
            raise AssertionError("changed lane accepted")
    print("PASS retry accounting and 5 invalid demonstration receipts")


if __name__=="__main__":
    main()
