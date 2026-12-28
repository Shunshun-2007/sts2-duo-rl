"""Synthetic unit fixtures exist only in memory. They are not live-client evidence."""
import copy,unittest
from compare import compare,GAME


def sample(seat):
    header=dict(Schema="duo-observer/1",Version="0.1.0",Game=GAME,Code="a"*32,Role=("Host","Client")[seat],
                Seat=seat,Mode="Standard",Ascension=10,Seats=["SILENT"]*2,Platform="Steam")
    rows=[]
    def add(phase,owner=-1,action="None"):
        n=len(rows)
        state=dict(Act=1,Floor=1,Room="Monster",Phase="PlayPhase",Round=1,Team=[[30,60,0,2,0],[22,60,7,0,0]],
                   Enemies=[[10,40,2]])
        rows.append(dict(Seq=n,ElapsedMs=n*(2+seat),Phase=phase,Owner=owner,Action=action,
                         Card="QA_CARD" if phase=="applied" and action=="PlayCardAction" else None,State=state))
    add("open")
    add("room")
    add("vote",seat)
    for i in (0,1):
        name=["PlayCardAction","EndPlayerTurnAction"][i]
        if i==seat:
            add("request",i,name)
        add("queue",i,name)
        add("begin",i,name)
        if i==seat:
            add("choice",seat)
        add("applied",i,name)
    add("close")
    return header,rows


class ObserverTests(unittest.TestCase):
    def test_good(self):
        r=compare(sample(0),sample(1))
        self.assertEqual(r["status"],"aligned")
        self.assertEqual(r["anchors"],[5,5])
        self.assertFalse(r["policy_executed_by_observer"])

    def test_header(self):
        for k,v in (("Role","Host"),("Seat",0),("Game","ab"),("Mode","Dread"),
                    ("Code","b"*32),("Ascension",0),("Platform","None"),("Seats",["SILENT"])):
            b=sample(1)
            b[0][k]=v
            with self.assertRaises(ValueError):
                compare(sample(0),b)

    def test_truncation_and_order(self):
        for index in (0,2,5,-1):
            h,y=sample(1)
            y.pop(index)
            with self.assertRaises(ValueError):
                compare(sample(0),(h,y))
        h,y=sample(1)
        y[2],y[3]=y[3],y[2]
        with self.assertRaises(ValueError):
            compare(sample(0),(h,y))

    def test_drift(self):
        b=sample(1)
        y=next(r for r in b[1] if r["Phase"]=="applied")
        y["State"]["Team"][0][0]-=1
        r=compare(sample(0),b)
        self.assertEqual(r["status"],"different")
        self.assertEqual(r["first_difference"]["fields"],["State.Team"])
        self.assertEqual(r["first_difference"]["checkpoint"],2)

    def test_no_private_fields(self):
        b=sample(1)
        b[1][4]["State"]["Hand"]=["forbidden"]
        with self.assertRaises(ValueError):
            compare(sample(0),b)

    def test_missing_begin(self):
        b=sample(1)
        x=next(row for row in b[1] if row["Phase"]=="begin")
        x["Phase"]="queue"
        self.assertEqual(compare(sample(0),b)["status"],"review")

    def test_too_short(self):
        def short(x):
            h,y=x
            y=[y[0],y[-1]]
            y[-1]["Seq"]=1
            return h,y
        self.assertEqual(compare(short(sample(0)),short(sample(1)))["status"],"insufficient")


if __name__=="__main__":
    unittest.main()
