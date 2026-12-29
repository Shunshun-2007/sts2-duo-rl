"""A missing bar cannot supply damage credit. No game needed for these checks."""
from types import SimpleNamespace as Item

from act_base import require
from act_visible_train import visible_credit
from act_credit import material,team_gain
from act_model import np
from act_roll import Event


def check(values,wanted,least=None):
    events = {}
    for t,hp in enumerate(values):
        p = np.zeros(24,np.float32)
        p[17],p[20] = hp/120,(least or values)[t]/60
        events[15+t] = Event(15+t,t,p,None)
    game = Item(row=dict(target="boss",index=12,lane=0),events=events)
    raw = np.stack([e.public.copy() for e in events.values()])
    note = visible_credit([game])
    after = np.stack([e.public for e in events.values()])
    require(np.array_equal(np.delete(raw,17,axis=1),np.delete(after,17,axis=1)) and
            np.allclose(after[:,17]*120,wanted),"non-HP value changed or wrong credit")
    return note,[material(e) for e in events.values()]


if __name__=="__main__":
    note,values = check([120,100,-1,-1,60,-1],[120,100,100,100,60,60])
    require(note==[[12,0,3,0]] and team_gain(values[1],values[2])==team_gain(values[4],values[5])==0,
            "phantom damage")
    require(check([150,115,80],[150,115,80])[0]==[],"visible HP changed")
    require(check([-1,-1,120],[0,0,0])[0]==[[12,0,2,1]],"unknown opening")
    require(check([120,42,30],[120,120,30],[60,-1,30])[0]==[[12,0,1,0]],"partially hidden group")
    print("PASS complete HP, lost signal, recovery, unknown opening, partially hidden group and zero fictitious gain")
