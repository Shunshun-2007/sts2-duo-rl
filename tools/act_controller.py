"""Deployable inference. Only public phase, current seat-local scores and features are used."""
from act_base import require
from act_model import inputs, np
from shared_duo import G

PHASES = ("climb","boss","early")


class Phase:
    """Public encounter count, including a battle which ended without a win."""
    def __init__(self):
        self.start = None
        self.in_battle = False
        self.a2 = 0
        self.wins = None

    def observe(self,step,act,boss,combat,wins):
        if not step:
            self.__init__()
        if combat and (not self.in_battle or self.wins!=wins):
            self.start = step
            self.a2 += int(act==2)
        self.in_battle = combat
        self.wins = wins
        if not combat:
            return None
        if act==1:
            return "boss" if boss else "climb"
        if act==2 and self.a2<=2:
            return "early"
        return None

    def read(self,f,q,voc):
        return self.observe(int(f.step_id),1+int(f.gvals[G.ACT_INDEX]),
                            int(f.gvals[G.ROOM_TYPE])==voc.id("enum:RoomType","Boss"),
                            not q.stage,int(f.gvals[G.COMBATS_WON]))


def mapping(g=None,b=None,e=None):
    """Generalization is the control. Each specialist replaces just one deployment slice."""
    return {k:v for k,v in zip(PHASES,(g,b if b is not None else g,e if e is not None else g),strict=True)
            if v is not None}


class CombatPolicy:
    """One host. The projection exposes only a phase selector to the dispatcher."""
    def __init__(self,fused,heads):
        self.fused,self.heads = fused,heads
        self.phase = Phase()
        self.slot = self.pending = None
        self.fixed()

    def perceive(self,f,request,bind,choices,voc):
        require(self.pending is None,"stale request")
        self.slot = self.phase.read(f,request,voc)
        self.pending = self.fused.perceive(f,request,bind,choices,voc)
        return self.pending

    @property
    def calls(self):
        return self.fused.calls

    def fixed(self):
        require(set(self.heads)<=set(PHASES) and self.pending is None and
                all(not m.training and all(not x.requires_grad for x in m.parameters())
                    for m in self.heads.values()),"scope or inference parameters")
        self.fused.fixed()

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"one observation per decision")
        q,self.pending = self.pending,None
        base = self.fused.one(q)
        head = self.heads.get(self.slot)
        info = inputs(q) if head is not None else None
        if info is None:
            return [base]
        z = head.scores(base,info)
        require(np.isfinite(z).all(),"nonfinite combat scores")
        return [z]
