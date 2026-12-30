"""Shared, seat-local inference for five combat residuals selected by visible opponents."""
from act_base import require
from act_encounter import CUES, SCOPES, visible
from act_controller import CombatPolicy
from act_model import CombatDelta, inputs, np
from act_prep_model import Prepared
from act_choice_world import Choice
import act_confirm as c
from tokens import FOE


def cue(slot,q):
    if slot is None or q.stage:
        return None
    cats = q.view.cats
    return visible(slot,cats[cats[:,0]==FOE,3])


class Targeted(CombatPolicy):
    def __init__(self,base,parent,nets):
        base.arm = parent["arm"]
        self.nets = nets
        self.part = self.used = None
        require(set(parent["heads"])=={"climb","boss","early"},"incomplete combat parent")
        super().__init__(base,{k:CombatDelta.unpack(d) for k,d in parent["heads"].items()})

    def fixed(self):
        super().fixed()
        require(set(self.nets)<=set(CUES) and all(not v.training and all(not p.requires_grad
                for p in v.parameters()) for v in self.nets.values()),"unfrozen deployment")

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"unexpected encounter batch")
        self.part = self.used = None
        q = qs[0]
        key = cue(self.slot,q) if self.nets else None
        if key not in self.nets:
            return super().__call__(qs)
        self.pending = None
        self.used = key
        z = self.fused.one(q)
        info = inputs(q)
        if info is None:
            return [z]
        self.part = (*info,z)
        out = self.nets[key].scores(z,info)
        require(np.isfinite(out).all(),"nonfinite specialist score")
        return [out]


def prepare(base,assets,root,nets,control=False):
    _,route,x,policies = assets
    battle = Targeted(base,policies["deck-E"],nets)
    return battle,Prepared(c.PathAgent(battle,route,3),x,c.REF if control else "ready-both",root)


def policy(base,assets,root,key,menus,nets):
    chosen = {k:CombatDelta.unpack(nets[k]) for k in SCOPES[key]}
    _,core = prepare(base,assets,root,chosen,key=="deck-E")
    return Choice(core,weights={} if key=="deck-E" else menus)
