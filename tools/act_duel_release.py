"""Recompute the paired A10 first-act evidence, without PyTorch, a game installation or local saves."""
import argparse
from types import SimpleNamespace

import act_duel_bank as bank
import act_duel_eval as first
import act_duel_export as export
import act_duel_flow as flow
import act_duel_report as original
import act_duel_twin as twin
import act_relative as rel
import act_relative_eval as second
import act_relative_report as relative
import act_selected_actions as actions
import act_selected_report as selected
from act_base import ROOT,require


def verify(through,duel_until=0,relative_until=0):
    require(through=="seats" or not (duel_until or relative_until),"only apply a prefix to seat proofs")
    bank.main(SimpleNamespace(action="verify"))
    for stage in ("train","dev"):
        original.main(stage,False)
        relative.main(stage,False)
    a,*_,choice = first.design("test")
    b,_,_,_,_,selection,_ = second.design("test")
    require(a!=b and selection[rel.ABS]==choice and
            selection["winner"] in rel.ARMS[1:] and set(bank.tokens("test")).isdisjoint(rel.panel()),
            "mismatched freezes or overlapping evidence")
    export.verify(check_scores=through in ("scores","selected","seats"))
    print("PASS frozen weights and disjoint panels",choice,selection["winner"],flush=True)
    if through=="frozen":
        return
    original.main("test",False)
    flow.main(False,False)
    actions.verify(first=True)
    if through=="duel":
        return
    relative.main("test",False)
    flow.main(True,False)
    if through in ("selected","seats"):
        selected.main(False)
        actions.verify()
    if through=="seats":
        for split,size in ((False,duel_until),(True,relative_until)):
            twin.main(SimpleNamespace(action="verify",relative=split,until=size,out=ROOT))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--through",choices=("frozen","duel","scores","selected","seats"),default="frozen")
    cli.add_argument("--duel-until",type=int,default=0)
    cli.add_argument("--relative-until",type=int,default=0)
    a = cli.parse_args()
    verify(a.through,a.duel_until,a.relative_until)
    print("PASS public offline evidence through",a.through)
