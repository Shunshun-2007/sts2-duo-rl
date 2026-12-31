"""Offline public verification from a clean checkout. No simulator, torch or credentials required."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
STAGES = ("pilot","training","dev","scores","all")
REPLAYS = {"E-9901":None,"P-9901":"--route","long-E":"--continued","ready-both":"--prepared",
           "ready-sil-E":"--rescue","mirror-B":"--mirror","visible-B":"--visible",
           "ready-deck":"--deck","focus-deck":"--focus","deck-E":"--adapt"}


def verify(through="all"):
    env = dict(os.environ,PYTHONUTF8="1")
    for name in ("DUO_CHECKOUT","DUO_DIST","DUO_SKILL","PYTHONPATH"):
        env.pop(name,None)
    def check(script,*args):
        print("Checking",script,*args,flush=True)
        subprocess.run([sys.executable,"-B","-S",str(TOOLS/("act_"+script+".py")),*args],
                       cwd=ROOT,check=True,env=env)
    check("path_eval","verify")
    check("dev","--through","first")
    check("dev","--through","path")
    check("audit","--pilot")
    if through=="pilot":
        check("proof","--reps","9901")
        check("exposure","--reps","9901")
        return
    check("proof")
    check("progress","--verify")
    if through=="training":
        return
    check("continue","verify")
    check("exposure")
    check("encounters")
    check("prep","verify")
    check("rescue","verify")
    check("demonstrations")
    check("mirror","verify")
    check("visible","verify")
    check("focus","verify")
    check("timing")
    check("adapt","verify")
    for stage in ("continue","ready","rescue","mirror","visible","focus","adapt"):
        check("dev","--through",stage)
    if through=="dev":
        return
    for phase in ("report","switches","path_report","continue_report","prep_report","rescue_report","mirror_report",
                  "visible_report","focus_report","adapt_report","audit","camp","cost","stability","journey","robust","cases","board"):
        check(phase)
    check("confirm_report")
    check("choice_report")
    check("encounter_report")
    check("cross_report")
    check("factor_report")
    check("accounting")
    check("consistency")
    check("followup","--through","factor")
    if through=="scores":
        return
    for name,flag in REPLAYS.items():
        check("twin","verify","--receipt","docs/evidence/acts-seats-"+name+".json",*([flag] if flag else []))
    check("seat_panel","verify")
    check("choice_twin","verify")
    check("encounter_twin","verify")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through",choices=STAGES,default="all")
    a = p.parse_args()
    verify(a.through)
    print("PASS portable A10 evidence through",a.through)
