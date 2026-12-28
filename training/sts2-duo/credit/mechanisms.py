"""What actually changed when one learned head was removed? Local strings only.
Descriptive counts, no training use and no assumptions about unchosen rooms."""
from base import OUT,HOME,Path,E,REPS,FAMILIES,PICK,ROUTE,GATE,require,load,dump
from audit import eval_dir
from records import read_rows
from stats_two import outcome
from behavior_two import move
from assign import first_divergence,same_prefix
from effects import table
from collections import defaultdict,Counter
from statistics import mean
import argparse


def action(s):
    if s.startswith(ROUTE):
        return s.split("/")[1]
    if s.startswith(PICK):
        return "take"
    if s==GATE:
        return "open"
    return s.rsplit("/",1)[-1]


def tier(r):
    return r["starts"][1] if len(r["starts"])==2 else None


def change(x,y,f):
    same_prefix(x,y)
    kind = first_divergence(x,y)
    a,b = tier(x),tier(y)
    both = a is not None and b is not None
    old,new = outcome(x),outcome(y)
    result = "unresolved" if None in (old,new) else "plus" if new>old else "minus" if new<old else "same"
    row = dict(index=x["index"],seed=x["seed"],first_hp=sum(x["first_hp"]) if x["first_hp"] is not None else None,
               old_y=old,new_y=new,result=result,changed=kind is not None,seat=None,floor=None,
               old_move="",new_move="",transition="same",both_second=both,
               old_enemy="|".join(a["enemies"]) if a else "",new_enemy="|".join(b["enemies"]) if b else "",
               old_floor=a["floor"] if a else None,new_floor=b["floor"] if b else None,
               old_start_hp=sum(a["hp"]) if a else None,new_start_hp=sum(b["hp"]) if b else None,
               old_end_hp=sum(x["end_hp"]),new_end_hp=sum(y["end_hp"]),
               deck_changed=both and x["b2_decks"]!=y["b2_decks"],
               enemy_changed=both and a["enemies"]!=b["enemies"])
    if kind is not None:
        require(kind==f,"intervention not isolated")
        u,v = next((u,v) for u,v in zip(x["menu"],y["menu"]) if u!=v)
        def group(m):
            return "non_vote" if kind==2 and not move(m).startswith(ROUTE) else action(move(m))
        row.update(seat=u["seat"]+1,floor=u["floor"],old_move=move(u),new_move=move(v),
                   transition=group(u)+" -> "+group(v))
    return row


def summarize_rows(rows):
    changed = [r for r in rows if r["changed"]]
    outcomes = Counter(r["result"] for r in rows)
    t = defaultdict(Counter)
    for r in changed:
        key = r["transition"]
        t[key]["n"]+=1
        t[key][r["result"]]+=1
    common = [r for r in rows if r["both_second"]]
    moved = [r for r in common if r["changed"]]
    diff = [r["new_floor"]-r["old_floor"] for r in moved]
    win_changes = [r for r in rows if r["result"] in ("plus","minus")]
    return dict(n=len(rows),changed=len(changed),outcomes=dict(outcomes),
         transitions={k:dict(t[k]) for k in sorted(t,key=lambda s:-t[s]["n"])},
         changed_both_second=len(moved),both_second=len(common),
         earlier=sum(x<0 for x in diff),later=sum(x>0 for x in diff),
         moved_floor_diff=mean(diff) if diff else None,
         enemy_changes=sum(r["enemy_changed"] for r in moved),
         deck_changes=sum(r["deck_changed"] for r in moved),
         switched_encounter=sum(r["enemy_changed"] for r in win_changes),
         switched_same_encounter=sum(r["both_second"] and not r["enemy_changed"] for r in win_changes),
         switched_missing_second=sum(not r["both_second"] for r in win_changes))


def analyze(out=OUT,dest=None):
    results = {}
    changed = []
    for method in E["modes"]:
        results[method]={}
        by = defaultdict(list)
        for rep in REPS:
            full = read_rows(eval_dir(out,f"paired_h-{rep}",method)/"rows.json")
            for f,k in enumerate(FAMILIES):
                off = read_rows(eval_dir(out,f"no_{k}-{rep}",method)/"rows.json")
                rs = [dict(mode=method,rep=rep,head=k,**change(x,y,f))
                      for x,y in zip(off,full,strict=True)]
                changed.extend(r for r in rs if r["changed"])
                by[k].extend(rs)
        for k,rows in by.items():
            results[method][k] = dict(pooled=summarize_rows(rows),
                reps={str(rep):summarize_rows([r for r in rows if r["rep"]==rep]) for rep in REPS})
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"mechanisms.json",results)
        if changed:
            table(dest/"mechanisms.csv",changed)
    return results


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,default=OUT)
    arg.add_argument("--dest",type=Path,default=HOME/"results")
    for mode,d in analyze(**vars(arg.parse_args())).items():
        print(mode,d["route"]["pooled"])
