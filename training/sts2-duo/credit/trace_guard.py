"""Post-run exception for one pair of native action-index hashes.
The original registration, raw traces, scorer and training checks never change.
Accept no other pair and require every full response frame to match."""
from base import OUT,PLAN,sha,require,load,validated,dump,HOME,Path
from assign import first_divergence,same_prefix
from audit_two import reconcile
from records import read_rows
from collections import Counter
import argparse

FILES = {
    "count_only-4803":"ec585f415e5870b29bd86d66aaa0ccbf4b67ad8629250cd399ca106bd92005f0",
    "paired_h-4803":"994b093bbbc23e207b17074333a5dd9209560f42247cc1469432e91e63a09d10",
}
OMIT = {"wall_s","opening_s","lane","episode"}


def equal(a,b,ignore):
    return set(a)==set(b) and all(a[k]==b[k] for k in a if k not in ignore)


def verify_marks(a,b):
    require(len(a)==len(b)==39,"wrong second battle")
    worst = 0.
    diff = []
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        require(equal(x,y,{"batch","logits","selected"}) and x["step"]==70+j,
                "a response frame, seat or legal choice differs")
        worst = max(worst,max(abs(v-w) for v,w in zip(x["logits"],y["logits"],strict=True)))
        for m in (x,y):
            require(len(m["choices"])==len(m["logits"]) and
                    m["selected"]==max(range(len(m["logits"])),key=m["logits"].__getitem__),"not greedy")
        if x["selected"]!=y["selected"]:
            u,v = [m["choices"][m["selected"]] for m in (x,y)]
            require(j==37 and x["step"]==107 and u["card"]=="STRIKE_SILENT" and u["verb"]=="PLAY_CARD"
                    and equal(u,v,{"pos","native","source"}) and {u["pos"],v["pos"]}=={3,4}
                    and u["upgrade"]==0 and u["target"]==2 and x["seat"]==0,"unexplained action")
            margins = [abs(t["logits"][x["selected"]]-t["logits"][y["selected"]]) for t in (x,y)]
            require(max(margins)<1.e-6 and min(margins)==0 and x["batch"][1]!=y["batch"][1],
                    "not the recorded near tie")
            diff.append(dict(step=x["step"],choices=[u,v],batch=[x["batch"],y["batch"]],margins=margins,
                             before=x["frame"],after=a[j+1]["frame"]))
    require(len(diff)==1 and worst<1.e-6,"unexpected drift")
    return dict(steps=len(a),max_abs=worst,change=diff[0])


def verify(out=OUT,dest=None):
    interface,_ = validated(out,live=False)
    rows = {}
    marks = []
    counters = Counter()
    for name,expected in FILES.items():
        folder = out/"numeric/greedy-77"/name
        require(sha(folder/"replay.json")==expected,"unexpected batch replay")
        doc = load(folder/"replay.json")
        ref = out/"eval/greedy"/name
        old = load(ref/"done.json")
        require(old["rows_sha256"]==sha(ref/"rows.json") and doc["match"] and doc["index"]==77 and
                doc["interface"]==interface==old["interface"] and doc["case"]==name and
                doc["actor"]==old["ema"] and doc["prior"]==PLAN["prior_actor"] and
                doc["range"]==[64,96] and doc["method"]=="greedy","bad source")
        source = read_rows(ref/"rows.json")[64-PLAN["preview"]:96-PLAN["preview"]]
        require(len(source)==32 and all(equal(x,y,OMIT) for x,y in zip(source,doc["rows"],strict=True)),
                "original batch not identically reproduced")
        require(doc["counters"]==reconcile(folder/"hosts",doc["rows"]),"host mismatch")
        counters.update(doc["counters"])
        row = source[77-64]
        require(row["index"]==77 and row["seed"]=="51A19D7A3V2X" and sum(row["counts"][2])==39,
                "case not identified")
        rows[row["trace"]] = row
        marks.append(doc["marks"])
    proof = verify_marks(*marks)
    a,b = rows.values()
    require(equal(a,b,OMIT|{"trace","targets"}) and a["result"]=="two_wins"
            and a["end_hp"]==[25,45],"outcome mismatch")
    result = dict(native=dict(counters),interface=interface,index=77,seed=a["seed"],
                  traces=list(rows),result=a["result"],end_hp=a["end_hp"],**proof)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"numeric.json",result)
    return result,rows


def observed(a,b,out=OUT):
    # Preserve strict behavior for every training pair, other menus, changed
    # outcomes, unknown hashes and any record lacking both exact replays.
    if a["trace"]!=b["trace"] and a["menu"]==b["menu"] and a.get("index")==77 and (
            a.get("method"),a.get("split"),a.get("seed"))==("greedy","dev","51A19D7A3V2X"):
        same_prefix(a,b)
        _,known = verify(out)
        require(set(known)=={a["trace"],b["trace"]} and
                all(equal(r,known[r["trace"]],OMIT) for r in (a,b)),"unregistered trace mismatch")
        return None
    return first_divergence(a,b)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--dest",type=Path)
    a = ap.parse_args()
    print(verify(a.out,a.dest)[0])
