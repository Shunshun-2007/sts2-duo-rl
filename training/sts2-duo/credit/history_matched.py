"""Exploratory comparisons with identical prior revisit coefficients at inference.
Only uses the completed history probe and registered greedy panel. No new episodes."""
from base import OUT,HOME,PLAN,REPS,require,load,dump,sha,validated
from history_probe import validate
from records import read_rows
from effects import contrast
from audit import row_ids

PAIRS = {
    "paired_training": ("paired_0","count_only"),
    "paired_full": ("paired_0","paired_h"),
    "mc_full": ("mc_0","mc_h"),
    "paired_credit": ("mc_0","paired_0"),
}


def summarize(out=OUT,dest=None):
    interface,panels = validated(out,live=False)
    hist = validate(out)
    refs = {}
    for name in sorted({s for pair in PAIRS.values() for s in pair}):
        for rep in REPS:
            cell = f"{name}-{rep}"
            no_h = name.endswith("_0")
            where = out/("history" if no_h else "eval/greedy")/cell
            doc = load(where/"done.json")
            require(doc["interface"]==(hist if no_h else interface) and
                    doc["rows_sha256"]==sha(where/"rows.json") and doc["prior"]==PLAN["prior_actor"],
                    "history comparison drift")
            if no_h:
                require(doc["weight"]==PLAN["revisit_weight"],"old count coefficient")
            else:
                require(doc["variant"]==("count_only" if name=="count_only" else "full"),"comparison variant")
            rows = read_rows(where/"rows.json")
            row_ids(rows,panels["dev"],PLAN["preview"],PLAN["dev"]-PLAN["preview"],"dev","greedy")
            refs[name,rep] = rows
    contrasts = {}
    for k,(left,right) in PAIRS.items():
        teams = [(r,refs[left,r],refs[right,r]) for r in REPS]
        c,_ = contrast(teams,"restored")
        contrasts[k]=dict(left=left,right=right,**c)
    z = dict(post_hoc=True,additional_episodes=0,parent=interface,probe=hist,contrasts=contrasts)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"history-matched.json",z)
    return z


if __name__=="__main__":
    for k,v in summarize()["contrasts"].items():
        print(k,v["delta"])
