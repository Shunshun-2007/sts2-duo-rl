"""Floor coverage of the short task only, separate from any full-game benchmark."""
from base import OUT,HOME,REPS,ARMS,PLAN,load,dump,require
from effects import table
from records import read_rows
from collections import Counter


def report(out=OUT,dest=None):
    result = {}
    example = None
    for group in ("training","greedy_paired_h","sample_paired_h"):
        a,b = Counter(),Counter()
        paths = sorted((out/"train").glob("*/epoch-*.json")) if group=="training" else [
            out/"eval"/group.split("_")[0]/f"paired_h-{r}"/"rows.json" for r in REPS]
        for path in paths:
            rows = load(path)["rows"] if group=="training" else read_rows(path)
            for x in rows:
                f = x["starts"]
                a[str(f[0]["floor"])]+=1
                if len(f)==2:
                    b[str(f[1]["floor"])]+=1
                    if group=="training" and (not example or f[1]["floor"]>example["floor"]):
                        example = dict(floor=f[1]["floor"],source=path.relative_to(out).as_posix(),row=x)
        result[group]=dict(first=dict(a),second=dict(b),n=a.total(),n_second=b.total(),
                           farthest=max(map(int,b)))
    require(result["training"]["n"]==len(ARMS)*len(REPS)*16*48 and
            all(result[m+"_paired_h"]["n"]==len(REPS)*(PLAN["dev"]-PLAN["preview"]) for m in ("sample","greedy")),
            "depth count drift")
    if dest:
        dump(dest/"two-depth.json",dict(summary=result,deepest_training_example=example))
        rows = [dict(group=group,battle=key,floor=k,count=h[str(k)])
                for group,s in result.items() for key in ("first","second") for h in [s[key]] for k in sorted(map(int,h))]
        table(dest/"two-depth.csv",rows)
    return dict(summary=result,deepest_training_example=example)


if __name__=="__main__":
    info = report(OUT,HOME/"results")
    print(info["summary"],info["deepest_training_example"]["source"])
