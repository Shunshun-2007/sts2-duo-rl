"""Check team score handoffs using standard Python. Never import a model or overwrite a result."""
import argparse
from pathlib import Path
from act_base import require,load
from act_audit import comparisons,FOLDERS
from act_board import registry
from act_scores import aligned
from act_eval import validate


def catalog():
    index,panels = {},set()
    for folder,study,keys,_ in registry():
        d = study["design"]
        require(d["split"]=="test" and set(d["models"])==set(keys),"unexpected split or policies")
        panels.add((d["teams"],d["seeds"]))
        for key in keys:
            require(key not in index,"two studies use the same policy alias")
            index[key] = (study,folder/"scores"/(key+".json"))
    require(len(panels)==1 and set(index)=={k for _,keys,_ in FOLDERS for k in keys},"different test panels")
    return index,panels.pop()[0]


def agreed(key,a,b):
    if a["digest"]==b["digest"]:
        return
    for j,(x,y) in enumerate(zip(a["rows"],b["rows"],strict=True)):
        if x!=y:
            fields = ", ".join(sorted(k for k in x if x[k]!=y[k]))
            raise RuntimeError(f"{key} differs from its other copy starting at seed index {j} ({fields})")
    raise RuntimeError(f"different receipts for {key}")


def read(paths,index,*,complete=False,published=False):
    copies,panels = 0,{}
    for path in paths:
        require(path.is_file() or path.is_dir(),"missing input "+str(path))
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        require(files,"no JSON scores in "+str(path))
        for f in files:
            k = f.stem
            require(f.suffix==".json" and k in index and f.stat().st_size<4*1024*1024,
                    "expected a single registered, portable score JSON: "+f.name)
            reg,ref = index[k]
            d = load(f)
            validate(d,reg,k)
            if k in panels:
                agreed(k,panels[k],d)
                copies += 1
                continue
            if published:
                require(ref.is_file(),"score not yet published for "+k)
                existing = load(ref)
                validate(existing,reg,k)
                agreed(k,existing,d)
            panels[k] = d
    require(panels,"no test scores found")
    if complete:
        require(set(panels)==set(index),"missing policies: "+", ".join(sorted(set(index)-set(panels))))
    for (a,b),scope in comparisons(panels).items():
        if scope in ("boss","early"):
            aligned(panels[a]["rows"],panels[b]["rows"],scope)
    return panels,copies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="*",help="individual score JSONs or directories containing them")
    p.add_argument("--local",type=Path,help="root of this PC's completed acts runs")
    p.add_argument("--published",action="store_true",help="also compare against the public score receipts")
    p.add_argument("--complete",action="store_true",help="require all registered policies")
    a = p.parse_args()
    index,n = catalog()
    if a.local:
        for sub,_,_ in FOLDERS:
            folder = a.local/sub/f"test-{n}"/"share"
            if folder.is_dir():
                a.files.append(folder)
    results,copies = read(a.files,index,complete=a.complete,published=a.published)
    for k,d in sorted(results.items()):
        print(k,d["digest"])
    print("PASS",len(results),"policies,",n,"distinct seeds,",n*len(results),"games.",
          copies,"identical duplicates ignored.", "Matched public scores." if a.published else "Registration checked.")


if __name__=="__main__":
    main()
