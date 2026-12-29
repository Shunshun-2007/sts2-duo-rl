"""Separately locked route ablation. Reuse the original team score and seed checks."""
from pathlib import Path
import argparse
from act_base import (ROOT, TOOL, ROUTE, digest, load, require, atomic, normalized, now,
                      SIZES, BATCH, MODE, token, bind, headroom)
from act_eval import lock_test, controller, result
from act_plan import STREAMS, training
from act_proof import RELEASE, state, signature
from act_path import FILE, verify, train, rerank

PATH_TEST = ROOT/"docs/evidence/acts-path-test.json"
PATH_KEYS = ("M",*(f"P-{r}" for r in STREAMS))
DEV_KEYS = (*PATH_KEYS,"L-9901")


def base_key(key):
    require(key in DEV_KEYS,"unknown routing policy")
    return "merged" if key=="M" else "E-"+key.split("-")[1]


def deployment(d,root,lock,key):
    weights = state(root,lock,base_key(key))
    depth = 1 if key.startswith("L-") else 3
    return dict(base=signature(weights),depth=depth,path=d["identity"]),weights


def design(lock,split,n,models,primary=None):
    require(split in ("dev","test") and 0<n<=SIZES[split] and n%BATCH==0,"invalid auxiliary panel")
    return dict(schema="acts-path-eval/1",training=lock["identity"],split=split,teams=n,
        batch=BATCH,mode=MODE,ascension=10,models=models,main=primary,
        seeds=digest([token(split,i) for i in range(n)]),
        intervention="Rank only Act 1 travel candidates. Preserve top travel logit and item scores. "
          "M adds the path scorer to merged. P adds it to each final E. "
          "L uses only immediate nodes and is strictly a development diagnostic.",
        comparison="Secondary study. P minus E, with each seed shared by the three streams. "
          "M minus merged isolates routing before specialist training. P minus M measures the "
          "combat package under the new route policy. P minus merged is the total effect. "
          "No additional draws, substitutions or pooling with primary estimates.",
        metrics="Entry to Act 2, exposure to the first boss, first two Act 2 wins and survival. "
          "Team-level paired bootstrap by seed with 5000 samples. Report all streams. "
          "No multiplicity or training-stream correction. Conditional boss rates are descriptive.",
        sources={p.name:normalized(p) for p in (Path(__file__),TOOL/"act_eval.py",TOOL/"act_path.py",
                    TOOL/"act_scores.py",TOOL/"act_proof.py",ROUTE.parent/"two/menu.py")})


def path_test(lock,d,write=False):
    main = lock_test(lock)
    n = main["design"]["teams"]
    models = {k:deployment(d,RELEASE,lock,k)[0] for k in PATH_KEYS}
    require(all(v["base"]==main["design"]["models"][base_key(k)] for k,v in models.items()),
            "different main arm")
    spec = design(lock,"test",n,models,main["identity"])
    require(spec["seeds"]==main["design"]["seeds"],"different test panel")
    if write and not PATH_TEST.exists():
        atomic(PATH_TEST,dict(design=spec,identity=digest(spec),utc=now()))
    reg = load(PATH_TEST)
    require(reg["design"]==spec and reg["identity"]==digest(spec),"path study drift")
    return reg


class PathAgent:
    def __init__(self,core,weights,depth):
        self.core,self.weights,self.depth = core,weights,depth
        self.original = digest(weights)
        self.act1 = None

    @property
    def calls(self):
        return self.core.calls

    def fixed(self):
        self.core.fixed()
        require(self.act1 is None and digest(self.weights)==self.original,"changed path parameters")

    def perceive(self,f,q,bind,choices,voc):
        from shared_duo import G
        require(self.act1 is None,"stale request")
        self.act1 = int(f.gvals[G.ACT_INDEX])==0
        return self.core.perceive(f,q,bind,choices,voc)

    def __call__(self,qs):
        require(self.act1 is not None,"missing observation")
        applied,self.act1 = self.act1,None
        result = self.core(qs)
        if applied and qs[0].stage:
            return [rerank(qs[0],result[0],self.weights,self.depth)]
        return result


def run(a):
    lock,bank = training()
    if a.phase=="fit":
        d = train(a.out,bank)
        summary = load(a.out/"bank/summary.json")
        verify(d,bank,summary)
        dest = a.out/"path/model.json"
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            atomic(dest,d)
        require(load(dest)==d,"changed fit")
        print("FIT",d["cv"],d["identity"],flush=True)
        if a.export:
            verify(d,bank,load(RELEASE/"bank.json"))
            if not FILE.exists():
                atomic(FILE,d)
            require(load(FILE)==d,"changed export")
        return
    pub = a.phase!="dev" or a.published
    d = load(FILE if pub else a.out/"path/model.json")
    weights = verify(d,bank,load(RELEASE/"bank.json" if pub else a.out/"bank/summary.json"))
    if a.phase=="verify":
        print("PASS path statistics, ridge fit and team-fold predictions",d["cv"],d["identity"])
        return
    if a.phase=="seal":
        print("PATH LOCK",path_test(lock,d,True)["identity"])
        return
    reg = path_test(lock,d) if a.phase=="test" else None
    keys = a.keys or (PATH_KEYS if reg else ("L-9901","P-9901"))
    require(len(set(keys))==len(keys) and set(keys)<=set(PATH_KEYS if reg else DEV_KEYS),
            "unknown or duplicate arm")
    n = reg["design"]["teams"] if reg else (a.size or 128)
    require(not a.size or n==a.size,"different test budget")
    bind(a.out,bank)
    headroom(a.out)
    from act_merged import Fused
    from checks import checksum
    base = None if a.audit else Fused(a.parent,bank)
    with checksum(a.native):
        for key in keys:
            spec,w = deployment(d,RELEASE if pub else a.out/"learn",lock,key)
            if reg:
                require(reg["design"]["models"][key]==spec,"different auxiliary model")
                study = reg
            else:
                ds = design(lock,"dev",n,{key:spec})
                study = dict(design=ds,identity=digest(ds))
            agent = PathAgent(controller(base,w),weights,spec["depth"]) if base else None
            result(a.out,study,key,agent,auxiliary="path")
    if base:
        base.fixed()
    print("PASS",a.phase,keys)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("fit","seal","verify","dev","test"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--published",action="store_true")
    p.add_argument("--export",action="store_true")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--size",type=int)
    p.add_argument("--keys",nargs="+",choices=DEV_KEYS)
    run(p.parse_args())
