"""Frozen A10 runs. Fresh native RESETs only, with a separate signed panel lock for blind evaluation."""
import argparse
from pathlib import Path
import uuid
from act_base import (ROOT, TOOL, require, token, digest, normalized, load, atomic, now,
                      SIZES, BATCH, bind, headroom, run_block, read_block, MODE)
from act_scores import score, shape, totals, clean, aligned
from act_plan import training, STREAMS
from act_proof import KEYS, RELEASE, state, signature

TEST_PLAN = ROOT/"docs/evidence/acts-test.json"


def design(lock,split,n,models):
    require(0<n<=SIZES[split] and n%BATCH==0 and split in ("dev","test"),"bad split size")
    return dict(schema="acts-eval/1",training=lock["identity"],split=split,teams=n,batch=BATCH,
                seeds=digest([token(split,i) for i in range(n)]),mode=MODE,ascension=10,models=models,
                primary="Change in probability of entering Act 2: E minus merged. Each of three final EMAs "
                        "separately and averaged over streams. Count one natural team per seed per policy.",
                controls="Potion minus base, card minus base, merged vs both, interaction, G minus merged, "
                         "B minus G at first boss, E minus B at first two Act 2 encounters. "
                         "Each specialist replaces the same general activation only inside its public scope.",
                analysis="Paired by game seed and initial priority. 5000 seed bootstrap replicates for effects. "
                         "Wilson 95% by arm for proportions. Specialist comparisons verify exact opening "
                         "prefixes. Report boss and early Act 2 denominators separately. No corrections for "
                         "secondary metrics. Training retries and development games excluded from the test.",
                sources={f.name:normalized(f) for f in (Path(__file__),TOOL/"act_proof.py",TOOL/"act_scores.py")})


def lock_test(lock,n=None,write=False):
    models = {k:signature(state(RELEASE,lock,k)) for k in KEYS}
    if write and not TEST_PLAN.exists():
        d = design(lock,"test",n,models)
        atomic(TEST_PLAN,dict(design=d,identity=digest(d),utc=now()))
    record = load(TEST_PLAN)
    actual = record["design"]["teams"]
    require((not n or n==actual) and record["design"]==design(lock,"test",actual,models)
            and record["identity"]==digest(record["design"]),"changed test protocol, version or policies")
    return record


def evaluate_spec(lock,root,key,split,n):
    weights = state(root,lock,key)
    if split=="test":
        study = lock_test(lock,n)
        require(signature(weights)==study["design"]["models"][key],"different test weights")
        return study,weights
    d = design(lock,split,n,{key:signature(weights)})
    return dict(design=d,identity=digest(d)),weights


def validate(data,reg,key):
    design = reg["design"]
    split,n = design["split"],design["teams"]
    require(set(data)=={"id","key","rows","native","digest"} and data["key"]==key and key in design["models"]
            and data["id"]==reg["identity"] and len(data["rows"])==n and len(data["native"])==n//BATCH
            and data["digest"]==digest({k:v for k,v in data.items() if k!="digest"}),"eval identity or data")
    for i,r in enumerate(data["rows"]):
        shape(r,split,i)
    for j,native in enumerate(data["native"]):
        require(native==clean(data["rows"][j*BATCH:(j+1)*BATCH]),"native total mismatch")
    return data["rows"]


def compare_prefixes(runs):
    for rep in STREAMS:
        for first,second,phase in (("G","B","boss"),("B","E","early")):
            a,b = (runs.get(f"{k}-{rep}") for k in (first,second))
            if a is not None and b is not None:
                aligned(a,b,phase)


def controller(base,w):
    from act_model import CombatDelta
    from act_controller import CombatPolicy, mapping
    base.arm = w["arm"]
    hd = w["heads"]
    g,b,e = [CombatDelta.unpack(hd[k]) if k in hd else None for k in ("climb","boss","early")]
    return CombatPolicy(base,mapping(g,b,e))


def result(out,reg,key,pi,*,auxiliary=None):
    split,n = reg["design"]["split"],reg["design"]["teams"]
    require(auxiliary in (None,"path","continue"),"unknown evaluation directory")
    root = out/auxiliary if auxiliary else out
    folder = root/f"{split}-{n}"/key
    folder.mkdir(parents=True,exist_ok=True)
    data = dict(id=reg["identity"],key=key,rows=[],native=[])
    elapsed = 0.
    for j in range(n//BATCH):
        headroom(out)
        tag = dict(id=reg["identity"],key=key,offset=j*BATCH)
        path = folder/f"done-{j:03}.json"
        idx = range(j*BATCH,(j+1)*BATCH)
        fresh = not path.exists()
        if fresh:
            require(pi is not None,"missing evaluation run")
            block = folder/f"batch-{j:03}-{uuid.uuid4().hex[:10]}"
            block.mkdir()
            mark = dict(**tag,**run_block(block,pi,idx,split))
            pi.fixed()
        else:
            mark = load(path)
        require(all(mark[k]==v for k,v in tag.items()),"changed policy or evaluation design")
        raw,native = read_block(folder,mark,idx,split)
        rows = [score(r) for r in raw]
        for i,r in zip(idx,rows,strict=True):
            shape(r,split,i)
        require(native==clean(rows),"bad evaluation block")
        if fresh:
            atomic(path,mark)
        data["rows"].extend(rows)
        data["native"].append(native)
        elapsed += mark["seconds"]
        t = totals(data["rows"])
        print(now()[11:19],split,key,t["teams"],"/",n,"4+",t["four"],"boss",t["boss"],"pass",t["enter"],
              "a2 wins",t["one2"],t["two2"],"best",t["best"],"sps",round(t["steps"]/elapsed,1),flush=True)
    data["digest"] = digest(data)
    rows = validate(data,reg,key)
    share = folder.parent/"share"
    share.mkdir(exist_ok=True)
    path = share/(key+".json")
    if not path.exists():
        atomic(path,data)
    require(load(path)==data,"portable result changed")
    return rows


def run(args):
    lock,bank = training()
    if args.phase=="seal":
        print("TEST LOCK",lock_test(lock,args.size,True)["identity"])
        return
    from checks import checksum
    from act_merged import Fused
    split = args.phase
    out = args.out
    headroom(out)
    bind(out,bank)
    keys = args.keys or list(KEYS)
    require(keys and len(set(keys))==len(keys) and set(keys)<=set(KEYS),"unknown or duplicate eval key")
    root = RELEASE if args.published or split=="test" else out/"learn"
    size = args.size or (128 if split=="dev" else 0)
    specs = {key:evaluate_spec(lock,root,key,split,size) for key in keys}
    base = None if args.audit else Fused(args.parent,bank)
    runs = {}
    with checksum(args.native):
        for key,(reg,w) in specs.items():
            pi = controller(base,w) if base else None
            runs[key] = result(out,reg,key,pi)
            compare_prefixes(runs)
            print("DONE",key,totals(runs[key]),flush=True)
    if base:
        base.fixed()
    print("PASS",split,keys,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("dev","test","seal"))
    p.add_argument("--parent",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--native",type=Path)
    p.add_argument("--keys",nargs="+",choices=KEYS)
    p.add_argument("--size",type=int,default=0)
    p.add_argument("--published",action="store_true")
    p.add_argument("--audit",action="store_true")
    run(p.parse_args())
