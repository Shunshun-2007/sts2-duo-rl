"""Pin the semantic host interface and provenance independently of local build timestamps."""
import sys,os,json,subprocess,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"a0"))
from registry import *
from project import GAME,CATALOG,VOCAB,HIDE,EXE
REV="192d5c650e8156481db515c67fc5fa182e6c7a13"
PATCH="7dbdf7ff4dbfb4e9fe4858a5e797490212e4e63b197ad0d700195de5ae16bba9"


def normalized(file):
    return hashlib.sha256(Path(file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def portable_host():
    expected=load(EVID/"registration.json")["identity"]["host"]
    actual=verify_host()
    fields=("sts2_sha256","driver_api_version","patch_hash","vocab_hash_hex","catalog_hash_hex")
    require(all(actual[k]==expected[k] for k in fields),"runtime rule, vocabulary or catalog mismatch")
    patch=SKILL/"assets/spirehost-v01150/duo.patch"
    require(sha(patch)==PATCH,"unexpected local host patch")
    def git(*args):
        return subprocess.run(["git","-C",str(SRC),*args],capture_output=True,check=True,
                              timeout=90,creationflags=HIDE).stdout.decode().strip()
    require(git("rev-parse","HEAD")==REV,"wrong SpireNet revision")
    git("apply","--reverse","--check",str(patch))
    source=load(BASE/"host-files.json")
    require(source and all(normalized(SRC/k)==v for k,v in source.items()),"host sources or protocol differ")
    return dict(runtime=actual,dist=sha(DIST/"dist.json"),contract=dict(
        game=GAME,vocab=hex(VOCAB),catalog=hex(CATALOG),api=actual["driver_api_version"],
        patches=actual["patch_hash"],repo=REV,port=PATCH,source=digest(source),
        protocol="duo-local-shared-v1",flags=FLAGS,manual_gold=True))


def try_native():
    base,parts=verified0(live=False)
    build=portable_host()
    print("Game",build["runtime"]["sts2_sha256"],"contract",digest(build["contract"]),
          "local-dist",build["dist"],"prior",base,flush=True)
    return base,build


def smoke(folder,limit):
    from baseline import run,compare
    from agent0 import runtime,prior,sealed
    from checks import checksum
    from evaluate0 import deploy,digests,MAIN
    from visible import project0
    key0,build=try_native()
    runtime()
    old=prior()
    expected=read_rows(EVID/"baseline-qa/first/traces.jsonl.gz")[:limit]
    jobs=[(r["seed"],r["index"],"qa") for r in expected]
    folder.mkdir(exist_ok=False,parents=True)
    dump(folder/"build.json",build)
    records={}
    with checksum(None):
        for name in ("baseline",MAIN):
            d=digests(name)
            model=deploy(name,old,key0)
            rows=run(folder/name,jobs,model,digest(build["contract"]),d["policy_sha256"],1,
                     None if name=="baseline" else project0)
            if name=="baseline":
                compare(rows,expected)
            records[name]=[[r["seed"],r["trace"],r["steps"],r["highest_floor"]] for r in rows]
            sealed(old)
    dump(folder/"proof.json",dict(contract=digest(build["contract"]),episodes=records))
    print("PASS actual reference actions and native counters",len(jobs),"seeds, two actors",flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["offline","host","smoke"])
    parser.add_argument("--out",type=Path)
    parser.add_argument("--runs",type=int,choices=range(1,13),default=2)
    a=parser.parse_args()
    if a.command=="offline":
        from evaluate0 import identify,MAIN
        print("PASS pinned A0",verified0()[0],"initial model",identify(MAIN)[0])
    elif a.command=="host":
        try_native()
    else:
        require(a.out,"set a fresh --out")
        smoke(a.out,a.runs)
