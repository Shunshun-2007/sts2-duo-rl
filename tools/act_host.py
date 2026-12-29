"""Isolated host with an instance-sensitive power tooltip encoder. Keep the old parent contract intact."""
from functools import lru_cache
from pathlib import Path
import json
import subprocess
import threading
from time import perf_counter

from act_base import ROOT, ROUTE, require, load, normalized, sha
from platform_duo import GAME, VOCAB, CATALOG, HIDE, REV, PATCH, DIST
from venue import Arenas as OriginalArenas, RunLane

TEMPLATE = "host/SpireHost.Obs/Vocab/Templates.cs"
FIXED = "9abb70dd2b6ecca6ca0291f42fe04706b9a5446ba76cd85190fc162c296e13ad"


@lru_cache(None)
def host():
    config = load(ROOT/".local/acts-host.json")
    new = Path(config["dist"]).resolve(strict=True)
    src = Path(config["checkout"]).resolve(strict=True)
    require(new!=DIST.resolve() and new.parent==src/"host/dist" and
            sha(new/"dist.json")==config["manifest"],"separate act deployment required")
    def git(*args):
        return subprocess.run(["git","-C",str(src),*args],creationflags=HIDE,check=True,
                              capture_output=True,timeout=90).stdout.decode("utf-8").strip()
    require(git("rev-parse","HEAD")==REV,"different SpireNet checkout")
    patch = ROOT/"skills/sts2-duo-rl/assets/spirehost-v01150/duo.patch"
    require(sha(patch)==PATCH,"changed game port")
    git("apply","--reverse","--check",str(patch))
    files = load(ROUTE/"host-files.json")
    require(TEMPLATE not in files and normalized(src/TEMPLATE)==FIXED and
            all(normalized(src/name)==code for name,code in files.items()),"changed act source or protocol")
    changed = set(git("diff","--name-only","HEAD").splitlines())
    require(changed=={TEMPLATE,*(name for name in files if name.startswith("host/"))},
            "unexpected host code changes")
    exe = new/"SpireHost.exe"
    raw = subprocess.run([str(exe),"--verify-dist"],cwd=new,creationflags=HIDE,capture_output=True,
                         check=True,timeout=100).stdout
    r = json.loads(raw.decode("utf-8-sig"))
    require(r["ok"] and not r["differences"] and r["label"]=="acts-v2" and
            r["sts2_sha256"]==GAME and r["driver_api_version"]=="h5-4p" and
            int(r["vocab_hash_hex"],16)==VOCAB and int(r["catalog_hash_hex"],16)==CATALOG,
            "unexpected simulation release")
    for name in ("vocab.json","catalog.json"):
        require(sha(new/"vocab"/name)==sha(DIST/"vocab"/name),"different exported vocabulary")
    print("Act host",config["manifest"],"template",FIXED,"game",GAME,flush=True)
    return new,exe


class Lane(RunLane):
    """Use the corrected executable with the original RESET, ledger, watchdog and wire checks."""
    def __enter__(self):
        dist,exe = host()
        require(self.mode=="Standard" and self.lane==0,"standard single host")
        self.err = open(self.log,"xb")
        try:
            self.child = subprocess.Popen([str(exe),"--serve","--manual-gold","--wire"],
                                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,
                                          cwd=dist,creationflags=HIDE)
        except BaseException:
            self.err.close()
            raise
        def watchdog():
            while not self.stop.wait(1):
                limit = self.deadline
                if limit and perf_counter()>limit and self.child.poll() is None:
                    self.child.kill()
                    return
        self.timer = threading.Thread(target=watchdog,daemon=True)
        self.timer.start()
        return self


class Arenas(OriginalArenas):
    def __init__(self,out,n,features,mode):
        require(n==1 and mode=="Standard","single standard host")
        super().__init__(out,n,features,mode)
        self.hosts = [Lane(h.log,h.lane,features,mode) for h in self.hosts]
