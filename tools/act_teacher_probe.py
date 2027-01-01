"""Optional offline check of one user-installed Silent teacher. No training or game launch.

Use -I -B. Default inspection needs only the standard library. --cpu explicitly runs
the pinned Python evaluator with the four bundled public SOLO fixtures on one CPU thread.
Never add a workshop package, probe, catalog, game binary or third-party weight to this repo.
"""
import argparse
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import pickletools
import struct
import sys
from time import perf_counter
import zipfile

MODEL = "SILENT-s59r4-h18-v244774-ema.pt"
WEIGHT_HASH = "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"
SOURCE_HASH = "faa2604c86f023c015f9b77dab08162ba021a2d1879fd2404d581f406024cadb"
TABLE_HASH = "55ba0bdf3fd8d0829d59d3147d61ed104ef60821841661a195eaa67644336161"
KINDS = {"COMBAT":2,"CARD_REWARD":5,"MAP":1,"SHOP":7}


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def hash32(d):
    data = json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4],"little",signed=True)


def bundle(root,paths,expected):
    parts = {p.relative_to(root).as_posix():p.read_bytes() for p in paths}
    require(checksum("".join(f"{k} {checksum(v)}\n" for k,v in parts.items()).encode())==expected,
            "unknown release contents")
    return parts


def metadata(path):
    # Disassemble the pinned tensor archive without deserializing Python objects.
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==WEIGHT_HASH,"unrecognized Silent weights")
    with zipfile.ZipFile(path) as z:
        item, = [v for v in z.infolist() if v.filename.endswith("/data.pkl")]
        require(item.file_size<1024*1024,"unexpected metadata")
        ops = [(o.name,x) for o,x,_ in pickletools.genops(z.read(item)) if o.name not in
               {"BINPUT","LONG_BINPUT","MARK","EMPTY_DICT","BINGET","LONG_BINGET"}]
    require({x for o,x in ops if o=="GLOBAL"}=={
        "torch FloatStorage","torch._utils _rebuild_tensor_v2","collections OrderedDict"},
        "unexpected serialization")
    keys = ("d_model","n_layers","n_heads","actor_reset_flags","vocab_hash","catalog_hash")
    result = {}
    for i,(op,x) in enumerate(ops[:-1]):
        if op=="BINUNICODE" and x in keys:
            y = ops[i+1][1]
            require(type(y) is int and x not in result,"ambiguous metadata")
            result[x] = y
    require(set(result)==set(keys) and not result["actor_reset_flags"] & (1<<10),"invalid or hidden inputs")
    return result


def tables(root,dist):
    old,new = read(root/"vocab.json"),read(dist/"vocab/vocab.json")
    src,dst = read(root/"catalog.table"),read(dist/"vocab/catalog.json")
    require(hash32(old)==src["vocab_hash"] and hash32(new)==dst["vocab_hash"],"unpaired catalogs")
    common = {}
    for k in ("card","monster","relic","potion","character"):
        u,v = [d["categories"][k]["entries"] for d in (old,new)]
        common[k] = [len(u),len(v),sum(a==b for a,b in zip(u,v))]
    a,b = [d["categories"]["card"] for d in (src,dst)]
    silent = {k for k,rows in a.items() if rows[0].get("character")=="SILENT"}
    delta = {k for k in a.keys() | b.keys() if a.get(k)!=b.get(k)}
    return dict(versions=[old["game_version"],new["game_version"]],vocab_versions=[
        old["vocab_version"],new["vocab_version"]],same_position=common,changed_card_rows=len(delta),
        silent_rows=len(silent),changed_silent_rows=len(delta & silent),
        source=[hash32(old),hash32(src)],destination=[hash32(new),hash32(dst)])


def fixtures(parts):
    result = {}
    for name,kind in KINDS.items():
        payload = parts[f"probes/SILENT/{name}.frame"]
        header = struct.unpack_from("<16i",payload,0)
        state = struct.unpack_from("<64i",payload,64)
        require(payload[:4]==b"SPOB" and header[2]==1 and header[7]==len(payload) and
                header[9]==64 and header[12]>0 and state[0]==kind and state[2]==1 and state[6]==0,
                "expected a packaged solo A0 observation")
        result[name]=dict(actions=header[12],seats=state[2],ascension=state[6],hashes=list(header[3:5]))
    return result


class Source(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    """Keep the installation off sys.path. Load only the exact reviewed Python sources."""
    def __init__(self,root,parts):
        self.root = root
        self.modules = {}
        for path,data in parts.items():
            name = path[:-3].replace("/",".").removesuffix(".__init__")
            self.modules[name] = (str(root/path),data)

    def find_spec(self,fullname,path,target=None):
        if fullname in self.modules:
            return importlib.util.spec_from_loader(fullname,self,is_package=fullname=="spire")
        return None

    def exec_module(self,module):
        path,data = self.modules[module.__name__]
        module.__file__ = path
        exec(compile(data,path,"exec"),module.__dict__)


def cpu(root,source,parts,details):
    require(sys.flags.isolated and sys.dont_write_bytecode,"use python -I -B for optional CPU inference")
    for name in list(os.environ):
        if name.startswith(("ADVISOR_","SPIREHOST_","SPIRE_")):
            os.environ.pop(name)
    for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(not any(n=="policy" or n.split(".")[0]=="spire" for n in sys.modules),"preloaded module")
    def prohibit(event,args):
        if (event=="open" and (args[2] or 0)&(os.O_RDWR|os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_TRUNC)
                or event in ("os.system","subprocess.Popen","os.rename","os.remove","os.mkdir","os.rmdir",
                             "ctypes.dlopen","socket.connect","socket.bind")):
            raise RuntimeError("unneeded side effect: "+event)
    sys.addaudithook(prohibit)
    sys.meta_path.insert(0,Source(root,source))
    from policy import Policy
    from spire.proto import parse_frame
    from spire.schema import ActionCol,Verb
    teacher = Policy("SILENT")
    require(all(x.device.type=="cpu" for x in teacher.net.parameters()),"not CPU-only")
    count = sum(x.numel() for x in teacher.net.parameters())
    for name,r in details.items():
        raw = parts[f"probes/SILENT/{name}.frame"]
        frame = parse_frame(raw,verify_hashes=True)
        require(frame.hd_rows<0 and frame.n_actions==r["actions"],"hidden draw rows or wrong actions")
        probs,value = teacher.evaluate(raw)
        t = perf_counter()
        again,other = teacher.evaluate(raw)
        ms = (perf_counter()-t)*1000
        require(len(probs)==r["actions"] and all(math.isfinite(x) and 0<=x<=1 for x in probs)
                and abs(math.fsum(probs)-1)<1.e-5 and value is not None and 0<=value<=1
                and probs==again and value==other,"bad distribution or inconsistent inference")
        best = max(range(len(probs)),key=probs.__getitem__)
        verb = Verb(int(frame.actions[best,ActionCol.VERB])).name
        r.update(top=verb,top_p=round(probs[best],6),win_estimate=round(value,6),
                 repeated_equal=True,repeat_ms=round(ms,2))
    require(not torch.cuda.is_initialized(),"unexpected CUDA context")
    return count


def check(mod,dist,run):
    root = mod/"spirenet"
    meta = read(mod/"AlphaDefectAdvisor.json")
    require(meta["id"]=="AlphaDefectAdvisor" and meta["version"]=="3.0.2","unknown mod release")
    source = bundle(root,[root/"policy.py",*sorted((root/"spire").glob("*.py"))],SOURCE_HASH)
    parts = bundle(root,sorted([root/"catalog.table",root/"vocab.json",root/"removal-ratings.table",
        root/"fair-localization-eng.table",root/"models/SHA256SUMS",*(root/"probes/SILENT").glob("*.frame")]),
        TABLE_HASH)
    model = metadata(root/"models"/MODEL)
    alignment = tables(root,dist)
    probes = fixtures(parts)
    require([model["vocab_hash"],model["catalog_hash"]]==alignment["source"] and
            all(v["hashes"]==alignment["source"] for v in probes.values()),"mismatched teacher package")
    result = dict(release=meta["version"],model=MODEL,sha256=WEIGHT_HASH,checkpoint=model,
                  alignment=alignment,direct_frame_compatible=alignment["source"]==alignment["destination"],
                  fixtures=probes,training=False,scored=False,live=False)
    if run:
        result["parameter_count"] = cpu(root,source,parts,probes)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mod",type=Path,required=True)
    cli.add_argument("--dist",type=Path,required=True)
    cli.add_argument("--cpu",action="store_true")
    args = cli.parse_args()
    print(json.dumps(check(args.mod.resolve(),args.dist.resolve(),args.cpu),ensure_ascii=False,indent=2))
