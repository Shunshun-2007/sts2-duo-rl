"""Small provenance-checked JSON exchange. A collaborator never sends optimiser states."""
from stock_spec import KEYS,PARENT,Path,digest,sha,require,load,dump,atomic,SPEC
from stock_actor import decode
from stock_scoring import inspect


def verify(key,identity,small):
    require(key in KEYS[1:] and set(small)=={"actor","key","identity","evidence"}
            and small["key"]==key and small["identity"]==identity and
            len(small["evidence"])==64 and type(small["actor"]) is dict,"unrecognized stock submission")
    decode(small["actor"])
    return small


def exchange(out,key,identity,path,expected=None):
    require(key in KEYS[1:] and path,"select one trained residual and one JSON path")
    folder=out/"train"/key
    if expected is None:
        require(not path.exists(),"choose a new output path")
        info=inspect(out,key,identity)
        small=verify(key,identity,load(folder/"final.json"))
        path.parent.mkdir(exist_ok=True,parents=True)
        atomic(path,dict(schema="consumables/1",final=small,training=info))
        print("Export",key,path,"SHA256",sha(path))
        return
    require(path.is_file() and path.stat().st_size<=2**20 and sha(path)==expected.lower(),"wrong file checksum")
    delivery=load(path)
    require(set(delivery)=={"schema","final","training"} and delivery["schema"]=="consumables/1","wrong package")
    small=verify(key,identity,delivery["final"])
    card=delivery["training"]
    require(card["identity"]==identity and card["key"]==key and small["evidence"]==card["evidence"]
        and small["actor"]["model"]==card["ema"] and len(card["series"])==SPEC["epochs"]
        and card["counts"]["games"]==SPEC["teams"]*SPEC["epochs"],"invalid training card")
    target=folder/"final.json"
    if folder.exists():
        require(target.exists() and load(target)==small,"directory taken by a different run")
        print("Already accepted",key,sha(path))
        return
    folder.mkdir(parents=True,exist_ok=False)
    atomic(folder/"received.json",dict(training=card,external_sha=expected.lower(),internal=digest(delivery)))
    atomic(target,small)
    print("Accepted",key,sha(path),"inference only, raw training blocks stay on origin")


def local_or_peer(out,key,identity):
    folder=out/"train"/key
    if not (folder/"received.json").exists():
        return dict(source="local_native_audit",**inspect(out,key,identity))
    require(not list(folder.glob("done-*.json")),"both local and imported")
    card=load(folder/"received.json")
    doc=verify(key,identity,load(folder/"final.json"))
    record=dict(schema="consumables/1",final=doc,training=card["training"])
    require(doc["evidence"]==card["training"]["evidence"] and doc["actor"]["model"]==card["training"]["ema"]
        and card["training"]["identity"]==identity and card["training"]["key"]==key
        and card["internal"]==digest(record),"stale acceptance")
    return dict(source="remote_summary_only",**card["training"])
