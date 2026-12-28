"""Obtain just the short, observed display names from this version of the local installation."""
from protocol import Path,HOME,require,load,dump
from runner import read
import struct
import json
import hashlib
import argparse

SOURCE = Path("E:/SteamLibrary/steamapps/common/Slay the Spire 2/SlayTheSpire2.pck")
KEYS = {"monsters":".name","acts":".title","events":".title"}
EXTRA = {"ancients":".title","cards":".title","potions":".title","powers":".title"}
# These temporary powers use the title of OriginModel in 0.115.0.
ORIGINS = {"ANTICIPATE_POWER":("cards","ANTICIPATE"),"FLEX_POTION_POWER":("potions","FLEX_POTION")}
SUMS = {
  "powers":"3313e53c54887b4676f278ad6f079e62022104c16264e76bd4fd3b4a473ac003",
  "ancients":"65e526feaa7eb411669ebb4ea7b1c2ba40dfbf6e2f4bc5fbf851c625ac8f09e9",
  "cards":"a1f063ea70c2c61cfa38550de9aa28425cec21c4262cb22df65e5fcb0923c062",
  "potions":"929d0e44900ce03383576fe8a0ca38b1cdf029544d254b0eeb1cdaf572973145",
  "monsters":"9996132fdd9a519192e989f6cb3438721b63bf34954265aa917b3d960af6fa45",
  "acts":"b46ac450404887e8b9b9c73602dc1e532c34c8e461af9cd44b43d44aad330ee0",
  "events":"0d6bb8420f84334e496fe6a2fc9fb0592b0a2b8ce41a1d200d4593f17e934cc2"
}


def localized(source,observed):
    suffix=KEYS|EXTRA
    tables = {f"localization/zhs/{k}.json":k for k in suffix}
    with source.open("rb") as f:
        require(f.read(8)==b"GDPC"+struct.pack("<I",3),"unrecognized package version")
        f.seek(24)
        start,index = struct.unpack("<QQ",f.read(16))
        f.seek(index)
        locations = {}
        for _ in range(struct.unpack("<I",f.read(4))[0]):
            name=f.read(struct.unpack("<I",f.read(4))[0]).rstrip(b"\x00").decode()
            offset,n=struct.unpack("<QQ",f.read(16))
            f.seek(20,1)
            if name in tables:
                locations[tables[name]]=(start+offset,n)
        require(set(locations)==set(suffix),"missing labels")
        labels = {}
        for table,(a,n) in locations.items():
            f.seek(a)
            blob=f.read(n)
            require(hashlib.sha256(blob).hexdigest()==SUMS[table],"localization version changed")
            lookup = json.loads(blob)
            target="events" if table=="ancients" else table
            labels.setdefault(target,{}).update({k:lookup[k+suffix[table]] for k in sorted(observed.get(target,[]))
                                                if k+suffix[table] in lookup})
            for power,(origin,key) in ORIGINS.items():
                if origin==table and power in observed.get("powers",()):
                    labels.setdefault("powers",{})[power]=lookup[key+suffix[table]]
    return dict(sha256=SUMS,names=labels,unknown={k:sorted(observed[k]-set(labels[k])) for k in observed})


def scan(out,source,dest,scores=None):
    observed={k:set() for k in KEYS}
    if scores:
        observed.update(cards=set(),potions=set(),powers=set())
        for case in load(scores)["runs"]:
            for s in case["steps"]:
                observed["monsters"].update(u["id"] for u in s["enemies"])
                observed["cards"].update(k for k,_ in s["own_hand"])
                observed["powers"].update(k for k,_ in s["own_powers"])
                for enemy in s["enemies"]:
                    observed["powers"].update(k for k,_ in enemy["powers"])
                for a in s["options"]:
                    if a.get("card"):
                        observed["cards"].add(a["card"])
                    if a.get("potion"):
                        observed["potions"].add(a["potion"])
    for path in (out/"games").glob("block-*/games.jsonl.gz"):
        for r in read(path):
            for f in r["floors"]:
                observed["acts"].add(f["region"])
                observed["events"].update(f["events"])
            for f in r["fights"]:
                observed["monsters"].update(f["enemies"])
            observed["monsters"].update(u["id"] for u in r["final_action"]["enemies"])
    data=localized(source,observed)
    dump(dest,data)
    print({k:len(v) for k,v in data["names"].items()},data["unknown"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HOME/"evidence")
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--scores",type=Path)
    p.add_argument("--dest",type=Path,default=HOME/"labels.json")
    args=p.parse_args()
    scan(args.out,args.source,args.dest,args.scores)
