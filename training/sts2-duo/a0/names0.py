"""Localize only short labels present on audited A0 states. Use IDs for missing names."""
from replay0 import read_cases,gathered,MAIN
from registry import *
from names import localized,SOURCE,KEYS,EXTRA
import hashlib,struct,argparse

RELIC_HASH="d613694868bc43351800418e1933d8f04febffa963020516053a2456b5d91982"

def relic_table(source, category="relics"):
    # Only the short Chinese names of items already encountered in audited replays.
    with source.open("rb") as f:
        require(f.read(8)==b"GDPC"+struct.pack("<I",3),"package version")
        f.seek(24)
        start,index=struct.unpack("<QQ",f.read(16))
        f.seek(index)
        for _ in range(struct.unpack("<I",f.read(4))[0]):
            name=f.read(struct.unpack("<I",f.read(4))[0]).rstrip(b"\x00").decode()
            offset,n=struct.unpack("<QQ",f.read(16))
            f.seek(20,1)
            if name==f"localization/zhs/{category}.json":
                f.seek(start+offset)
                return f.read(n)
    raise RuntimeError(f"missing {category} names")


def build_names(source,cases,risk,more=()):
    ids={k:set() for k in (*KEYS,*EXTRA,"relics") if k!="ancients"}
    def record(state):
        ids["cards"].update(k for k,_ in state["own_hand"])
        ids["powers"].update(k for k,_ in state["own_powers"])
        for m in state["enemies"]:
            ids["monsters"].add(m["id"])
            ids["powers"].update(k for k,_ in m["powers"])
        for opt in state["options"]:
            for name in ("potion","card"):
                if opt.get(name):
                    ids[name+"s"].add(opt[name])
            if opt.get("item"):
                kind,key=opt["item"]
                ids[kind+"s"].add(key)
            t=opt.get("target")
            if t and t["foe"]:
                ids["monsters"].add(t["id"])
    for case in cases:
        ids["acts"].add(case["game"]["region"])
        for step in case["steps"]:
            record(step)
    for c in risk:
        record(c["observation"])
    for r in more:
        for b in r["fights"]:
            ids["monsters"].update(b["enemies"])
        ids["acts"].add(r["terminal"]["region"])
    items=ids.pop("relics")
    result=localized(source,ids)
    raw=relic_table(source)
    require(hashlib.sha256(raw).hexdigest()==RELIC_HASH,"relic localization drift")
    lookup=json.loads(raw)
    result["sha256"]=dict(result["sha256"],relics=RELIC_HASH)
    known=result["names"]["relics"]={k:lookup[k+".title"] for k in sorted(items) if k+".title" in lookup}
    result["unknown"]["relics"]=sorted(items-set(known))
    # 0.115.0 PiercingWailPower takes its name from the card. DingyDagger changes
    # its display key at upgrades 3 and 6. Only read the local table for observed IDs.
    if "PIERCING_WAIL_POWER" in ids["powers"] or "DINGY_DAGGER" in ids["cards"]:
        raw=relic_table(source,"cards")
        require(hashlib.sha256(raw).hexdigest()==result["sha256"]["cards"],"card localization drift")
        text=json.loads(raw)
        if "PIERCING_WAIL_POWER" in ids["powers"]:
            result["names"]["powers"]["PIERCING_WAIL_POWER"]=text["PIERCING_WAIL.title"]
        if "DINGY_DAGGER" in ids["cards"]:
            for suffix,kind in (("","dingy"),("@3","fine"),("@6","pristine")):
                result["names"]["cards"]["DINGY_DAGGER"+suffix]=text["DINGY_DAGGER.title."+kind]
        for category in ("cards","powers"):
            result["unknown"][category]=sorted(ids[category]-set(result["names"][category]))
    # In 0.115.0 these two effects refer to a card/potion title via OriginModel.
    # Look up only observed effects lacking a dedicated power title.
    for power, category, origin in (("COORDINATE_POWER", "cards", "COORDINATE"),
                                    ("SPEED_POTION_POWER", "potions", "SPEED_POTION")):
        if power in result["unknown"]["powers"]:
            raw = relic_table(source, category)
            require(hashlib.sha256(raw).hexdigest() == result["sha256"][category],
                    category + " localization drift")
            result["names"]["powers"][power] = json.loads(raw)[origin + ".title"] + "效果"
            result["unknown"]["powers"].remove(power)
    return result


def rebuild(path,source=SOURCE,main=OUT0,out=EVID):
    rs=(r for split in ("dev","test") for name in ("baseline",MAIN) for r in gathered(name,split,main,out))
    x=build_names(source,read_cases(main,out),load(main/"risk/cases.json")["cases"],rs)
    dump(path,x)
    print("Labels",{k:len(v) for k,v in x["names"].items()},"fallback",x["unknown"])


if __name__=="__main__":
    p0=argparse.ArgumentParser()
    p0.add_argument("--out",type=Path,default=EVID)
    p0.add_argument("--main",type=Path,default=OUT0)
    p0.add_argument("--source",type=Path,default=SOURCE)
    p0.add_argument("--dest",type=Path,default=HOME0/"labels.json")
    a=p0.parse_args()
    rebuild(a.dest,a.source,a.main,a.out)
