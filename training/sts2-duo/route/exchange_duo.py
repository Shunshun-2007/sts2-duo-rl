"""Copy only inference weights and public training metadata. Never copy an optimizer or a local log."""
from campaign import *
from platform_duo import ROOT
import argparse,shutil,re


def export(folder,key,identity,dest):
    src=folder/"train"/key
    info=verify_ema(src,key,identity)
    take(src,dest/key,identity,key,info["sha256"])
    print(key,"SHA256",info["sha256"],dest/key)


def take(src,dst,identity,key,expected):
    require(re.fullmatch(r"[a-f0-9]{64}",expected),"supply the SHA-256 from the training PC")
    require(not src.is_symlink() and not any((src/x).is_symlink() for x in ("final.json","final-ema.pt"))
            and (src/"final-ema.pt").stat().st_size<16*1024*1024 and (src/"final.json").stat().st_size<100000,
            "unrecognized inference bundle")
    info=verify_ema(src,key,identity)
    require(info["sha256"]==expected,"source hash mismatch")
    if dst.exists():
        require(verify_ema(dst,key,identity)["sha256"]==expected,"existing run differs, use another output folder")
        return
    dst.mkdir(parents=True)
    for x in ("final.json","final-ema.pt"):
        shutil.copyfile(src/x,dst/x)
    require(verify_ema(dst,key,identity)["sha256"]==expected,"copy verification failed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["export","accept","published"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--folder",type=Path)
    p.add_argument("--sha256")
    a=p.parse_args()
    key=a.model
    require(parse(key)[0],"the prior is included in the repository")
    root=a.out.resolve()
    identity,spec,build=contract()
    if a.command=="export":
        export(root,key,identity,a.folder or root/"share")
        return
    if a.command=="published":
        path=BASE.parents[2]/"models"/"a10"
        expected=load(path/"index.json")["sha256"][key]
    else:
        require(a.folder and a.sha256,"set --folder to the share directory and supply --sha256")
        path=a.folder
        expected=a.sha256.lower()
    take(path/key,root/"train"/key,identity,key,expected)
    print("PASS",key,expected,"inference-only bundle")


if __name__=="__main__":
    main()
