"""Exercise score transfer checks in a temporary directory with a published pilot, no holdout required."""
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
from act_base import load,digest,require
from act_report import data_file
from act_dev import DEST
from act_compare import read
from test_act_adapt import reject


def test():
    # Fixture only. The command line always rebuilds the real test bindings from published weights.
    f = DEST/"scores/merged.json"
    d = load(f)
    study = dict(identity=d["id"],design=dict(split="dev",teams=128,models={"merged":{}}))
    index = {"merged":(study,f)}
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        reject(lambda:read([tmp],index))
        path = tmp/f.name
        path.write_bytes(data_file(d))
        panels,copies = read([tmp,f],index,published=True,complete=True)
        require(copies==1 and set(panels)=={"merged"},"identical results must count only once")
        reject(lambda:read([tmp],dict(index,base=(study,f)),complete=True))
        reject(lambda:read([DEST/"scores/G-9901.json"],index))
        wrong = deepcopy(d)
        wrong["rows"][8]["trace"] = digest("different")
        path.write_bytes(data_file(wrong))
        reject(lambda:read([path],index))
        wrong["digest"] = digest({k:v for k,v in wrong.items() if k!="digest"})
        path.write_bytes(data_file(wrong))
        for files,ref in (([path],True),([path,f],False)):
            try:
                read(files,index,published=ref)
            except RuntimeError as ex:
                require("index 8 (trace)" in str(ex),"wrong first divergence")
            else:
                raise AssertionError("accepted a conflicting outcome")
    print("PASS portable handoff, duplicate handling and first mismatched seed detection")


if __name__=="__main__":
    test()
