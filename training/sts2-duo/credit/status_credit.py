"""Verify the local native host, pinned policy and registered panel."""
from base import Path,PLAN,OUT,validated,check_prior,verify_host,contract,digest,history_checks
import argparse

if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    o = cli.parse_args()
    if (o.out/"registration.json").exists():
        key,p = validated(o.out)
        print("experiment",key,"train",len(p["train"]),"dev",len(p["dev"]),"test reserved",PLAN["test"])
    else:
        check_prior()
        history_checks()
        print("Unregistered destination",o.out)
        if digest(contract())!=PLAN["prior_interface"]:
            raise RuntimeError("prior interface mismatch")
    print("Prior",PLAN["prior_actor"])
    print("Host",verify_host())
