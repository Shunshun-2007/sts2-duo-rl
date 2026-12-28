"""Verify adapter weights without a game checkout. No host launched."""
from base import HOME,PLAN,ARMS,REPS,S,PRIOR,OUT,Path,FAMILIES,load,dump,sha,require,validated
import argparse
import hashlib
import torch


def state_hash(state):
    h = hashlib.sha256()
    for k,x in sorted(state.items()):
        h.update(k.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def extract(p):
    return torch.load(p,map_location="cpu",weights_only=True)


def shapes(rep):
    """Recreate the CPU initialization under the declared torch version."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(rep)
        for _ in range(3):
            out = torch.nn.Linear(S["width"],1)
            torch.nn.init.zeros_(out.weight)
            torch.nn.init.zeros_(out.bias)
            hidden = torch.nn.Linear(207,S["width"])
            yield hidden,out


def initial(rep):
    net = torch.nn.Module()
    net.heads = torch.nn.ModuleList(torch.nn.Sequential(h,torch.nn.Tanh(),out)
                                    for h,out in shapes(rep))
    return net.state_dict()


def inspect(out,partial=False):
    torch.set_num_threads(1)
    key,_ = validated(out,live=False)
    prior = extract(PRIOR)
    require(state_hash(prior["state_dict"])==PLAN["prior_actor"]==prior["actor_sha256"] and
            prior["interface"]==PLAN["prior_interface"],"prior fingerprint drift")
    result = {}
    for rep in REPS:
        init = initial(rep)
        for arm,flags in ARMS.items():
            name = f"{arm}-{rep}"
            d = out/"train"/name
            if partial and not (d/"final.json").is_file():
                continue
            start,info = load(d/"start.json"),load(d/"final.json")
            weights,c = extract(d/"final-ema.pt"),extract(d/"resume.pt")
            require(info["resume"]==sha(d/"resume.pt") and info["ema"]["sha256"]==sha(d/"final-ema.pt"),
                    "file integrity")
            require(start["init"]==state_hash(init) and c["interface"]==weights["interface"]==key and
                    weights["prior"]==PLAN["prior_actor"] and weights["rep"]==rep and weights["arm"]==arm and
                    weights["epoch"]==S["epochs"] and weights["schema"]=="credit-ema/1","identity drift")
            state = weights["state"]
            live = c["state"]["state"]
            require(state_hash(state)==state_hash(c["state"]["ema"])==c["moving"]==
                    info["ema"]["fingerprint"]==weights["fingerprint"] and
                    c["actor"]==state_hash(live)==info["actor"] and
                    c["state"]["counters"]==info["totals"],"resume mismatch")
            opt = c["state"]["opt"]
            require(len(opt["param_groups"])==1 and opt["param_groups"][0]["params"]==
                    list(range(len(init))) and set(opt["state"]).issubset(range(len(init))),"extra parameter")
            for source in (live,state):
                require(set(source)==set(init) and all(v.shape==init[k].shape and
                        v.dtype==init[k].dtype and torch.isfinite(v).all().item() for k,v in source.items()),
                        "unexpected or non-finite parameters")
            values = {}
            for i,f in enumerate(FAMILIES):
                prefix = f"heads.{i}."
                dx = {k:v-init[k] for k,v in state.items() if k.startswith(prefix)}
                full = float(torch.cat([x.reshape(-1) for x in dx.values()]).norm())
                h = float(dx[prefix+"0.weight"][:,-15:].norm())
                require(full>0 and (flags["history"] or h==0.),"frozen or contaminated family")
                values[f] = dict(total_l2=full,history_l2=h)
            result[name] = dict(init=start["init"],ema=state_hash(state),families=values,
                                trainable=sum(t.numel() for t in state.values()))
    require(not torch.cuda.is_initialized(),"unexpected GPU allocation")
    return dict(verified=len(result),prior=state_hash(prior["state_dict"]),runs=result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--partial",action="store_true")
    cli.add_argument("--write",type=Path)
    args = cli.parse_args()
    report = inspect(args.out,args.partial)
    if args.write:
        dump(args.write,report)
    print("Verified",report["verified"],"residuals. Locked actor",report["prior"])
    for k,r in report["runs"].items():
        print(k,r["trainable"],[round(x["history_l2"],5) for x in r["families"].values()])
