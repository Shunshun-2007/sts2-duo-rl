"""Independent 2x2x2 outcome contrasts. No network imports, no new training."""
from base import (S,ARMS,K,GB,FAMILIES,REPS,OUT,Path,load,dump,require,digest)
from collections import Counter,defaultdict
from math import sqrt
import argparse


def spectrum(y):
    """Integer contrasts scaled by 8. Parseval and every directional edge count
    must hold exactly for a complete cube of binary team results."""
    require(len(y)==8 and all(z in (0,1) for z in y),"incomplete or censored cube")
    c = [sum((-1 if (m&i).bit_count()%2 else 1)*z for i,z in enumerate(y))
         for m in range(8)]
    squares = [v*v for v in c]
    require(sum(squares)==8*sum(y) and sum(squares[1:])==sum(y)*(8-sum(y)),
            "invalid factorial decomposition")
    discord = []
    for f in range(3):
        # Four unique edges on this axis. The mean squared outcome difference
        # equals four times the sum of all squared coefficients containing it.
        n = sum(squares[m] for m in range(1,8) if m&(1<<f))
        require(n%4==0,"invalid edge parity")
        discord.append(n//4)
    return squares[1:],discord


def run(root,arm,rep):
    d = root/"train"/f"{arm}-{rep}"
    scores = Counter()
    energies = Counter()
    attempts = wins = mixed = 0
    for ep in range(1,S["epochs"]+1):
        record = load(d/f"epoch-{ep:02}.json")
        batch = record["rows"]
        v = (S["v0"]*S["pseudo"]+wins)/(S["pseudo"]+attempts)
        coeff = S["blend"] if ARMS[arm]["paired"] else 0.
        got = [0,0,0]
        all_a = []
        for j in range(0,len(batch),K):
            g = batch[j:j+K]
            y = [int(row["result"]=="two_wins") for row in g]
            require(all(r["result"] in ("team_death","two_wins") for r in g),"unresolved")
            sq,dis = spectrum(y)
            mixed+=int(0<sum(y)<8)
            for m,t in enumerate(sq,1):
                name = "+".join(k for a,k in enumerate(FAMILIES) if m&(1<<a))
                energies[name]+=t
            for f,n in enumerate(dis):
                got[f]+=n
            for i,r in enumerate(g):
                adv = []
                for f,k in enumerate(FAMILIES):
                    # Obtain the partner index via block strides instead of XOR.
                    w = 2**f
                    neighbor = i+w if (i//w)%2==0 else i-w
                    x = y[i]-v
                    pair = y[i]-y[neighbor]
                    adv.append((1-coeff)*x+coeff*pair)
                    opportunities = sum(t[1]==f for t in r["targets"])
                    scores[k+"_n"]+=opportunities
                    scores[k+"_mc"]+=opportunities*x*x
                    scores[k+"_paired"]+=opportunities*((1-S["blend"])*x+S["blend"]*pair)**2
                    scores[k+"_pure"]+=opportunities*pair*pair
                all_a.append(adv)
            wins+=sum(y)
            attempts+=len(y)
        q = record["update"]["credit"]
        require(q["prior"]==v and q["label_sha256"]==digest(all_a) and q["discordant"]==got,
                "independent advantage audit failed")
    require(attempts==GB*K,"wrong train length")
    return dict(energies=dict(energies),scores=dict(scores),mixed=mixed,wins=wins,teams=attempts)


def summarize(out=OUT,dest=None):
    data = {}
    for arm in ARMS:
        runs = {str(r):run(out,arm,r) for r in REPS}
        totals,energy = Counter(),Counter()
        for r in runs.values():
            totals.update(r["scores"])
            energy.update(r["energies"])
        den = sum(energy.values())
        rms = {k:{a:sqrt(totals[k+"_"+a]/max(1,totals[k+"_n"])) for a in ("mc","paired","pure")}
               for k in FAMILIES}
        data[arm] = dict(runs=runs,energy=dict(energy),
            shares={k:v/den if den else None for k,v in energy.items()},
            interaction_share=sum(v for k,v in energy.items() if "+" in k)/den if den else None,
            rms=rms,total_groups=GB*len(REPS),mixed=sum(r["mixed"] for r in runs.values()))
    if dest:
        dump(Path(dest)/"factorial.json",data)
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--dest",type=Path)
    a = p.parse_args()
    for k,v in summarize(a.out,a.dest).items():
        print(k,v["mixed"],v["shares"])
