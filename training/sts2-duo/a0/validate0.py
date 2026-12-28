"""Out-of-policy checks on identical QA frames. Do not count these as wins or attempts."""
from evaluate0 import ALL,MAIN,OFF,deploy,name_flags,identify,eval_signature
from registry import *
from qa0 import Probes
from baseline import compare
from agent0 import prior,runtime,sealed,Actor0,Nets,fingerprint,torch,nn,np
from arena import RunJob,Arenas
from visible import ECON,project0,BASIC,Kind
from checks import checksum
from inspection import Inspector
from scope0 import FIX,config as scope_config, verified as checked_scope
from restricted import restrict
from refine0 import PARAM,verified_r,policy_r,deploy_r,model_dir
from only_thorns import without_enemy_thorns
import argparse


class Fixed(Probes):
    def __init__(self):
        super().__init__()
        self.sets={}
        self.total=Counter()
        self.situations=[]
        self.log=Inspector()

    def __call__(self,t,f,g,q,b,j,z,choices,h,vocab):
        super().__call__(t,f,g,q,b,j,z,choices,h,vocab)
        size=len(self.log.states)
        self.log(t,f,g,q,b,j,z,choices,h,vocab)
        if len(self.log.states)>size:
            self.situations.append((q,self.log.states[-1],without_enemy_thorns(f,q,vocab)))
        if len(b)<2:
            return
        k=ECON[q.group] if q.group>=0 else "combat" if q.stage==0 else "kept"
        if k=="combat" and np.any(q.extra[-len(b):,BASIC]!=0):
            k="thorns"
        self.total[k]+=1
        seq=self.sets.setdefault(k,[])
        if len(seq)<96:
            seq.append((q,j,z.copy(),t.index,int(f.step_id),choices))


def from_old(old,dest,workers,source):
    probes=Fixed()
    pi=Actor0(old,Nets(old,9751).eval().requires_grad_(False))
    with Arenas(dest/"native",workers,project0) as env:
        tasks=[RunJob(label(QA[210+i]),i,"qa","sample",71322) for i in range(16)]
        games,_=env.collect(tasks,pi,keep=False,audit=probes)
    pre=read_rows(source/"games.jsonl.gz")[4:]
    for x in pre:
        x.pop("effects",None)
    compare(pre,[t.row for t in games])
    write_rows(dest/"shared.jsonl.gz",[t.row for t in games])
    return probes


def readout(d,old,actor):
    data={}
    for k,items in sorted(d.sets.items()):
        count,strict,argmax,span,norm=0,0,0,0.,0.
        for q,j,_,idx,step,choices in items:
            base=old([q])[0].astype(np.float64)
            now0=actor([q])[0].astype(np.float64)
            diff=now0-base
            count+=1
            gap=float(np.ptp(diff))
            strict+=int(gap>1.e-6)
            argmax+=int(now0.argmax()!=base.argmax())
            span=max(span,gap)
            norm+=gap
        if k=="kept" or (k in ECON and ECON.index(k) not in actor.groups) or (
                    k in ("combat","thorns") and not actor.battle):
            require(strict==0 and argmax==0,"disabled score channel changed")
        data[k]=dict(n=count,score_changed=strict,top_changed=argmax,max_span=span,mean_span=norm/count)
    return data


def attack_readout(probes,actor):
    out=[]
    for q,s,no_thorns in probes.situations:
        direct=set(map(int,s["targets"]))
        z=actor([q])[0].astype(np.float64)
        u=actor([no_thorns])[0].astype(np.float64)
        other=int(u.argmax())
        if not getattr(actor,"powers",False) or not getattr(actor,"battle",False):
            require(np.array_equal(u,z),"thorns changed a disabled input")
        j=int(z.argmax())
        others=[v for k,v in enumerate(z) if k not in direct]
        high=max(z[k] for k in direct)
        u_margin=(float(max(u[k] for k in direct)-max(u[k] for k in range(len(u)) if k not in direct))
                  if others else None)
        out.append(dict(seed=s["seed"],step=s["step"],seat=s["seat"],hp=s["hp"],block=s["block"],
                        selected=j,hit=j in direct,margin=float(high-max(others)) if others else None,
                        hidden_selected=other,hidden_hit=other in direct,hidden_margin=u_margin,
                        danger=bool(s["danger"]),unsafe=j in s["danger"]))
    return out


def score_scope(probes,ordinary,scoped):
    tested=retained=restored=0
    for q,_,_,_,_,labels in probes.sets["REWARD"]:
        z=ordinary([q])[0]
        base=q.frozen.copy()
        k=scoped([q])[0]
        mask=np.array([s in ("CHOOSE_OPTION/REWARD_ITEM/Gold","CHOOSE_OPTION/REWARD_ITEM/Relic") for s in labels])
        require(np.array_equal(k[~mask],base[~mask]),"reward alternatives altered")
        offset=(z-base)[~mask].mean() if not mask.all() else 0.
        require(np.allclose(k[mask],z[mask]-offset,rtol=1.e-5,atol=2.e-6),"reward centering drift")
        tested+=1
        retained+=int(np.count_nonzero(mask))
        restored+=int(np.count_nonzero(~mask))
    require(retained and restored,"no mixed reward cases")
    return dict(prompts=tested,retained=retained,restored=restored)


def check(args):
    interface,_=verified0(args.main,args.out,args.proof,live=True)
    dest=args.main/"validation"
    dest.mkdir(parents=True,exist_ok=False)
    runtime()
    old=prior()
    proof={}
    with checksum(args.native) as ck:
        probes=from_old(old,dest,2,args.proof)
    scope=args.out/"scope"
    scope_hash=checked_scope(scope,args.main)
    same={"baseline":attack_readout(probes,old)}
    details={}
    more=args.out/"refine"
    token=verified_r(more,args.main,args.out)
    for name in [*ALL,*OFF,*FIX,*PARAM]:
        if name in PARAM:
            from learner0 import restore_ema
            where=model_dir(more,name)
            _,network,_=restore_ema(where/"final-ema.pt",token,old)
            ordinary=Actor0(old,network)
            actor=deploy_r(name,token,old,more,args.main,args.out)
            signature=policy_r(name,token,more,args.main,args.out)["policy_sha256"]
            details[name]=score_scope(probes,ordinary,actor)
            origin,flags=name_flags(MAIN)
        elif name in FIX:
            ref,ids,_=scope_config(name,scope,args.main,args.out,"dev")
            ordinary=deploy(ref,old,interface,args.main,args.out)
            actor=deploy(ref,old,interface,args.main,args.out)
            restrict(actor.net)
            signature=ids["policy_sha256"]
            details[name]=score_scope(probes,ordinary,actor)
            origin,flags=name_flags(ref)
        else:
            actor=deploy(name,old,interface,args.main,args.out)
            origin,flags=name_flags(name)
            signature=identify(name,args.main,args.out)[0]
        file=load((where if name in PARAM else args.main/"train"/origin)/"final.json")
        base=actor.net.combat.encoder
        changed={k:fingerprint(getattr(base,k))!=fingerprint(getattr(old.prior.net,k))
                 for k in ("emb","numeric","blocks","norm","score")}
        if file["updates"] and flags["battle"]:
            require(all(changed.values()),"missing combat update")
        verify=probes.verify(actor,check=flags["powers"] and flags["battle"] and bool(file["updates"]))
        results=readout(probes,old,actor)
        if file["updates"] and len(actor.groups)==4:
            require(all(results[k]["score_changed"]>0 for k in ECON),"disconnected menu head")
        same[name]=attack_readout(probes,actor)
        proof[name]=dict(signature=signature,invariance=verify,
                         changed_layers=changed,fixed_states=results)
        print(name,verify["privacy"],max(verify["power_controls"]),verify["max_padding_error"],flush=True)
    require(same[MAIN] and same[MAIN]==same["off_economy"]==same[FIX[0]] and
            same["baseline"]==same["off_combat"],"isolated branch modified combat")
    sealed(old)
    dump(dest/"thorns.json",same)
    dump(dest/"summary.json",dict(utc=now(),interface=interface,evaluation=eval_signature(args.main),
         scope=scope_hash,refine=token,restrictions=details,thorns=sha(dest/"thorns.json"),
         states=dict(probes.total),shared=sha(dest/"shared.jsonl.gz"),checks=proof,checksum=ck,
         tested=len(proof),mutations=sum(r["invariance"]["privacy"] for r in proof.values())))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native",type=Path)
    ap.add_argument("--out",type=Path,default=EVID)
    ap.add_argument("--proof",type=Path,default=PROOF)
    ap.add_argument("--main",type=Path,default=OUT0)
    check(ap.parse_args())
