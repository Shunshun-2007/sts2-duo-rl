"""Privacy, positive control, actor and optimiser validation on reserved games only."""
from common0 import *
from arena import RunJob,Arenas
from baseline import compare
from visible import (project0,Query,T,A,E,S,W,C,R,P,G,Kind,CreatureKind,POWER_NAMES,ItemZone,
                     vocab_tables,BASIC,ECON,np)
from agent0 import torch,nn,prior,Actor0,counters,runtime,sealed,fingerprint
from learner0 import Learner,terms,restore_ema
from objectives import Receipts,targets,advantage
from checks import checksum
from qa_two import clone,swap,redacted,project,project_menu
from streams import Local
from menu import describe
from pilot import BASE
from tempfile import TemporaryDirectory
import argparse
import copy


def changed(f,seat):
    g=redacted(f,seat)
    for table,owner,identity in [(T.POTIONS,P.SEAT,P.POTION_ID),(T.RELICS,R.SEAT,R.RELIC_ID)]:
        a=g.table(table)
        zone=P.ZONE if table==T.POTIONS else R.ZONE
        a[(a[:,owner]==1-seat) & (a[:,zone]==ItemZone.OWNED),identity]+=1100
    w=g.table(T.POWERS)
    private=(w[:,W.VISIBLE_MASK]&(1<<seat))==0
    w[private,W.POWER_ID]=9999
    w[private,W.AMOUNT]=9999
    row=np.zeros((1,w.shape[1]),w.dtype)
    row[0,W.POWER_ID]=next(k for k,v in vocab_tables()[0].items() if v==0)
    row[0,W.OWNER_ROW]=g.table(T.SEATS)[seat,S.CREATURE_ROW]
    row[0,W.VISIBLE_MASK]=1<<(1-seat)
    row[0,W.AMOUNT]=189
    g.tables[T.POWERS]=np.concatenate((row,w))
    return g


def swapped(f):
    g=swap(f)
    w=g.table(T.POWERS)[:,W.VISIBLE_MASK]
    w[:]=(w&~3)|((w&1)<<1)|((w&2)>>1)
    return g


def control(f,q,b):
    if q.stage or len(b)<2:
        return
    target=next((int(f.actions[j,A.TGT_ROW]) for j in b if f.actions[j,A.TGT_ROW]>=0 and
                 f.table(T.CREATURES)[int(f.actions[j,A.TGT_ROW]),E.KIND]==CreatureKind.ENEMY),None)
    if target is None:
        return
    g=clone(f)
    w=g.table(T.POWERS)
    row=np.zeros((1,w.shape[1]),w.dtype)
    row[0,W.POWER_ID]=next(k for k,v in vocab_tables()[0].items() if v==0)
    row[0,W.OWNER_ROW]=target
    row[0,W.VISIBLE_MASK]=1<<q.seat
    row[0,W.AMOUNT]=2
    g.tables[T.POWERS]=np.concatenate((row,w))
    return g


def again(g,i,q,vocab):
    if q.stage==0:
        v,b=project(g,i)
        choices=None
    else:
        v,b=project_menu(g,i,vocab.id("rest_option","MEND"))
        choices=describe(g,i,b,0,vocab)["choices"]
    local=Local(v,q.stage,i,q.kind,q.family,q.active,q.hist)
    return project0(g,local,b,choices,vocab)


def equal(x,y):
    for k in ("cats","nums","public"):
        require(np.array_equal(getattr(x.view,k),getattr(y.view,k)),"base feature drift "+k)
    for k in ("extra","group","own"):
        require(np.array_equal(getattr(x,k),getattr(y,k)),"A0 feature drift "+k)


class Probes:
    def __init__(self):
        self.counts=Counter()
        self.batch=[]
        self.thorns=[]
        self.real=Counter()

    def __call__(self,t,f,g,q,b,j,z,choices,h,vocab):
        if q.stage==0:
            self.real["visible_thorns_at_choice"]+=int(np.any(q.extra[-len(b):,BASIC]!=0))
            self.real["power_at_choice"]+=int(np.any(q.extra[:,BASIC:]))
            if len(self.thorns)<12:
                alt=control(f,q,b)
                if alt is not None:
                    q1=again(alt,q.seat,q,vocab)
                    require(not np.array_equal(q.extra,q1.extra),"visible thorns did not reach actor input")
                    self.thorns.append((q,q1))
        tag=Kind(q.kind).name+"-"+str(q.seat)
        if self.counts[tag]>=6:
            return
        self.counts[tag]+=1
        r=again(changed(f,q.seat),q.seat,q,vocab)
        s=again(swapped(f),1-q.seat,q,vocab)
        equal(q,r);equal(q,s)
        self.batch.append((q,r,s))

    def verify(self,pi,check=True):
        high=0.
        for i,(q,r,s) in enumerate(self.batch):
            a=pi([q])[0]
            require(np.array_equal(a,pi([r])[0]) and np.array_equal(a,pi([s])[0]),
                    "private data or seat affected raw logits")
            group=pi([q,self.batch[(i+1)%len(self.batch)][0],self.batch[(i-1)%len(self.batch)][0],
                     self.thorns[0][0],self.batch[-1][0]])[0]
            high=max(high,float(np.max(abs(group-a))))
        positive=[]
        for q,c in self.thorns:
            positive.append(float(np.max(abs(pi([q])[0]-pi([c])[0]))))
        require(high<5.e-5 and positive and all(self.counts[k+"-"+str(i)] for k in ("COMBAT",)+ECON
                for i in (0,1)),"coverage or padding error")
        if check:
            require(max(positive)>1.e-7,"visible thorns did not change trained scores")
        else:
            require(max(positive)==0,"status ablation leaked a power")
        return dict(tags=dict(self.counts),privacy=2*len(self.batch),power_controls=positive,
                    actual=dict(self.real),max_padding_error=high)


def gradients(tr,games):
    events,y,_=targets(games)
    result=[]
    for battle,module in ((True,tr.net.combat),(False,tr.net.econ)):
        for seat in (0,1):
            ids=[i for i,s in enumerate(events) if s.ready and (s.local.stage==0 if battle else s.local.group>=0)
                 and s.local.seat==seat][:24]
            require(len(ids)>=8,"not enough independent gradient cases")
            module.zero_grad(set_to_none=True)
            loga,old,ent,lp,mask=terms(tr.net,events,ids,battle,True)
            err=float((loga-old).abs().max().detach())
            require(err<.0001 and bool((lp.exp()[~mask]==0).all()),"probability masking")
            (-loga.mean()).backward()
            target=module.encoder.score.weight if battle else module.direct.weight
            ref=target.grad.detach().clone()
            index=int(ref.abs().flatten().argmax().item())
            with torch.no_grad():
                oldw=target.view(-1)[index].item()
                values=[]
                for d in (.002,-.002):
                    target.view(-1)[index]=oldw+d
                    values.append(float(-terms(tr.net,events,ids,battle,True)[0].mean()))
                target.view(-1)[index]=oldw
            numer=(values[0]-values[1])/.004
            exact=float(ref.view(-1)[index])
            require(abs(exact)>1.e-5 and abs(numer-exact)<.0025,"finite differences")
            module.zero_grad(set_to_none=True)
            for part in (ids[:9],ids[9:]):
                loss=-terms(tr.net,events,part,battle,True)[0].sum()/len(ids)
                loss.backward()
            delta=float((target.grad-ref).abs().max())
            require(delta<.0001,"aggregation loss")
            result.append(dict(combat=battle,seat=seat,n=len(ids),max_logp_error=err,
                               analytic=exact,central=numer,gradient_max_delta=delta))
    tr.net.zero_grad(set_to_none=True)
    return result


def qa(folder,native_path,cfg,workers):
    runtime()
    old=prior()
    folder.mkdir(parents=True,exist_ok=False)
    state=digest(cfg)
    tr=Learner(cfg,9751,state,old)
    tracker=Probes()
    def both(*args):
        notes(*args)
        tracker(*args)
    with checksum(native_path) as ck,Arenas(folder/"hosts",workers,project0) as pool:
        test=[RunJob(label(QA[192+i]),i,"qa","greedy",0) for i in range(4)]
        pi=tr.deploy()
        matches,_=pool.collect(test,lambda qs:[pi([q])[0] for q in qs])
        compare([g.row for g in matches],read_rows(EVID/"baseline-qa/first/traces.jsonl.gz")[:4])
        notes=Receipts()
        tasks=[RunJob(label(QA[210+i]),i,"qa","sample",71322) for i in range(16)]
        batch,speed=pool.collect(tasks,pi,keep=True,audit=both)
        notes.attach(batch)
        print("QA batch",brief([g.row for g in batch]),tracker.counts,flush=True)
        before=tracker.verify(pi,False)
        grad=gradients(tr,batch)
        initial=fingerprint(tr.net)
        with TemporaryDirectory(dir=folder) as tmp:
            path=Path(tmp)/"checkpoint.pt"
            tr.save(path)
            measured=tr.learn(batch,24)
            verify=Learner(cfg,9751,state,old)
            verify.restore(path)
            mirror=verify.learn(batch,24)
            fields=("net","ema","critic")
            for name in fields:
                require(fingerprint(getattr(verify,name))==fingerprint(getattr(tr,name)),"restore "+name)
            require(initial!=fingerprint(tr.net) and measured["actor_updates"]==mirror["actor_updates"]>0,
                    "no update")
            saved=tr.save_ema(Path(tmp)/"ema.pt")
            _,net,obj=restore_ema(Path(tmp)/"ema.pt",state,old)
            require(fingerprint(net)==saved["fingerprint"],"reload")
        after=tracker.verify(tr.deploy(True))
        masked=tracker.verify(Actor0(old,tr.ema,powers=False),False)
        check_no_signal=Learner(dict(cfg,aux=False),9751,state,old)
        if not any(g.row["result"]=="win" for g in batch):
            no_signal=check_no_signal.learn(batch,24)
            require(no_signal["actor_updates"]==0 and fingerprint(check_no_signal.net)==initial,"zero reward drift")
        else:
            no_signal=None
        changed_layers={}
        for layer in ("emb","numeric","blocks","norm","score"):
            a=getattr(old.prior.net,layer)
            b=getattr(tr.net.combat.encoder,layer)
            changed_layers[layer]=fingerprint(a)!=fingerprint(b)
        require(all(changed_layers.values()),"frozen parts of the combat actor")
        sealed(old)
    info=dict(utc=now(),config=cfg,speed=speed,checksum=ck,actors=counters(tr.net),
              resume=True,gradient=grad,before=before,after=after,masked=masked,updated_layers=changed_layers,
              train=measured,zero_reward=no_signal,transfer_exact=4,native=pool.summaries)
    write_rows(folder/"games.jsonl.gz",[t.row for t in matches+batch])
    dump(folder/"summary.json",info)
    print("PASS",after["privacy"],"invariances",after["actual"],after["max_padding_error"],
          "resume",info["resume"],"updated",changed_layers,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--config",type=Path)
    a=parser.parse_args()
    qa(a.out,a.native,BASE if not a.config else load(a.config),a.workers)
