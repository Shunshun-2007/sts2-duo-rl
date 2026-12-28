"""Local stdio inference, one worker per seat. No game connection, no polling and no policy updates."""
from campaign import require,Path,parse,digest,SCRIPT,normalized,BASE,verified0
from shared_duo import (np,runtime,prior,LocalState,GROUPS,RES,EXTRA,CONTEXT,Kind)
from evaluate_duo import actor,policy_id
from tokens import DIMS,NUM,PUBLIC,View
from streams import HDIM
from base import FAMILIES
import sys,base64,json,argparse


WIRE="local-seat-v1"
LIMIT=4*1024*1024


def enc(x,dtype):
    return base64.b64encode(np.ascontiguousarray(x,dtype=dtype).tobytes()).decode("ascii")


def dec(text,dtype,shape):
    require(isinstance(text,str),"expected an array")
    raw=base64.b64decode(text,validate=True)
    x=np.frombuffer(raw,dtype=dtype).reshape(*shape).copy()
    require(np.isfinite(x).all(),"nonfinite data")
    return x


def pack(q):
    # No raw action IDs, other-seat candidates, full frames, RNG state, returns or handles.
    v=q.view
    doc=dict(length=len(v.cats),n=v.n,cats=enc(v.cats,"<i4"),nums=enc(v.nums,"<f4"),
             public=enc(v.public,"<f4"),stage=q.stage,kind=int(q.kind),mode=enc(q.mode,"<f4"),
             extra=enc(q.extra,"<f4"))
    if q.stage:
        doc.update(group=q.group,family=q.family,history=enc(q.hist,"<f4"),
                   active=enc(q.active,"u1"),inventory=enc(q.own,"<i4"))
    return doc


def unpack(doc,seat):
    require(type(doc) is dict and seat in (0,1),"local data expected")
    common={"length","n","cats","nums","public","stage","kind","mode","extra"}
    menu={"group","family","history","active","inventory"}
    stage=doc["stage"]
    require(type(stage) is int and stage in (0,1) and set(doc)==(common|menu if stage else common),
            "extra or missing field")
    t,n=doc["length"],doc["n"]
    require(type(n) is type(t) is int and 0<n<t<=4096,"token bounds")
    cats=dec(doc["cats"],"<i4",(t,len(DIMS)))
    nums=dec(doc["nums"],"<f4",(t,NUM))
    require((cats>=0).all() and (cats<DIMS).all(),"bad token vocabulary")
    v=View(cats,nums,dec(doc["public"],"<f4",(PUBLIC,)),n)
    kind=Kind(doc["kind"])
    require(kind!=Kind.TERMINAL,"terminal decision")
    env=dec(doc["mode"],"<f4",(CONTEXT,))
    require(env[0] in (0.,1.) and (env[0] or not env[1:].any()),"mode")
    if not stage:
        return LocalState(v,0,seat,kind,-1,None,None,extra=dec(doc["extra"],"<f4",(t,EXTRA)),mode=env)
    family,g=doc["family"],doc["group"]
    require(type(family) is type(g) is int and -1<=family<len(FAMILIES) and
            g==(GROUPS.index(kind.name) if kind.name in GROUPS else len(GROUPS)-1),"menu family")
    h=dec(doc["history"],"<f4",(n,HDIM))
    a=dec(doc["active"],"u1",(n,))
    own=dec(doc["inventory"],"<i4",(-1,))
    require(len(own)<=4096 and (own>1).all() and (own<1024).all() and (a<=1).all()
            and bool(a.any())==(family>=0),"invalid menu")
    return LocalState(v,1,seat,kind,family,a.astype(bool),h,extra=dec(doc["extra"],"<f4",(n,RES)),
                      group=g,own=own,mode=env)


def answer(d,pi,seat,seq):
    require(set(d)=={"protocol","seat","seq","local"} and d["protocol"]==WIRE and
            type(d["seat"]) is type(d["seq"]) is int and d["seat"]==seat and d["seq"]==seq,
            "wrong seat, stale or skipped action")
    q=unpack(d["local"],seat)
    z=pi([q])[0]
    require(z.shape==(q.view.n,) and np.isfinite(z).all(),"policy output")
    # Nothing about the candidate count, hand, scores or hidden state is sent back.
    return dict(seq=seq,seat=seat,index=int(z.argmax()))


def send(d):
    print(json.dumps(d,separators=(",",":"),allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seat",type=int,choices=(0,1),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--identity",required=True)
    a=parser.parse_args()
    runtime()
    parse(a.model)
    verified0(live=False)
    old=prior()
    pi=actor(a.out,a.model,a.identity,old)
    send(dict(protocol=WIRE,seat=a.seat,policy=policy_id(a.out,a.model,a.identity,old),
              scripts=digest({k:normalized(BASE/k) for k in SCRIPT})))
    seq=0
    while True:
        line=sys.stdin.buffer.readline(LIMIT+1)
        if not line:
            break
        require(len(line)<=LIMIT and line.endswith(b"\n"),"frame length")
        send(answer(json.loads(line),pi,a.seat,seq))
        seq+=1


if __name__=="__main__":
    main()
