"""Compare public, read-only milestones from two consented logs. Never evaluate skill or win rate."""
from collections import Counter,defaultdict,deque
from itertools import zip_longest
from pathlib import Path
import re,sys,json,hashlib,argparse

GAME="395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0"
EVENTS={"open","close","room","act","vote","choice","request","queue","begin","applied"}
ACTIONS={"PlayCardAction","EndPlayerTurnAction","UsePotionAction"}
HEADER={"Schema","Version","Game","Code","Role","Seat","Mode","Ascension","Seats","Platform"}
ROW={"Seq","ElapsedMs","Phase","Owner","Action","Card","State"}
STATE={"Act","Floor","Room","Phase","Round","Team","Enemies"}


def need(test,reason):
    if not test:
        raise ValueError(reason)


def unique(entries):
    out={}
    for key,value in entries:
        need(key not in out,"duplicate JSON field")
        out[key]=value
    return out


def load(path):
    need(0<path.stat().st_size<=128*1024**2,"invalid log size")
    with path.open("r",encoding="utf-8-sig") as f:
        rows=[]
        for k,line in enumerate(f):
            need(k<=100001 and len(line)<=16384,"record limit")
            rows.append(json.loads(line,object_pairs_hook=unique))
    return rows[0],rows[1:]


def integers(arr,width):
    return type(arr) is list and len(arr)==width and all(type(n) is int and -1000000<n<1000000 for n in arr)


def validate(h,rows,role):
    need(type(h) is dict and set(h)==HEADER and h["Schema"]=="duo-observer/1" and h["Version"]=="0.1.0"
         and h["Game"]==GAME and h["Platform"]=="Steam" and h["Mode"] in ("Standard","Dread")
         and h["Role"]==role and type(h["Seat"]) is int and h["Seat"] in (0,1)
         and h["Ascension"]==10 and h["Seats"]==["SILENT","SILENT"]
         and re.fullmatch("[0-9a-f]{32}",h["Code"]),"wrong observer version, role, platform, game or lineup")
    need(len(rows)>=2 and rows[0]["Phase"]=="open" and rows[-1]["Phase"]=="close","unclosed trace")
    last=-1
    for ix,r in enumerate(rows):
        need(type(r) is dict and set(r)==ROW and type(r["Seq"]) is type(r["ElapsedMs"]) is int and
             ix==r["Seq"] and last<=r["ElapsedMs"]<=14400000 and r["ElapsedMs"]>=0,"bad sequence or time")
        last=r["ElapsedMs"]
        phase,owner=r["Phase"],r["Owner"]
        need(phase in EVENTS and (phase=="open")== (ix==0) and (phase=="close")== (ix+1==len(rows)),
             "duplicate or invalid boundary")
        is_action=phase in {"request","queue","begin","applied"}
        need(type(owner) is int and owner in ((0,1) if is_action or phase in ("vote","choice") else (-1,))
             and (phase not in ("request","vote","choice") or owner==h["Seat"]),"unexpected event owner")
        need(r["Action"] in (ACTIONS if is_action else {"None"}),"unreviewed gameplay action")
        if phase=="applied" and r["Action"]=="PlayCardAction":
            need(type(r["Card"]) is str and re.fullmatch("[A-Z0-9_]{1,128}",r["Card"]),"card identifier")
        else:
            need(r["Card"] is None,"unexpected card information")
        state=r["State"]
        need(type(state) is dict and set(state)==STATE and
             all(type(state[k]) is str and re.fullmatch("[A-Za-z0-9_]{1,64}",state[k]) for k in ("Room","Phase"))
             and integers([state["Act"],state["Floor"],state["Round"]],3)
             and len(state["Team"])==2 and all(integers(a,5) for a in state["Team"])
             and len(state["Enemies"])<=64 and all(integers(a,3) for a in state["Enemies"]),"state shape")


def summary(h,rows):
    counts=Counter(r["Phase"] for r in rows)
    starts=defaultdict(deque)
    queues=Counter()
    begun=Counter()
    warnings=[]
    latency=[]
    for r in rows:
        key=(r["Owner"],r["Action"])
        phase=r["Phase"]
        if phase=="request":
            starts[key].append(r["ElapsedMs"])
        if phase=="queue":
            queues[key]+=1
        if phase=="begin":
            if not queues[key]:
                warnings.append([r["Seq"],"missing queue notice"])
            begun[key]+=1
        if phase=="applied":
            if not begun[key]:
                warnings.append([r["Seq"],"missing execution start"])
            else:
                begun[key]-=1
            if not queues[key]:
                warnings.append([r["Seq"],"missing queue for applied action"])
            else:
                queues[key]-=1
            if key[0]==h["Seat"] and starts[key]:
                latency.append(r["ElapsedMs"]-starts[key].popleft())
    # Request timestamps are only approximately paired. No host acknowledgment is inferred.
    latency.sort()
    return dict(seat=h["Seat"],events=dict(counts),applied_by_seat=[
        sum(r["Phase"]=="applied" and r["Owner"]==i for r in rows) for i in (0,1)],
        unpaired_requests=sum(len(q) for q in starts.values()),unpaired_queues=sum(queues.values()),
        local_request_to_apply_ms_estimate=[latency[round((len(latency)-1)*p)] for p in (.5,.95,.99)]
           if latency else None,issues=warnings[:8])


def compare(host,client):
    a,x=host
    b,y=client
    validate(a,x,"Host")
    validate(b,y,"Client")
    need(a["Seat"]!=b["Seat"] and a["Code"]==b["Code"] and a["Mode"]==b["Mode"],
         "different pair code, game mode or duplicate seat")
    left=summary(a,x)
    right=summary(b,y)
    def anchors(rows):
        return [r for r in rows if r["Phase"] in ("open","act","room","applied","close")]
    u,v=anchors(x),anchors(y)
    mismatch=None
    for k,(rh,rc) in enumerate(zip_longest(u,v)):
        if not rh or not rc:
            mismatch=dict(checkpoint=k,fields=["missing checkpoint"])
            break
        diff=[f for f in ("Phase","Owner","Action","Card") if rh[f]!=rc[f]]
        diff.extend("State."+f for f in sorted(STATE) if rh["State"][f]!=rc["State"][f])
        if diff:
            mismatch=dict(checkpoint=k,host_seq=rh["Seq"],client_seq=rc["Seq"],fields=diff)
            break
    coverage=all(all(d["applied_by_seat"]) and d["events"].get("request",0)>0 and
                 d["events"].get("begin",0)>0 and d["events"].get("room",0)>0 for d in (left,right))
    warnings=any(d["issues"] or d["unpaired_queues"] or d["unpaired_requests"] for d in (left,right))
    status="different" if mismatch else "insufficient" if not coverage else "review" if warnings else "aligned"
    return dict(status=status,mode=a["Mode"],host=left,client=right,anchors=[len(u),len(v)],
                first_difference=mismatch,passive_only=True,policy_executed_by_observer=False,
                limitation="Only the recorded public milestones are compared. No proof of unobserved choices, "
                           "network delivery, reconnect, model execution, complete clear or record authenticity.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--host",required=True,type=Path)
    p.add_argument("--client",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    try:
        d=compare(load(a.host),load(a.client))
        d["source_sha256"]=[hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.host,a.client)]
    except (ValueError,KeyError,IndexError,TypeError,OSError,RecursionError) as exc:
        d=dict(status="invalid",failure=str(exc) if type(exc)==ValueError else type(exc).__name__)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as fp:
        json.dump(d,fp,ensure_ascii=False,indent=2)
    print(d["status"],a.out)
    return 0 if d["status"]=="aligned" else 1


if __name__=="__main__":
    sys.exit(main())
