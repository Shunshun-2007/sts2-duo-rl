"""Complete the selected combination's 2x2 ablation using only the missing cells of two frozen panels."""
from math import isfinite

import act_duel_bank as bank
import act_duel_eval as first
import act_duel_protocol as p
import act_relative as rel
import act_relative_eval as second
from act_base import ROOT,TOOL,BATCH,load,normalized,digest,require


OUT = ROOT/"docs/results-acts-selected"
REG = ROOT/"docs/evidence/acts-selected-test.json"
SUB = "selected"
# Logical keys in this study. In particular "boss" always means the split Boss alone here.
C,E,B,W,A = bank.PARENT,"elite","split-boss","selected",rel.ABS
ARMS = (C,E,B,W,A)
REUSE = {"duel":{C:C,E:"elite",A:"duo"},"relative":{C:C,W:rel.BOSS,A:rel.ABS}}
SQUARE = ((C,E,"Elite"),(B,W,"Elite"),(C,B,"Boss"),(E,W,"Boss"))
EDGES = (*SQUARE,(A,W,"Boss"),(E,A,"Boss"))
CONTRASTS = ((C,W,"entry"),(C,E,"entry"),(C,B,"entry"),(B,W,"entry"),(E,W,"entry"),
             (C,E,"survival"),(C,B,"fast"),(E,W,"fast"),(A,W,"entry"),(A,W,"fast"))
CHUNKS = 128


def tokens(panel):
    require(panel in REUSE,"unknown panel")
    return bank.tokens("test") if panel=="duel" else rel.panel()


def missing(panel):
    return tuple(k for k in ARMS if k not in REUSE[panel])


def policy(key,models,selection):
    require(selection["winner"]==rel.BOSS and key in ARMS,"wrong dev selection or arm")
    both,relative = second.policy(rel.BOSS,models,selection)
    if key==A:
        return second.policy(rel.ABS,models,selection)
    if key==C:
        return {},()
    if key==W:
        return both,relative
    if key==B:
        return {"Boss":both["Boss"]},("Boss",)
    return {"Elite":both["Elite"]},()


def freeze(write=False):
    u = first.design("test")
    v = second.design("test")
    require(u[5]==v[5][rel.ABS] and v[5]["winner"]==rel.BOSS and
            set(tokens("duel")).isdisjoint(tokens("relative")) and
            [len(tokens(k)) for k in REUSE]==[2560,1536],"different registered comparison")
    weights = {}
    for k in ARMS:
        h,r = policy(k,v[4],v[5])
        for panel,old in REUSE.items():
            if k not in old:
                continue
            if panel=="duel":
                expected = first.heads(old[k],u[4],u[5]),()
            else:
                expected = second.policy(old[k],v[4],v[5])
            require((h,tuple(r))==expected,"wrong source mapping")
        weights[k] = dict(split=list(r),models={room:a["model"] for room,a in h.items()})
    files = ("act_selected","act_selected_run","act_selected_stats","act_duel_protocol","act_duel_run",
             "act_duel_stats","act_relative_eval","act_relative_model","act_duel_eval")
    plan = dict(schema="silent-selected-missing-cells/1",source=dict(duel=u[0],relative=v[0]),
        choice=v[5],arms=list(ARMS),deployments=weights,reuse=REUSE,
        missing={k:list(missing(k)) for k in REUSE},seeds={k:digest(tokens(k)) for k in REUSE},
        comparisons=[list(c) for c in CONTRASTS],edges=[list(c) for c in EDGES],chunks=CHUNKS,
        reason="Supplement after dev preselection, registered during original runs before reviewing outcomes. "
               "Reuse both holdouts. No re-selection or new independent seeds. Single paired Holm family "
               "of ten descriptive comparisons across the union. Block stability only descriptive.",
        analysis={k:normalized(TOOL/(k+".py")) for k in files})
    identity = first.register(REG,plan,write)
    return identity,plan,v


def base(panel,plan):
    if panel=="duel":
        doc = load(bank.OUT/"test.json")
        p.validate(doc,plan["source"][panel],"test",plan["choice"][rel.ABS])
    else:
        doc = load(rel.OUT/"test.json")
        second.validate(doc,plan["source"][panel],plan["choice"])
    return doc


def validate(doc,panel,identity,source):
    require(set(doc)=={"id","split","selected","groups","edges","digest"} and doc["id"]==identity and
            doc["split"]==panel and doc["selected"]=={"base":first.content(source)} and
            set(doc["groups"])==set(missing(panel)) and set(doc["edges"])=={x+"|"+y for x,y,_ in EDGES} and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}),"invalid supplemental ledger")
    seeds = tokens(panel)
    rows = {k:source["groups"][name]["rows"] for k,name in REUSE[panel].items()}
    for k,g in doc["groups"].items():
        require(set(g)=={"rows","batches"} and len(g["batches"])*BATCH==len(g["rows"])==len(seeds),
                "incomplete supplementary arm")
        rows[k] = g["rows"]
        for i,(r,seed) in enumerate(zip(rows[k],seeds,strict=True)):
            p.shape(r,i,seed)
        for j,(proof,t) in enumerate(g["batches"]):
            require(proof==bank.c.clean([r["team"] for r in rows[k][j*BATCH:(j+1)*BATCH]]) and
                    type(t) in (float,int) and isfinite(t) and t>0,"wrong host result")
    require(set(rows)==set(ARMS),"incomplete comparison")
    for x,y,room in EDGES:
        for a,b,delta in zip(rows[x],rows[y],doc["edges"][x+"|"+y],strict=True):
            p.check_difference(a,b,delta,room)
    p.check_square([doc["edges"][x+"|"+y] for x,y,_ in SQUARE])
    return rows


def verified(panel,config):
    identity,plan,_ = config
    source = base(panel,plan)
    doc = load(OUT/(panel+".json"))
    return doc,validate(doc,panel,identity,source)


if __name__=="__main__":
    cli = bank.parser(__doc__)
    cli.add_argument("action",choices=("register","verify","run"))
    cli.add_argument("--panel",choices=tuple(REUSE))
    a = cli.parse_args()
    if a.action=="register":
        require(not a.panel and not a.audit and not a.until,"no partial registration")
        print("Frozen supplemental comparison",freeze(True)[0])
    elif a.action=="verify":
        config = freeze()
        for key in ([a.panel] if a.panel else REUSE):
            doc,rows = verified(key,config)
            print("PASS",key,len(rows[C]),missing(key),doc["digest"])
    else:
        require(a.panel,"choose the reference panel")
        from act_selected_run import run
        run(a,freeze())
