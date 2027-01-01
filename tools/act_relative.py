"""A prospective training-method comparison prompted by saturation on the original TRAIN split."""
import act_base as b
import act_duel_bank as d
import act_duel as u
from act_base import ROOT,TOOL,BATCH,require,now,digest,load,atomic,normalized
from functools import lru_cache


REG = ROOT/"docs/evidence/acts-relative-train.json"
PANEL = ROOT/"docs/evidence/acts-relative-seeds.json"
OUT = ROOT/"docs/results-acts-relative"
PUBLIC = d.PUBLIC/"relative"
SUB = "relative"
N = 1536
NAME = "silent-a10-paired-score-decomposition-20270101-01"
ABS,ELITE,BOSS,BOTH = "absolute","relative-elite","relative-boss","relative-both"
ARMS = (d.PARENT,ABS,ELITE,BOSS,BOTH)
SPLIT = {d.PARENT:(),ABS:(),ELITE:("Elite",),BOSS:("Boss",),BOTH:tuple(d.ROOMS)}
EDGES = ((ABS,ELITE,"Elite"),(BOSS,BOTH,"Elite"),(ABS,BOSS,"Boss"),(ELITE,BOTH,"Boss"))


@lru_cache(None)
def panel():
    m,e,f,c = d.m,d.e,d.f,d.c
    new = b.make_panel(NAME,1,1,N)["partitions"]["test"]
    old = load(b.p.OLD/"revisit/registration.json")["plan"]
    panels = [b.seeds(),b.partition(),b.panel(),b.stock_panel(),b.p.short_panel(),b.p.prior_panel(),
        b.p.mix_panel(),b.p.fit_panel(),b.p.erase_panel(),b.p.panel(),b.make_panel(old["fresh"],1,old["fresh_n"],1),
        load(b.EVID/"panel.json"),b.make_panel("duo-a0-scoped-20261228-01",1,1,192),
        b.make_panel("a0-silent-duo-guard-20261228-r1",1,1,192),b.make_panel(c.NAME,1,1,c.N),
        dict(partitions=m.partitions()),b.make_panel(e.NAME,1,1,e.N),b.make_panel(f.NAME,1,1,f.N),d.seeds()]
    panels.extend(load(b.HERE/f"runs/pilot-{i}/panel.json") for i in (1701,1702,1703))
    other = (*b.QA_SEEDS,*map(b.label,b.QA),"9CRED1T28A10",*b.rest_seeds(),*b.transfer_seeds(),
             "000DU0LAB001","000DU0LAB002")
    require(len(set(new))==len(new)==N and N%BATCH==0 and set(new).isdisjoint(other) and
            all(set(new).isdisjoint(s for v in a["partitions"].values() for s in v) for a in panels),
            "relative test overlap")
    return new


def primary(winner):
    require(winner in ARMS[1:],"unknown preselected combination")
    return ((d.PARENT,winner,"entry"),(ABS,BOTH,"entry"),(ABS,ELITE,"survival"),(ABS,BOSS,"fast"),
            (d.PARENT,ABS if winner!=ABS else BOTH,"entry"))


def training(write=False,qa=False):
    base,assets,menu,nets,bank = u.study()
    files = ("act_relative","act_relative_train","act_relative_model")
    plan = dict(schema="duo-conditional-odds/1",base=base["identity"],parent=base["design"]["parent"],
                bank=base["design"]["bank"],initial=base["design"]["initial"],panel=digest(panel()),
                arms={k:list(v) for k,v in SPLIT.items()},edges=[list(x) for x in EDGES],
                sources={k:normalized(TOOL/(k+".py")) for k in files},n=N,
                reason="Original Elite training EMA candidates were not yet evaluated. On updates 189-192 "
                       "the mean post-update fraction of play logits within 5 percent of the absolute tanh cap "
                       "was about 0.835. Add an independent prospective check. Do not replace the original test.",
                fixed="Same initialization, parameters, observation, masks, train openings and ordering, sampling "
                      "streams, matched lanes, rewards, optimizer, EMA cadence and number of natural episodes. "
                      "Outcomes and therefore action counts may differ. One changed policy parameterization. "
                      "Two rooms are trained independently from zero, never continued from the first experiment.",
                change="Eight existing state-only linear coefficients shift the mass of play vs non-play. "
                       "Mean-center all remaining raw play scores before tanh. Remove the resulting change "
                       "in play log-sum-exp at T=1.25. Each component has its own tanh cap, so the sum can "
                       "exceed the original absolute per-action cap. Report saturation on centered rank separately.",
                selection="Repeat the original two-snapshot dev selection per room on the SAME 384 dev openings. "
                          "Compare the best original and relative snapshot per room by that same score, ties keep "
                          "the original formula. Freeze a provisional winner before the new test. No gradients on dev.",
                inference="Five full deployments from scratch on a new held-out panel. C is rest-combat. The four "
                          "others form a 2x2 with both trained heads installed, switching just the formula and fitted "
                          "weights per room. No inference branch receives outcomes, continuation scripts or the seed.",
                tests="One family of five two-sided exact McNemar comparisons with Holm adjustment. "
                      "C vs preselected winner entry, absolute vs both-relative entry, "
                      "absolute vs relative-elite first victory on matched Elite starts, "
                      "absolute vs relative-boss victory by turn 12 on matched Boss starts, and "
                      "C vs absolute entry (C vs both-relative if the winner is absolute). "
                      "Report Wilson rates and marginal paired bootstrap intervals, 5000 iterations with seed 117923.")
    doc = dict(design=plan,identity=digest(plan))
    if not qa:
        d.m.written(PANEL,panel(),write)
        if write and not REG.exists():
            atomic(REG,dict(**doc,utc=now()))
        require(all(load(REG)[k]==v for k,v in doc.items()),"different relative training experiment")
    return doc,assets,menu,nets,bank


def path(room):
    require(room in d.ROOMS,"bad room")
    return PUBLIC/(room.lower()+".json")


def same_jobs(original,candidate):
    """Outcomes may diverge. The complete opening, lane and number of replayed actions may not."""
    def schedule(report):
        return [[[(v[0],v[1],v[4]) for v in epoch["games"]] for epoch in block["updates"]]
                for block in report["blocks"]]
    require(schedule(original)==schedule(candidate),"unequal training budget or different prefixes")


def trained():
    reg,assets,menu,nets,bank = training()
    original = dict(identity=reg["design"]["base"],design=dict(initial=reg["design"]["initial"]))
    models = {ABS:{},BOTH:{}}
    for room in d.ROOMS:
        left,right = load(u.model_path(room)),load(path(room))
        models[ABS][room] = u.validate(left,original,bank,room)
        models[BOTH][room] = u.validate(right,reg,bank,room)
        same_jobs(left,right)
    return reg,assets,menu,nets,models


if __name__=="__main__":
    parser = d.parser(__doc__)
    parser.add_argument("action",choices=("qa","register","train","verify"))
    a = parser.parse_args()
    if a.action=="verify":
        reg,_,_,_,models = trained()
        print("PASS same indices, lanes, prefixes and training budget",reg["identity"],len(panel()))
    else:
        config = training(a.action=="register",a.action=="qa")
        if a.action=="register":
            print("Registered relative score study",config[0]["identity"],len(panel()))
        else:
            from act_relative_train import run
            run(a,*config)
