"""Counterexample tests for scope, combat credit, reset alignment and independent workers."""
from copy import deepcopy
from unittest.mock import patch

import act_encounter as study
import act_encounter_twin as twin
from act_base import BATCH,digest,require
from act_scores import clean
from test_act_choice import fixture,reject


def routing():
    require(study.visible("climb",[76,76,76,76])=="PHANTASMAL_GARDENER" and
            study.visible("early",[5,113])=="TUNNELER" and study.visible("boss",[54,55])=="KIN_PRIEST",
            "visible cue")
    for k,(s,j) in study.CUES.items():
        require(study.visible(s,[j])==k and not study.visible(s,[]),"missing or remembered foe")
        require(not any(study.visible(other,[j]) for other in ("climb","boss","early",None)
                        if other!=s),"wrong phase")
    reject(lambda:study.visible("climb",[76,77]))
    require([len(study.SCOPES[k]) for k in study.TIERS]==[0,0,2,4,5],"deployment changed")
    names = ["PHROG_PARASITE","KIN_PRIEST","TUNNELER","TUNNELER","TUNNELER"]
    row = dict(fights=[dict(act=1+int(i>=2),room="Boss" if i==1 else "Monster",enemies=[k])
                       for i,k in enumerate(names)])
    require([j for _,j,_ in study.exposed(row,study.CUES)]==[0,1,2],"duplicate sampling start")
    row["fights"][2]["enemies"] = []
    require([j for _,j,_ in study.exposed(row,study.CUES)]==[0,1,3],"second Act 2 fight omitted")
    row["fights"][3]["enemies"] = []
    require([j for _,j,_ in study.exposed(row,study.CUES)]==[0,1],"third Act 2 fight eligible")


def sampling():
    for n in (4,5,39,70,143,264,512,575):
        sessions = []
        for t in range(study.EPOCHS):
            a = study.schedule("TUNNELER",range(n),t)
            b = study.schedule("TUNNELER",list(range(n))[::-1],t)
            ids = sorted(set(i for i,lane in a))
            require(a==b==[(i,lane) for i in ids for lane in range(study.LANES)] and
                    len(ids)==study.GROUP,"not independent lanes of same starts")
            sessions.extend(ids)
        require(len(set(sessions))==min(study.GROUP*study.EPOCHS,n),"coverage")
    reject(lambda:study.schedule("KIN_PRIEST",[0,1,2],0))
    reject(lambda:study.schedule("TUNNELER",range(4),-1))


def openings():
    r = dict(index=0,seed="QA",initial="init",priority=0,ascension=10,mode="Standard",
             characters=["SILENT"]*2,trace=digest("old"),
             moves=[[0,0,2,0,2],[0,1,3,0,3],[0,0,3,1,2],[0,0,2,0,2]],
             starts=[dict(step=1,prefix=digest("start"))],
             fights=[dict(act=1,room="Boss",enemies=["KIN_PRIEST"],step=1,end=3,
                          end_hp=[0,0],status="loss",rounds=1)])
    z = deepcopy(r)
    z["trace"] = digest("new")
    z["moves"][2][0] = 1
    z["fights"][0].update(end_hp=[3,4],status="won")
    x,change = study.contrast_start(r,z,"boss")
    require(x==["KIN_PRIEST",1,digest(r["starts"][0]),0,[0,0,1],[1,7,1]]
            and change==[2,0,"KIN_PRIEST"],"first change or outcome")
    bank,rows = [],[]
    for i in range(study.GROUP):
        bank.append(study.prefix_record(dict(r,index=i),0,"boss"))
        rows.append(dict(trace=r["trace"],boss_enemy="KIN_PRIEST",steps=4,boss_prefix=x[2]))
    study.check_bank(bank,rows,"KIN_PRIEST")
    reject(lambda:study.check_bank(bank,rows,"LAGAVULIN_MATRIARCH"))
    reject(lambda:study.check_bank(bank[::-1],rows,"KIN_PRIEST"))
    reject(lambda:study.check_bank([dict(bank[0],source=digest("other")),*bank[1:]],rows,"KIN_PRIEST"))
    reject(lambda:study.contrast_start(r,z,"early"))
    for i,j,value in ((0,0,1),(2,1,1),(2,3,0),(2,4,3)):
        bad = deepcopy(z)
        bad["moves"][i][j] = value
        reject(lambda:study.contrast_start(r,bad,"boss"))
    bad = deepcopy(z)
    bad["starts"][0]["prefix"] = digest("other")
    reject(lambda:study.contrast_start(r,bad,"boss"))


def optimization():
    from act_proof import zero_id
    key = "KIN_PRIEST"
    parent = digest("base")
    reg = dict(identity="unit",design=dict(initialization={key:parent}))
    rows = [dict(trace=digest(i),steps=12,boss_enemy=key,boss_prefix=digest([i]))
            for i in range(study.GROUP)]
    bank = [dict(index=i,step=4,phase="boss",source=r["trace"],opening=r["boss_prefix"],
                 prefix=digest(["prefix",i]),number=0) for i,r in enumerate(rows)]
    blocks = []
    for j in range(2):
        updates = []
        for t in range(j*study.BLOCK,(j+1)*study.BLOCK):
            jobs = study.schedule(key,range(len(rows)),t)
            lines = [[i,l,digest([i,l,t]),12,4,1,2,1,1,0,0,0] for i,l in jobs]
            p = dict(first=parent,last=digest(t),ema=zero_id(),grad=.2,kl=.01,actions=3*len(lines),
                     updates=3,clip=.1,epoch=t+1,max_error=0.)
            updates.append(dict(games=lines,ppo=p))
            parent = p["last"]
        native = clean([dict(steps=12,win=0) for u in updates for _ in u["games"]])
        blocks.append(dict(before=digest(["s",j]),after=digest(["s",j+1]),native=native,
                           seconds=2.,updates=updates))
    record = dict(study="unit",cue=key,bank=bank,initial=digest("base"),blocks=blocks,
                  actor=dict(model=zero_id(),card=[0.]*1024,weights=[0.]*102))
    def test(d):
        study.validate_run(dict(d,digest=digest(d)),reg,rows,key)
    with patch.object(study,"EPOCHS",2*study.BLOCK):
        test(record)
        for field,value in (("actions",0),("first",digest("new")),("max_error",.1),("grad",0.)):
            bad = deepcopy(record)
            bad["blocks"][0]["updates"][0]["ppo"][field] = value
            reject(lambda:test(bad))
        bad = deepcopy(record)
        bad["blocks"][0]["updates"][0]["games"][1][1] = 0
        reject(lambda:test(bad))
        bad = deepcopy(record)
        bad["blocks"][0]["after"] = digest("gap")
        reject(lambda:test(bad))
        bad = deepcopy(record)
        bad["actor"]["weights"][1] = 1.
        reject(lambda:test(bad))


def panel():
    rows = fixture("test")["groups"]["joint"]["rows"]
    sample = dict(rows=rows,native=[clean(rows)],seconds=[1.])
    data = dict(id="QA",groups={k:deepcopy(sample) for k in study.TIERS},
                matches={s:[[None,None] for _ in rows] for s in ("climb","boss","early")})
    def test(d):
        d["digest"] = digest({k:v for k,v in d.items() if k!="digest"})
        return study.validate(d,"QA")
    with patch.object(study,"fresh",return_value=[x["seed"] for x in rows]),patch.object(study,"N",BATCH):
        groups = test(data)
        import act_encounter_report as report
        def samples(v):
            return dict(games=[[i,j,None,None,None,None,None,int(j<n)] for i,n in enumerate(v)
                               for j in range(study.LANES)])
        trend = report.revisits([samples([1,2,3,1]),samples([3,2,0]),samples([2,2,1])])
        require(trend==dict(starts=3,games=9,first=6,last=5,more=1,less=1,equal=1),"unpaired revisits")
        reject(lambda:report.revisits([dict(games=samples([2])["games"][1:])]))
        require(report.timing([(1.,20),(5.,50),(9000.,300)])["median_rate"]==10.,"unusual stall")
        dummy = dict(coverage=4,starts=4,games=12,seats=[10,10],replayed=80,steps=160,seconds=1.,
                     gradients=4,missing=0,revisited=trend,batches=[[1.,160]])
        with patch.object(report,"training",return_value={k:dummy for k in study.CUES}):
            result = report.analyze(data,groups)
            require(report.report(result).decode().count("差异尚不确定")==5,"null-effect report")
        z = ["TUNNELER",1,"hash",2,[0,0,4],[1,15,5]]
        duel = report.local_effect([{"both2":0}],[{"both2":1}],[[z,[2,0,"TUNNELER"]]],"early","both2")
        require(duel["TUNNELER"]==dict(n=1,changed=1,wonA=0,wonB=1,gain=1,loss=0,endA=0,endB=1,second=1),
                "local versus onward credit")
        for field,value in (("trace",digest("new")),("seed","1"),("future",True)):
            wrong = deepcopy(data)
            wrong["groups"]["vs-elite"]["rows"][0][field] = value
            reject(lambda:test(wrong))
        bad = deepcopy(data)
        bad["matches"]["boss"][0] = [["KIN_PRIEST",1,digest("bad"),0,[1,3,1],[1,3,1]],None]
        reject(lambda:test(bad))
        bad = deepcopy(data)
        bad["groups"]["joint"]["native"][0]["aborts"] = 1
        reject(lambda:test(bad))
        bad = deepcopy(data)
        bad["matches"]["climb"][2] = [None,[2,0,"PHROG_PARASITE"]]
        reject(lambda:test(bad))
    tag = dict(model="vs-early",live=False)
    proof = dict(binding=dict(tag,indices=list(range(BATCH))),
                 clients=[dict(calls=4*BATCH,seat=i,projection_bytes=200,latency_ms_p50_p95_p99=[1,2,3])
                          for i in (0,1)],native=[clean(rows)],
                 games=[dict(index=x["index"],trace=x["trace"],seats=[4,4]) for x in rows])
    doc = dict(schema=twin.SCHEMA,panels=[proof])
    with patch.object(twin,"N",BATCH):
        require(twin.verify(doc,tag,rows)==[4*BATCH]*2,"missing decisions")
        reject(lambda:twin.verify(doc,dict(tag,model="joint"),rows))
        proof["clients"][0]["calls"] -= 1
        reject(lambda:twin.verify(doc,tag,rows))


def reviews():
    from act_followup_steps import annotate,reader,Choice
    pi = Choice(None,weights={"route":[1.]})
    pi.events = [[dict(step=0,seat=1,scope="route",old=1,chosen=0,options=[dict(index=0,x=[.125])])]]
    steps = [dict(selected=0,step=0,seat=1,combat=False,options=[{},{}])]
    annotate(steps,pi)
    require(steps[0]["menu_fit"]==dict(old=1,values=[.125,0.]),"decision margins")
    steps[0]["selected"] = 1
    reject(lambda:annotate(steps,pi))
    marker = "</script><script>alert(1)</script>"
    page = reader([dict(model="trial",title=marker)],{},"encounters",9)
    require(marker not in page and "估计变化" in page and "专训出牌" in page and
            "step-list.html" in page,"unsafe or incomplete local reader")


if __name__=="__main__":
    routing()
    sampling()
    openings()
    optimization()
    panel()
    reviews()
    require(len(set(study.fresh()))==study.N,"test size")
    print("PASS visible-only scope, training coverage, matched actions, natural panels and seat isolation")
