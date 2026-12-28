"""Post-acceptance counts only. Never change actions and never pass these records to the model."""
from common0 import Counter,require
from visible import T,C,S,E,W,A,R,P,O,Verb,Kind,ItemZone,CreatureKind,card_text,vocab_tables
from objectives import relics


class Inspector:
    def __init__(self):
        self.states=[]
        self.menu=[]
        self.counts=Counter()
        self.thorn_id=next(k for k,v in vocab_tables()[0].items() if v==0)

    def __call__(self,t,f,g,q,b,j,z,choices,h,vocab):
        self.counts["steps"]+=1
        i=q.seat
        if q.stage==0:
            self.counts["combat"]+=1
            if f.kind!=Kind.COMBAT:
                return
            thorns={}
            for w in f.table(T.POWERS):
                k=int(w[W.OWNER_ROW])
                if (int(w[W.VISIBLE_MASK])&(1<<i) and w[W.POWER_ID]==self.thorn_id and
                    0<=k<len(f.table(T.CREATURES)) and
                    f.table(T.CREATURES)[k,E.KIND]==CreatureKind.ENEMY and w[W.AMOUNT]>0):
                    thorns[k]=int(w[W.AMOUNT])
            if not thorns:
                return
            self.counts["has_thorns"]+=1
            at_risk={}
            for pos,idx in enumerate(b):
                act=f.actions[idx]
                target=int(act[A.TGT_ROW])
                if (target in thorns and act[A.VERB]==Verb.PLAY_CARD and act[A.SRC_TABLE]==T.CARDS):
                    x=f.table(T.CARDS)[int(act[A.SRC_ROW])]
                    require(x[C.SEAT]==i,"unowned source")
                    if card_text(x)[0]:
                        at_risk[pos]=dict(stacks=thorns[target],card=vocab.name("card",int(x[C.CARD_ID])),
                            enemy=vocab.name("monster",int(f.table(T.CREATURES)[target,E.MODEL_ID])))
            if not at_risk:
                return
            a=f.table(T.SEATS)[i]
            hp,block=int(a[S.HP]),int(a[S.BLOCK])
            danger={p for p,v in at_risk.items() if v["stacks"]>=hp+block}
            self.counts["offered"]+=1
            self.counts["attack"]+=int(j in at_risk)
            self.counts["danger"]+=int(bool(danger))
            self.counts["risk_taken"]+=int(j in danger)
            after=int(g.table(T.SEATS)[i,S.HP])
            self.counts["ko_after_risk"]+=int(j in danger and after==0)
            self.states.append(dict(seed=t.seed,index=t.index,step=int(f.step_id),seat=i,
                 hp=hp,block=block,after=after,selected=j,options=len(b),
                 targets={str(k):v for k,v in at_risk.items()},danger=sorted(danger),
                 taken=j in at_risk,unsafe=j in danger,chosen=h.final_action["move"]))
            return
        if f.kind not in (Kind.REWARD,Kind.REST,Kind.TREASURE,Kind.SHOP):
            return
        label=choices[j]
        if not label.startswith("CHOOSE_OPTION/"):
            return
        ac=f.actions[b[j]]
        name=None
        if ac[A.SRC_TABLE]==T.OPTIONS:
            item=f.table(T.OPTIONS)[int(ac[A.SRC_ROW])]
            rt,rr=int(item[O.REF_TABLE]),int(item[O.REF_ROW])
            if rt in (T.CARDS,T.POTIONS,T.RELICS) and rr>=0:
                obj=f.table(rt)[rr]
                cat,key={T.CARDS:("card",C.CARD_ID),T.POTIONS:("potion",P.POTION_ID),T.RELICS:("relic",R.RELIC_ID)}[rt]
                name=cat+"/"+vocab.name(cat,int(obj[key]))
        self.menu.append(dict(seed=t.seed,index=t.index,step=int(f.step_id),seat=i,move=label,item=name,
                  hp_diff=int(g.table(T.SEATS)[i,S.HP])-int(f.table(T.SEATS)[i,S.HP]),
                  gold_diff=int(g.table(T.SEATS)[i,S.GOLD])-int(f.table(T.SEATS)[i,S.GOLD]),
                  relic_diff=relics(g,i)-relics(f,i)))

    def data(self):
        return dict(counts=dict(self.counts),states=self.states,resources=self.menu)
