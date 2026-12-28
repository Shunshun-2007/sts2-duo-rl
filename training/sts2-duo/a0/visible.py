"""One-seat inputs. Everything read here is printed on an identified card or in the current public UI.
Labels (including encounter index and outcomes) live in arena.py, never in this module.
"""
from common0 import require,DIST,load
from dataclasses import dataclass
from functools import lru_cache
from streams import Local
from spire.schema import (Table as T,CardCol as C,ActionCol as A,PowerCol as W,OptionCol as O,CreatureKind,
        CreatureCol as E,SeatCol as S,RelicCol as R,PotionCol as P,IntentCol as I,ItemZone,Verb,Kind,Zone,G)
from math import tanh
import numpy as np

# Never inspect APPLIER_ROW, ORDER, private effects, next-turn poison or predicted rolls.
POWER_NAMES=("THORNS","WEAK","VULNERABLE","STRENGTH","DEXTERITY","FRAIL","POISON","VIGOR",
             "INTANGIBLE","ARTIFACT","BUFFER","AFTERIMAGE","TANGLED","DOUBLE_DAMAGE","BLOCK_NEXT_TURN",
             "NO_BLOCK","SLOW","REFLECT","SOAR","RITUAL")
# Counts for the last channel include other visible statuses.
PD=len(POWER_NAMES)+1
BASIC=40
EXTRA=BASIC+2*PD+4
ECON=("REWARD","TREASURE","REST","SHOP")
ACTIONS=("Gold","Card","Relic","Potion","UpgradeCard","RemoveCard","SpecialCard",
         "HEAL","SMITH","MEND","CHARACTER_CARD","COLORLESS_CARD","RELIC","POTION","CARD_REMOVAL",
         "PROCEED","OPEN_CHEST","TREASURE_RELIC","USE_POTION","DISCARD_POTION","Other")
RES=72


@dataclass(slots=True)
class Query(Local):
    extra: object=None
    group: int=-1
    own: object=None


@lru_cache(maxsize=1)
def vocab_tables():
    cats=load(DIST/"vocab/vocab.json")["categories"]
    powers=cats["power"]["entries"]
    mapping={powers.index(k+"_POWER"):j for j,k in enumerate(POWER_NAMES) if k+"_POWER" in powers}
    require(len(mapping)==len(POWER_NAMES),"missing power feature")
    card={}
    data=load(DIST/"vocab/catalog.json")["categories"]
    for cid,rows in data["card"].items():
        for row in rows:
            def printed(key):
                x=row["vars"].get(key,{})
                return float(x["base"]) if x.get("printed") and x.get("base") is not None else 0.
            card[int(cid),row["level"]]=(float(row["type"]=="Attack"),float(row["type"]=="Skill"),
                      float(row["type"]=="Power"),float(row["gains_block"]),printed("Damage")/10,
                      printed("Block")/8,printed("PoisonPower")/4,printed("WeakPower")/2,printed("Cards")/3,
                      printed("HitCount")/3,float(row["target_type"]=="AllEnemies"),float(row["costs_x"]))
    return mapping,card


def visible_powers(f,seat,owners):
    """Only map the acting player's own and living enemies' known power rows."""
    index,_=vocab_tables()
    result={i:np.zeros(PD,np.float32) for i in owners if i>=0}
    for row in f.table(T.POWERS):
        if not (int(row[W.VISIBLE_MASK]) & (1<<seat)):
            continue
        j=int(row[W.OWNER_ROW])
        if j not in result:
            continue
        k=int(row[W.POWER_ID])
        n=int(row[W.AMOUNT])
        vec=result[j]
        if k in index:
            vec[index[k]]+=tanh(n/(2 if index[k]==0 else 4))
        vec[-1]+=.125
    return result


def card_text(x):
    _,card=vocab_tables()
    cid=int(x[C.CARD_ID])
    return card.get((cid,int(x[C.UPGRADE_LEVEL])),card.get((cid,0),(0.,)*12))


def combat(f,q,bind):
    v,seat=q.view,q.seat
    ns=len(v.cats)
    first=ns-v.n
    extra=np.zeros((ns,EXTRA),np.float32)
    s=f.table(T.SEATS)[seat]
    mine=int(s[S.CREATURE_ROW])
    foes=[j for j,x in enumerate(f.table(T.CREATURES)) if x[E.KIND]==CreatureKind.ENEMY and x[E.ALIVE]]
    hand=[x for x in f.table(T.CARDS) if x[C.SEAT]==seat and x[C.ZONE]==Zone.HAND]
    require(first==1+len(hand)+len(foes),"token alignment")
    visible=visible_powers(f,seat,[mine]+foes)
    self_state=visible.get(mine,np.zeros(PD,np.float32))
    for j,x in enumerate(hand,1):
        extra[j,:12]=card_text(x)
    for i,j in enumerate(foes,1+len(hand)):
        extra[i,BASIC:BASIC+PD]=visible[j]
    incoming=max(0.,float(v.nums[0,24])*30)
    blk=int(s[S.BLOCK])
    hp=int(s[S.HP])
    gap=max(0.,incoming-blk)
    ctx=(hp/max(1,int(s[S.MAX_HP])),hp/40,blk/15,incoming/20,gap/12,
         int(s[S.ENERGY])/3,len(foes)/4,len(hand)/7,int(f.gvals[G.COMBAT_ROUND])/7,
         int(f.gvals[G.ACT_INDEX])/2)
    extra[0,12:22]=ctx
    extra[first:,12:22]=ctx
    extra[0,BASIC+PD:BASIC+2*PD]=self_state
    extra[first:,BASIC+PD:BASIC+2*PD]=self_state
    max_thorns=max((visible[h][0] for h in foes),default=0.)
    for i,n in enumerate(bind,first):
        a=f.actions[n]
        row=extra[i]
        if a[A.SRC_TABLE]==T.CARDS:
            x=f.table(T.CARDS)[int(a[A.SRC_ROW])]
            require(x[C.SEAT]==seat and x[C.ZONE] in (Zone.HAND,Zone.CHOICE,Zone.OFFER),
                    "printed fields from hidden source")
            row[:12]=card_text(x)
        target=int(a[A.TGT_ROW])
        m=v.nums[i]
        if target in visible and target!=mine:
            row[BASIC:BASIC+PD]=visible[target]
        in_attack=float(row[0] and a[A.VERB]==Verb.PLAY_CARD)
        # Interactions of public numeric inputs. They never mask or select an action.
        row[22:28]=(m[0],m[8],m[10],m[14],m[15],m[12])
        row[28:34]=(a[A.VERB]==Verb.END_TURN,a[A.VERB]==Verb.USE_POTION,
                    a[A.VERB]==Verb.DISCARD_POTION,a[A.VERB]==Verb.PLAY_CARD,
                    a[A.VERB]==Verb.SELECT_CARD,f.kind==Kind.COMBAT)
        row[34:40]=(in_attack*gap/12,row[3]*gap/12,row[3]*blk/10,row[4]*m[14],row[0]*m[8],row[3]*incoming/15)
        thorns=max_thorns if row[10] else row[BASIC]
        row[-4:]=(max_thorns,in_attack*thorns,in_attack*thorns/(1+blk),in_attack*thorns/(1+hp/5))
    return extra


def act_name(tag):
    parts=tag.split("/")
    if len(parts)>2 and parts[1]=="TREASURE_RELIC":
        return "TREASURE_RELIC"
    if len(parts)>2 and parts[1] in ("REWARD_ITEM","REST_OPTION","SHOP_ENTRY"):
        return parts[2]
    return parts[0]


def resource(f,q,bind,choices,group):
    seat=q.seat
    me,other=f.table(T.SEATS)[[seat,1-seat]]
    own=[int(r[R.RELIC_ID]) for r in f.table(T.RELICS) if r[R.SEAT]==seat and r[R.ZONE]==ItemZone.OWNED]
    pots=[int(r[P.POTION_ID]) for r in f.table(T.POTIONS) if r[P.SEAT]==seat and r[P.ZONE]==ItemZone.OWNED]
    own=sorted(own)+[512+k for k in sorted(pots)]
    require(all(1<i<1024 for i in own),"owned inventory")
    h0=int(me[S.HP])/max(1,int(me[S.MAX_HP]))
    h1=int(other[S.HP])/max(1,int(other[S.MAX_HP]))
    gold=int(me[S.GOLD])
    x=np.zeros((len(bind),RES),np.float32)
    x[:,21:33]=(h0,h1,1-h0,1-h1,me[S.HP]/70,other[S.HP]/70,gold/180,len(own)/10,
                  len(pots)/3,me[S.DECK_COUNT]/20,f.gvals[G.ACT_INDEX]/2,f.gvals[G.ACT_FLOOR]/16)
    x[:,33+group]=1.
    x[:,37:40]=np.tanh(q.hist[:,:3])
    for i,(tag,j) in enumerate(zip(choices,bind,strict=True)):
        k=act_name(tag)
        x[i,ACTIONS.index(k) if k in ACTIONS else len(ACTIONS)-1]=1.
        row=q.view.nums[-len(bind)+i]
        x[i,40:55]=row[:15]
        x[i,55:65]=row[16:26]
        a=f.actions[j]
        if a[A.SRC_TABLE]==T.OPTIONS:
            opt=f.table(T.OPTIONS)[int(a[A.SRC_ROW])]
            require(opt[O.SEAT]==seat,"other menu")
            price=max(0,int(opt[O.PRICE]))
            x[i,65:68]=(price/180,price/max(1,gold),(gold-price)/180)
        x[i,68:72]=(h0*(k=="HEAL"),h1*(k=="MEND"),h0*(k=="SMITH"),gold/200*(k=="PROCEED"))
    return x,np.asarray(own,np.int32)


def project0(f,q,bind,choices,vocab):
    fields=(q.view,q.stage,q.seat,q.kind,q.family,q.active,q.hist)
    if q.stage==0:
        ext=combat(f,q,bind)
        require(np.isfinite(ext).all(),"invalid combat feature")
        return Query(*fields,extra=ext)
    k=Kind(q.kind).name
    if k in ECON:
        g=ECON.index(k)
        x,own=resource(f,q,bind,choices,g)
        require(np.isfinite(x).all(),"invalid resource feature")
        return Query(*fields,extra=x,group=g,own=own)
    return Query(*fields)
