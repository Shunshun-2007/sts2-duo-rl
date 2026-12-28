"""Strict post-battle menu projection. Bindings and the audit log stay in the adapter."""
from boot import DIST, load, require
from functools import lru_cache
from math import tanh
import numpy as np
from tokens import (View, STATE, ACTION, NUM, DIMS, PUBLIC, SEAT_SCALE)
from spire.schema import (ActionCol as A, CardCol as C, CreatureCol as E, CreatureKind,
    G, Kind, MapNodeCol as M, OptionCol as O, OptionKind as OK, PotionCol as P,
    RelicCol as R, SeatCol as S, Table as T, Zone, ItemZone, Verb, CellCol)

DECK = 5
MENU_FLAG = 31
MAP_TYPES = ("<PAD>","<UNK>","Unassigned","Unknown","Shop","Treasure",
             "RestSite","Monster","Elite","Boss","Ancient")
OPTIONS = {OK.EVENT_OPTION:"event_option_key", OK.REST_OPTION:"rest_option",
           OK.REWARD_ITEM:"enum:RewardType", OK.SHOP_ENTRY:"shop_section",
           OK.CARD_REWARD_ALT:"card_reward_alt"}
@lru_cache(maxsize=1)
def card_meta():
    # Only printed characteristics of the *identified, visible* card.
    ary = {}
    for key, rows in load(DIST/"vocab/catalog.json")["categories"]["card"].items():
        for o in rows:
            ary[int(key),int(o["level"])] = (
                *(float(o["type"]==k) for k in ("Attack","Skill","Power")),
                *(float(o["rarity"]==k) for k in ("Common","Uncommon","Rare")),
                float(o["costs_x"]),float(o["gains_block"]))
    return ary


def map_branches(f):
    # Sets of distinct visible immediate / second-hop children; unknown stays unknown.
    nodes = f.table(T.MAP_NODES)
    graph = [[] for _ in nodes]
    for a,b in f.table(T.MAP_EDGES):
        require(0<=a<len(nodes) and 0<=b<len(nodes),"invalid map edge")
        graph[int(a)].append(int(b))
    return nodes,graph


def node_features(nodes, graph, row, seat, num):
    node = nodes[row]
    k, flags = int(node[M.POINT_TYPE]),int(node[M.FLAGS])
    require(2<=k<len(MAP_TYPES),"unmapped visible node")
    num[:5] = (node[M.ROW]/16, node[M.COL]/7, (flags>>(4+seat))&1,
               (flags>>(5-seat))&1, len(graph[row])/3)
    num[5+k-2]=1.
    reach = set(graph[row])
    for offset in (14,23):
        for child in reach:
            typ = int(nodes[child,M.POINT_TYPE])
            require(2<=typ<len(MAP_TYPES),"unknown map point type")
            num[offset+typ-2]+=1/4
        reach={j for i in reach for j in graph[i]}
    # No RESOLVED_ROOM, map RNG, or unrevealed encounters.


def project_menu(f, seat, mend):
    require(f.is_obs and f.n_seats==2 and seat in (0,1) and f.gvals[G.ACTING_SEAT]==seat
            and not f.elided and f.hdraw is None and not f.overflow
            and f.gvals[G.IN_COMBAT]==0 and f.kind not in (Kind.COMBAT,Kind.TERMINAL),
            "not a local menu")
    g, s, cards = f.gvals, f.table(T.SEATS), f.table(T.CARDS)
    require(tuple(s[:,S.SEAT])==(0,1),"noncanonical seats")
    picks = tuple(i for i,a in enumerate(f.actions) if int(a[A.SEAT])==seat)
    require(len(picks)>0 and len(picks)==len(f.actions),"mixed menu owners")
    deck = [x for x in cards if x[C.SEAT]==seat and x[C.ZONE]==Zone.DECK]
    # No raw deck position, transport order, or other seat's deck multiplicity.
    deck.sort(key=lambda x:tuple(int(x[k]) for k in (
        C.CARD_ID,C.UPGRADE_LEVEL,C.ENERGY_COST,C.ENCHANT_ID,C.ENCHANT_AMOUNT,C.COUNT)))
    L = 1+len(deck)+len(picks)
    cat,num=np.zeros((L,len(DIMS)),np.int32),np.zeros((L,NUM),np.float32)
    public=np.zeros(PUBLIC,np.float32)
    public[:14]=[float(s[j,k])/div for j in (seat,1-seat) for k,div in SEAT_SCALE]
    public[15:17]=(g[G.TOTAL_FLOOR]/10,-1.)  # public phase marker; no private screen details
    cat[0,0]=STATE
    num[0,:14]=public[:14]
    num[0,14:19]=(g[G.TOTAL_FLOOR]/10,s[seat,S.GOLD]/200,s[seat,S.DECK_COUNT]/20,
                  s[seat,S.POTION_SLOTS]/5, f.kind/16)
    if f.kind==Kind.CARD_SELECT:
        num[0,19:25]=(g[G.KIND_SUB]/16,g[G.SEL_MIN]/5,g[G.SEL_MAX]/5,
                      g[G.SEL_COUNT]/5,g[G.SEL_FLAGS]/64,g[G.PROMPT_KEY]/128)
    elif f.kind==Kind.EVENT:
        num[0,19:21]=(g[G.EVENT_ID]/128,g[G.EVENT_PAGE_KEY]/300)
    num[0,25:31]=[float(f.kind==k) for k in (
        Kind.REWARD,Kind.CARD_REWARD,Kind.MAP,Kind.EVENT,Kind.SHOP,Kind.CARD_SELECT)]
    num[0,MENU_FLAG]=1.
    meta=card_meta()

    def card(i,x,owned=False):
        z = int(x[C.ZONE])
        require(x[C.SEAT]==seat and (z==Zone.DECK if owned else z in (Zone.CHOICE,Zone.OFFER)),
                "unexpected card visibility")
        cid,lv=int(x[C.CARD_ID]),int(x[C.UPGRADE_LEVEL])
        require(1<cid<1024,"unexpected card id")
        cat[i,2]=cid
        num[i,:7]=(x[C.ENERGY_COST]/4,lv/2,0. if owned else x[C.POS]/12,
                   x[C.COUNT]/5,z==Zone.CHOICE,x[C.SEL_COUNT]/5,x[C.ENCHANT_ID]/64)
        num[i,7:15]=meta.get((cid,lv),meta.get((cid,0),(0.,)*8))

    def item(i,table,x,ref):
        if table==T.CARDS:
            card(i,x)
        elif table==T.POTIONS:
            require(x[P.SEAT]==seat and 1<x[P.POTION_ID]<512 and
                    x[P.ZONE]==(ItemZone.OFFER if ref else ItemZone.OWNED),"invisible potion")
            cat[i,2]=1024+int(x[P.POTION_ID])
            num[i,15]=x[P.SLOT]/6
        elif table==T.RELICS:
            require(ref and x[R.ZONE]==ItemZone.OFFER and 1<x[R.RELIC_ID]<512
                    and (x[R.SEAT]==seat or f.kind==Kind.TREASURE),"invisible relic")
            cat[i,3]=512+int(x[R.RELIC_ID])
        else:
            raise RuntimeError(f"unreviewed menu item {table}")

    def target(i,r):
        creatures=f.table(T.CREATURES)
        require(0<=r<len(creatures),"unresolved target")
        x=creatures[r]
        cat[i,4]=3 if x[E.KIND]==CreatureKind.ENEMY else 1 if x[E.SEAT]==seat else 2
        num[i,28:31]=(x[E.HP]/75,x[E.MAX_HP]/75,x[E.ALIVE])

    for i,x in enumerate(deck,1):
        cat[i,0]=DECK
        card(i,x,True)
    graph=map_branches(f) if f.kind==Kind.MAP else None
    for i,j in enumerate(picks,1+len(deck)):
        a=f.actions[j]
        verb=Verb(int(a[A.VERB]))
        require(verb not in (Verb.UNDO_END_TURN,Verb.INVALID),"disabled action")
        cat[i,:2]=ACTION,verb
        table,row=int(a[A.SRC_TABLE]),int(a[A.SRC_ROW])
        if table<0:
            require(table==row==-1,"partial binding")
        else:
            tab=f.table(table)
            require(0<=row<len(tab),"bad menu source")
            x=tab[row]
            if table==T.MAP_NODES:
                require(verb==Verb.TRAVEL and graph is not None,"wrong map prompt")
                node_features(*graph,row,seat,num[i])
                cat[i,3]=1+int(x[M.POINT_TYPE])
            elif table==T.OPTIONS:
                require(x[O.SEAT]==seat and 0<=x[O.KEY_ID]<512,"option outside own prompt")
                k,key,flags=OK(int(x[O.KIND])),int(x[O.KEY_ID]),int(x[O.FLAGS])
                cat[i,3]=key
                num[i,16:26]=(k/8,x[O.POS]/12,tanh(x[O.PRICE]/100),tanh(x[O.AMOUNT]/60),
                              bool(flags&2),bool(flags&4),bool(flags&32),bool(flags&64),
                              (flags>>(7+seat))&1,(flags>>(8-seat))&1)
                if k==OK.REST_OPTION and key==mend:
                    require(int(a[A.AUX])==1-seat,"wrong MEND target")
                    cat[i,4]=2
                rt,rr=int(x[O.REF_TABLE]),int(x[O.REF_ROW])
                if rt>=0:
                    require(0<=rr<len(f.table(rt)),"missing menu item")
                    item(i,rt,f.table(rt)[rr],True)
                else:
                    require(rt==rr==-1,"partial option ref")
            elif table==T.CELLS:
                num[i,:2]=(x[CellCol.X]/16,x[CellCol.Y]/16)
            elif table==T.CREATURES:
                target(i,row)
            else:
                item(i,table,x,False)
        if a[A.TGT_ROW]!=-1:
            target(i,int(a[A.TGT_ROW]))
    require((cat>=0).all() and (cat<DIMS).all() and np.isfinite(num).all(),"menu token bounds")
    return View(cat,num,public,len(picks)),picks


def describe(f,seat,bind,selected,vocab):
    """Visible semantic audit for accepted macro choices, never supplied to the model."""
    alternatives=[]
    for j in bind:
        a=f.actions[j]
        verb=Verb(int(a[A.VERB]))
        t,r=int(a[A.SRC_TABLE]),int(a[A.SRC_ROW])
        tag=verb.name
        if t>=0:
            x=f.table(t)[r]
            if t==T.MAP_NODES:
                tag+=f"/{MAP_TYPES[int(x[M.POINT_TYPE])]}/{x[M.ROW]},{x[M.COL]}"
            elif t==T.OPTIONS:
                kind=OK(int(x[O.KIND]))
                cat=OPTIONS.get(kind)
                tag+="/"+kind.name+"/"+(vocab.name(cat,int(x[O.KEY_ID])) if cat else str(x[O.POS]))
            elif t==T.CARDS:
                tag+="/"+vocab.name("card",int(x[C.CARD_ID]))+"+"+str(x[C.UPGRADE_LEVEL])
            elif t==T.POTIONS:
                tag+="/"+vocab.name("potion",int(x[P.POTION_ID]))
        alternatives.append(tag)
    return dict(seat=seat,kind=Kind(f.kind).name,floor=int(f.gvals[G.TOTAL_FLOOR]),
                choices=alternatives,selected=selected)
