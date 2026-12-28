"""Offline intervention on a held local frame. No STEP, alternative trajectory or mask adjustment."""
from qa0 import clone,again
from visible import (T,W,E,CreatureKind,BASIC,vocab_tables,require,np)


def without_enemy_thorns(f,q,vocab):
    require(q.stage==0,"noncombat QA input")
    g=clone(f)
    table=g.table(T.POWERS)
    thorn=next(k for k,v in vocab_tables()[0].items() if v==0)
    enemies={i for i,x in enumerate(g.table(T.CREATURES))
             if x[E.KIND]==CreatureKind.ENEMY and x[E.ALIVE]}
    remove=[i for i,w in enumerate(table) if w[W.POWER_ID]==thorn and
             int(w[W.OWNER_ROW]) in enemies and int(w[W.VISIBLE_MASK])&(1<<q.seat)]
    require(remove,"no enemy thorns in frame")
    g.tables[T.POWERS]=np.delete(table,remove,axis=0)
    x=again(g,q.seat,q,vocab)
    require(np.array_equal(f.actions,g.actions) and x.view.n==q.view.n and
            all(np.array_equal(getattr(q.view,k),getattr(x.view,k)) for k in ("cats","nums","public")) and
            np.array_equal(q.extra[:,:BASIC],x.extra[:,:BASIC]) and
            not np.array_equal(q.extra,x.extra) and not np.any(x.extra[:,BASIC]),
            "non-thorn input changed or intervention unsupported")
    return x
