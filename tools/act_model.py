"""Seat-local candidate features and frozen/learnable shared combat residuals.

No raw frame, action binding, training history, seed or other seat's cards reach the scorer.
"""
from act_base import require
from stock_actor import torch, nn, np, Kind, Verb, fingerprint
from visible import BASIC, PD, POWER_NAMES
from tokens import FOE

CAP = 9.
SCALE = 1.35
NAMES = (
    "play attack skill power block_tag damage block poison weak draw multi area xcost "
    "cost free upgraded repeat last_energy no_energy no_spare low_hp early late "
    "gain_per_cost hits_per_cost poison_per_cost efficient_block "
    "block_under_attack block_need block_coverage excess_block damage_need damage_high_threat "
    "draw_surplus draw_empty draw_no_energy draw_free block_low_hp attack_low_hp "
    "attack_exposed skill_exposed attack_covered skill_covered poison_enemy_hp poison_weak "
    "weak_threat weak_hits weak_again weak_empty attack_multi area_multi damage_area "
    "target hp wounded focus smaller smallest plated exposed intent threatening hit_count "
    "ratio overflow within_printed close_printed focus_intent finish_intent "
    "thorns thorns_exposed thorns_low vulnerable weak_target poison_target frail_target "
    "strength_target intangible artifact buffer ritual player_strength player_weak player_frail "
    "player_dex player_vigor player_double player_noblock upgraded_damage upgraded_block "
    "ally_low ally_down attack_ally_down attack_ally_ready draw_ally_down power_early "
    "power_late attack_fast block_rounds block_empty attack_spare block_spare"
).split()
WIDTH = len(NAMES)


def inputs(q):
    """Return features in local legal order. Non-card scores get a zero increment."""
    v,n = q.view,q.view.n
    if q.stage or q.kind!=Kind.COMBAT or n<2:
        return None
    ids = v.cats[-n:]
    play = ids[:,1]==Verb.PLAY_CARD
    if not play.any():
        return None
    e = q.extra[-n:]
    y = v.nums[-n:]
    card = np.where(play,ids[:,2],0).astype(np.int64)
    require((card[play]>=2).all() and (card<1024).all(),"card source changed")
    tag,skill,power,block,damage,guard,poison,weak,draw,hits,area,x = e[:,:12].T
    hp,_,_,_,gap,energy,foes,hand,turn,_ = e[0,12:22]
    energy = max(0.,float(energy*3))
    gap = max(0.,float(gap*12))
    cost = np.maximum(y[:,0]*4,0.)
    upgraded = y[:,1]*2
    free = (cost<.01).astype(np.float32)
    after = energy-cost
    need = min(gap/8,1.5)
    high = min(gap/16,1.5)
    many = max(0.,foes*4-1)
    players = v.public
    ally = players[8]/max(.01,players[9])
    lost = float(players[7]<.5)
    threat = (gap>.01)
    early = 1/(1+turn)
    attack = damage*np.maximum(1.,hits*3)
    targets = (ids[:,4]==3).astype(np.float32)
    shield = np.maximum(0.,y[:,10]*30)
    life = np.maximum(0.,y[:,8]*60)
    maximum = np.maximum(0.,y[:,9]*60)
    value = life+shield
    foe_rows = v.nums[v.cats[:,0]==FOE]
    costs = np.maximum(foe_rows[:,8]*60,0.)+np.maximum(foe_rows[:,10]*30,0.)
    least = costs.min() if len(costs) else 0.
    focus = targets*(1.-life/np.maximum(1.,maximum))
    small = targets/(1+value/30)
    lowest = targets*(value<least+.25)
    intent = np.maximum(0.,y[:,14]*30)*targets
    hit_count = np.maximum(0.,y[:,15])*targets
    shown = attack*10
    ratio = shown/(value+1)
    bound = targets*(shown>0)*(shown+.01>=value)
    close = targets*(shown>0)*np.exp(-np.abs(value-shown)/5)
    covered = np.minimum(np.maximum(guard,0.),gap/8)
    surplus = np.maximum(guard-covered,0.)
    per = 1./np.maximum(.5,cost)
    def state(name,mine=False):
        return e[:,BASIC+PD*int(mine)+POWER_NAMES.index(name)]
    thorns = e[:,-3]
    low = max(0.,1.-hp)
    cols = (
        play,tag,skill,power,block,damage,guard,poison,weak,draw,hits,area,x,
        cost,free,upgraded,y[:,5],np.abs(after)<.1,after<.1,after<1.1,play*low,play*early,play*turn,
        attack*per,hits*per,poison*per,covered*per,
        block*threat,block*need,covered,surplus,attack*need,attack*high,
        draw*np.maximum(0.,after),draw*(1.-hand),draw*(after<.1),draw*free,covered*low,attack*low,
        tag*threat,skill*threat,tag*(not threat),skill*(not threat),poison*value/100,poison*weak,
        weak*intent/12,weak*hit_count,weak*state("WEAK"),weak*(intent==0),tag*many,area*many,attack*area*many,
        targets,targets*life/60,targets*life/(1+maximum),focus,small,lowest,targets*shield/10,
        targets*(shield==0),intent/12,targets*(intent>0),hit_count,
        targets*np.minimum(ratio,2),targets*np.maximum(shown-value,0.)/10,bound,close,focus*intent/12,bound*intent/12,
        thorns,e[:,-2],e[:,-1],tag*state("VULNERABLE"),tag*state("WEAK"),targets*state("POISON"),
        targets*state("FRAIL"),targets*state("STRENGTH"),tag*state("INTANGIBLE"),targets*state("ARTIFACT"),
        tag*state("BUFFER"),targets*state("RITUAL"),tag*state("STRENGTH",True),tag*state("WEAK",True),
        block*state("FRAIL",True),block*state("DEXTERITY",True),tag*state("VIGOR",True),
        tag*state("DOUBLE_DAMAGE",True),block*state("NO_BLOCK",True),upgraded*attack,upgraded*guard,
        play*(1.-ally),play*lost,tag*lost,tag*players[13],draw*lost,power*early,power*turn,
        tag*early,block*turn,block*(gap<.01),tag*np.maximum(0.,after),block*np.maximum(0.,after))
    feats = np.column_stack(cols).astype(np.float32)
    feats[~play] = 0.
    np.clip(feats,-3.,3.,out=feats)
    require(feats.shape==(n,WIDTH) and np.isfinite(feats).all(),"bad candidate matrix")
    return card,feats


class CombatDelta(nn.Module):
    def __init__(self):
        super().__init__()
        self.card = nn.Parameter(torch.zeros(1024))
        self.weights = nn.Parameter(torch.zeros(WIDTH))

    def forward(self,ids,x):
        raw = self.card[ids]+(x*self.weights).sum(-1)
        return (ids>1)*CAP*torch.tanh(raw/CAP)

    def pack(self):
        return dict(model=fingerprint(self),card=self.card.detach().tolist(),weights=self.weights.detach().tolist())

    @classmethod
    def unpack(cls,record):
        m = cls()
        require(set(record)=={"model","card","weights"} and record["card"][:2]==[0.,0.],"bad combat residual")
        with torch.no_grad():
            for k,w in m.named_parameters():
                p = torch.tensor(record[k],dtype=torch.float32)
                require(p.shape==w.shape and torch.isfinite(p).all() and float(p.abs().max())<100,"unsafe weights")
                w.copy_(p)
        require(m.pack()==record,"combat fingerprint")
        return m.eval().requires_grad_(False)

    @torch.no_grad()
    def scores(self,base,part):
        ids,x = part
        delta = self(torch.from_numpy(ids),torch.from_numpy(x)).numpy()
        return np.asarray(base+SCALE*delta,dtype=np.float32)
