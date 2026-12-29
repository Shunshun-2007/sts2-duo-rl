"""One parent call per seat decision, with independent frozen potion and offer residuals."""
from act_base import (ARMS, PARENT, PICK, STOCK, STOCK_FILE, load, require, digest, card_state)
from stock_actor import Policy, decode, perceive, torch, np
from stock_cli import actor, prior, runtime, design as local_design, fingerprint, sealed
from pick_model import factors, Delta


class Fused:
    perceive = staticmethod(perceive)

    def __init__(self,parent,lock):
        runtime()
        d, _ = local_design(parent)
        require(digest(d)==lock["design"]["stock_digest"],"changed host, build or parent")
        self.models = lock["design"]["models"]
        self.base = actor(parent,d,prior())
        self.stock = Policy(self.base,decode(load(STOCK_FILE)["final"]["actor"]))
        self.cards = Delta.load(card_state()).requires_grad_(False)
        self.arm = "merged"
        self.fixed()

    @property
    def calls(self):
        return self.base.calls

    def fixed(self):
        require(self.models=={PARENT:fingerprint(self.base.net),STOCK:fingerprint(self.stock.adapter),
                              PICK:fingerprint(self.cards)},"policy weights changed")
        sealed(self.base.old)

    @torch.no_grad()
    def one(self,q):
        require(self.arm in ARMS,"unknown composition")
        pi = self.stock if self.arm in ("potion","merged") else self.base
        z = pi([q])[0]
        info = factors(q) if self.arm in ("card","merged") else None
        if info is not None:
            require(getattr(q,"factors",None) is None,"overlapping adjustment scopes")
            z = z+self.cards(*(torch.from_numpy(x) for x in info)).numpy()
        require(z.shape==(q.view.n,) and np.isfinite(z).all(),"bad local scores")
        return z

    def __call__(self,qs):
        return [self.one(q) for q in qs]
