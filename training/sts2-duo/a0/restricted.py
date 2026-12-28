"""A reward ablation in score space. Never inspect future rewards or override the selected action."""
from agent0 import Resources,torch,require,fingerprint
from visible import ECON,ACTIONS


def restrict_logits(z,base,x,mask):
    reward=(x[:,:,33+ECON.index("REWARD")]>0)&mask
    learnt=((x[:,:,ACTIONS.index("Gold")]>0)|(x[:,:,ACTIONS.index("Relic")]>0))&reward
    inactive=reward & ~learnt
    # Always invariant to any action-independent shift of the correction on a mixed screen.
    offset=((z-base)*inactive).sum(1,keepdim=True)/inactive.sum(1,keepdim=True).clamp_min(1)
    result=torch.where(learnt,z-offset,torch.where(inactive,base,z))
    return result.masked_fill(~mask,-1.e9)


class Restricted(Resources):
    def forward(self,ids,x,own,base,mask):
        z=super().forward(ids,x,own,base,mask)
        return restrict_logits(z,base,x,mask)


def restrict(net):
    with torch.random.fork_rng(devices=[]):
        branch=Restricted()
    branch.load_state_dict(net.econ.state_dict())
    require(fingerprint(branch)==fingerprint(net.econ),"weights moved")
    net.econ=branch.eval().requires_grad_(False)
    return net
