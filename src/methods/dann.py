import torch
import torch.nn.functional as F

from ..losses import DomainDiscriminator, domain_loss, grad_reverse, ramp
from ..models import F_DIM


def setup(model, cfg):
    return {"disc": DomainDiscriminator(in_dim=F_DIM)}


def step(model, batch_src, batch_tgt, p, cfg):
    x_s, y_s = batch_src
    n = len(x_s)
    e = model.embed(model.features(torch.cat([x_s, batch_tgt])))
    e_s, e_t = e[:n], e[n:]
    lc = F.cross_entropy(model.head(e_s), y_s)
    alpha = ramp(p)
    ldom = domain_loss(cfg["modules"]["disc"], grad_reverse(e_s, alpha), grad_reverse(e_t, alpha))
    loss = lc + cfg["dann_weight"] * ldom
    return loss, {"Lc": lc.item(), "Ldom": ldom.item(), "alpha": alpha}
