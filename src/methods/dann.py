"""DANN: entropía cruzada en la fuente + discriminador de dominio con inversión de gradiente (rol B).

Fase 2: la cabeza está congelada; se entrenan G y F (o también layer4) y el discriminador.
El discriminador mira la salida de F (model.embed) e intenta adivinar si cada imagen es de
GLEAM o de GAMMA; la capa de inversión de gradiente hace que G y F aprendan lo contrario, es
decir, características con las que no se distingue el dominio.

    L = Lc + dann_weight * L_dom,   con la inversión multiplicada por rampa(p) (Ganin et al., 2016)

GLEAM y GAMMA pasan por la red en un único lote, como en CORAL.
"""
import torch
import torch.nn.functional as F

from ..losses import DomainDiscriminator, domain_loss, grad_reverse, ramp
from ..models import F_DIM


def setup(model, cfg):
    """Módulos propios del método: el discriminador de dominio sobre la salida de F."""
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
