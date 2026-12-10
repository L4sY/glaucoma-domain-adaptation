import torch
import torch.nn.functional as F

from ..losses import (DomainDiscriminator, domain_loss, ld_loss, low_rank_loss, ramp,
                      source_weights, weighted_ce)
from ..models import F_DIM


def setup(model, cfg):
    return {"disc": DomainDiscriminator(in_dim=F_DIM)}


def step(model, batch_src, batch_tgt, p, cfg):
    variant = cfg["method"]
    x_s, y_s = batch_src
    n = len(x_s)
    e = model.embed(model.features(torch.cat([x_s, batch_tgt])))
    e_s, e_t = e[:n], e[n:]
    logits_s = model.head(e_s)
    logits_t = model.head(e_t)

    lc = F.cross_entropy(logits_s, y_s)
    ld = ld_loss(F.softmax(logits_t.float(), dim=1))
    a = ramp(p)
    loss = lc + cfg["ld_weight"] * a * ld
    parts = {"Lc": lc.item(), "Ld": ld.item(), "alpha": a}

    if variant in ("gda_b", "gda_c"):
        llr = low_rank_loss(e_s.float(), e_t.float(), cfg["llr_lambda"])
        loss = loss + cfg["llr_weight"] * a * llr
        parts["Llr"] = llr.item()

    if variant == "gda_c":
        disc = cfg["modules"]["disc"]
        ldisc = domain_loss(disc, e_s.detach().float(), e_t.detach().float())
        loss = loss + ldisc
        parts["Ldisc"] = ldisc.item()
        active = parts["Llr"] > cfg["lw_threshold"]
        if active:
            w = source_weights(e_s.detach().float(), disc)
            loss = loss + weighted_ce(logits_s, y_s, w)
        parts["Lw_on"] = float(active)

    return loss, parts
