import torch
import torch.nn.functional as F

from ..losses import coral_loss, ramp


def step(model, batch_src, batch_tgt, p, cfg):
    x_s, y_s = batch_src
    n = len(x_s)
    e = model.embed(model.features(torch.cat([x_s, batch_tgt])))
    e_s, e_t = e[:n], e[n:]
    lc = F.cross_entropy(model.head(e_s), y_s)
    lcoral = coral_loss(e_s.float(), e_t.float())
    loss = lc + cfg["coral_weight"] * ramp(p) * lcoral
    return loss, {"Lc": lc.item(), "Lcoral": lcoral.item()}
