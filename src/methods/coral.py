"""Deep CORAL: entropía cruzada en la fuente + alineación de covarianzas (rol B).

Fase 2: la cabeza está congelada; se entrenan G y F (o también layer4). Las covarianzas se
alinean en la salida de F (model.embed), que es lo que recibe la cabeza.

    L = Lc + coral_weight * rampa(p) * L_CORAL

GLEAM y GAMMA pasan por la red en un único lote (concatenados). Con train_from="layer4", las
BatchNorm de layer4 se normalizan así con una mezcla de los dos dominios, igual en todos los
métodos, y no con las estadísticas de cada dominio por separado (eso sería otra forma de adaptar).
"""
import torch
import torch.nn.functional as F

from ..losses import coral_loss, ramp


def step(model, batch_src, batch_tgt, p, cfg):
    x_s, y_s = batch_src
    n = len(x_s)
    e = model.embed(model.features(torch.cat([x_s, batch_tgt])))
    e_s, e_t = e[:n], e[n:]
    lc = F.cross_entropy(model.head(e_s), y_s)
    lcoral = coral_loss(e_s.float(), e_t.float())      # en float32: covarianzas estables con AMP
    loss = lc + cfg["coral_weight"] * ramp(p) * lcoral
    return loss, {"Lc": lc.item(), "Lcoral": lcoral.item()}
