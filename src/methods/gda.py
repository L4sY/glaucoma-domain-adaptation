"""GDA (Madadi et al., 2024) y sus variantes de ablación (rol C).

gda_a: Lc + Ld
gda_b: Lc + Ld + Llr
gda_c: Lc + Ld + Llr + ponderación de la fuente (Lwc)

Fase 2: la cabeza está congelada; se entrenan G y F (o también layer4), como en CORAL y DANN.
Todas las pérdidas se calculan sobre la salida de F (model.embed), que es lo que recibe la cabeza,
y GLEAM y GAMMA pasan por la red en un único lote (concatenados).

    L = Lc + [Lwc] + llr_weight * rampa(p) * Llr + ld_weight * rampa(p) * Ld      (Sección 5.1.2)

- Ld (ecuación 2): aleja de la sobreconfianza las predicciones en GAMMA.
- Llr (ecuaciones 3-11): bajo rango entre las features de GLEAM y de GAMMA (losses.low_rank_loss).
- Lwc (ecuaciones 12-13): entropía cruzada de GLEAM ponderada por imagen; pesa más una imagen de
  GLEAM que el discriminador confunde con GAMMA. Como en el artículo, solo se suma cuando Llr
  supera un umbral (lw_threshold), es decir, mientras los dominios aún no están alineados.

Decisiones propias (el artículo no las especifica):
- El discriminador de la ponderación es el mismo que en DANN (losses.DomainDiscriminator) y se
  entrena con las features con .detach(): aprende a distinguir los dominios, pero no modifica la
  red. Solo lo usa gda_c; se crea siempre en setup() porque setup() no recibe el nombre del método.
- Se aplica la misma rampa a Ld y Llr que a las pérdidas de CORAL y DANN.
"""
import torch
import torch.nn.functional as F

from ..losses import (DomainDiscriminator, domain_loss, ld_loss, low_rank_loss, ramp,
                      source_weights, weighted_ce)
from ..models import F_DIM


def setup(model, cfg):
    """Discriminador de dominio para la ponderación de la fuente (solo lo entrena gda_c)."""
    return {"disc": DomainDiscriminator(in_dim=F_DIM)}


def step(model, batch_src, batch_tgt, p, cfg):
    variant = cfg["method"]                      # "gda_a", "gda_b" o "gda_c"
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
        llr = low_rank_loss(e_s.float(), e_t.float(), cfg["llr_lambda"])   # float32: SVD estable
        loss = loss + cfg["llr_weight"] * a * llr
        parts["Llr"] = llr.item()

    if variant == "gda_c":
        disc = cfg["modules"]["disc"]
        ldisc = domain_loss(disc, e_s.detach().float(), e_t.detach().float())
        loss = loss + ldisc                      # solo entrena el discriminador (features sin gradiente)
        parts["Ldisc"] = ldisc.item()
        active = parts["Llr"] > cfg["lw_threshold"]
        if active:
            w = source_weights(e_s.detach().float(), disc)
            loss = loss + weighted_ce(logits_s, y_s, w)
        parts["Lw_on"] = float(active)

    return loss, parts
