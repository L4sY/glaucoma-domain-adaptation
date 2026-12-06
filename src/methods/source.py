"""Cota inferior (source) y oráculo (oracle): solo entropía cruzada (rol B).

Se usa en la fase 1 (GLEAM) y en el oráculo (GAMMA con etiquetas). No hay imágenes objetivo.
"""
import torch.nn.functional as F


def step(model, batch_src, batch_tgt, p, cfg):
    """Lc: entropía cruzada en el lote etiquetado. batch_tgt no se usa (es None)."""
    x_s, y_s = batch_src
    loss = F.cross_entropy(model(x_s), y_s)
    return loss, {"Lc": loss.item()}
