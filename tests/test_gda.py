"""Pruebas de GDA y su ablación (rol C).

Usan tensores sintéticos: no necesitan los datos reales ni GPU.
Se ejecutan desde la raíz del repositorio con  python -m pytest tests -q
"""
import pytest
import torch

from src.methods import gda
from src.models import build_model, set_phase2
from src.train import _fit, device, make_cfg


@pytest.mark.parametrize("variant", ["gda_a", "gda_b", "gda_c"])
@pytest.mark.parametrize("train_from", ["G", "layer4"])
def test_gda_entrena_extractor_y_no_la_cabeza(variant, train_from):
    """Unos pasos de cada variante de GDA cambian G y F, no la cabeza congelada ni las capas que
    no tocan según train_from; el discriminador solo cambia en gda_c, que es la que lo usa."""
    torch.manual_seed(0)
    model = build_model(gf=True, pretrained=False).to(device())   # _fit manda los lotes a la GPU si hay
    set_phase2(model, train_from)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = make_cfg({"num_workers": 0, "log_every": 100, "amp": False})
    modules = {k: m.to(device()) for k, m in gda.setup(model, cfg).items()}
    disc_before = {k: v.clone() for k, v in modules["disc"].state_dict().items()}
    src = iter([(torch.randn(8, 3, 64, 64), torch.tensor([0, 1] * 4))] * 2)
    tgt = iter([torch.randn(8, 3, 64, 64)] * 2)
    log = _fit(model, gda.step, variant, src, tgt, 2, 0.1, cfg, modules)
    after = model.state_dict()
    assert torch.equal(before["head.weight"], after["head.weight"])
    assert not torch.equal(before["G.0.weight"], after["G.0.weight"])
    l4 = "backbone.layer4.0.conv1.weight"
    assert torch.equal(before[l4], after[l4]) == (train_from == "G")
    disc_changed = any(not torch.equal(disc_before[k], v)
                       for k, v in modules["disc"].state_dict().items())
    assert disc_changed == (variant == "gda_c")
    # El registro muestra cada pérdida por separado (criterio de F18 y F19)
    expected = {"gda_a": {"Lc", "Ld"}, "gda_b": {"Lc", "Ld", "Llr"},
                "gda_c": {"Lc", "Ld", "Llr", "Ldisc", "Lw_on"}}[variant]
    assert expected <= set(log[-1])
    assert all(torch.isfinite(torch.tensor(v)) for k, v in log[-1].items() if k != "iter")
