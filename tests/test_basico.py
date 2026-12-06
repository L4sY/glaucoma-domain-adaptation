"""Pruebas de las piezas que no necesitan datos (F07, F09, F11, F12).

Ejecutar desde la raíz del repositorio:  python -m pytest tests -q
Usan pesos aleatorios (pretrained=False) para no depender de internet.
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.evaluate import binary_metrics, recovered_fraction
from src.losses import (DomainDiscriminator, coral_loss, domain_loss, grad_reverse, ld_loss,
                        low_rank_loss, ramp, solve_low_rank, source_weights)
from src.models import build_model, freeze_bn
import torch.nn.functional as F

torch.manual_seed(0)


def test_modelo_congelado_y_formas():                      # F07
    m = build_model(gf=True, pretrained=False)
    entrenables = {n.split(".")[1] if n.startswith("backbone") else n.split(".")[0]
                   for n, p in m.named_parameters() if p.requires_grad}
    assert entrenables == {"layer4", "G", "F", "head"}
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    assert m(x).shape == (2, 2) and m.features(x).shape == (2, 2048)


def test_freeze_bn_no_actualiza_estadisticas():           # F07
    m = build_model(pretrained=False)
    m.train(); freeze_bn(m)
    antes = m.backbone.layer3[0].bn1.running_mean.clone()
    m(torch.randn(4, 3, 224, 224))
    assert torch.equal(antes, m.backbone.layer3[0].bn1.running_mean)


def test_metricas_coinciden_con_sklearn():                # F09
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.3 * y + 0.7 * rng.random(200), 0, 1)
    r = binary_metrics(y, p)
    assert np.isclose(r["auc"], roc_auc_score(y, p))
    tn, fp, fn, tp = r["cm"].ravel()
    assert np.isclose(r["sens"], tp / (tp + fn)) and np.isclose(r["spec"], tn / (tn + fp))
    assert recovered_fraction(0.75, 0.6, 0.9) == 0.5


def test_rampa():                                          # F12
    assert ramp(0) == 0 and abs(ramp(1) - 1) < 1e-3


def test_coral_y_ld():                                     # F12
    a = torch.randn(32, 64)
    assert coral_loss(a, a.clone()) == 0
    assert ld_loss(torch.full((4, 2), 0.5)) == 0


def test_bajo_rango():                                     # F12
    base = torch.randn(32, 256)
    parecidas = torch.rand(32, 32).softmax(1) @ base + 0.01 * torch.randn(32, 256)
    assert low_rank_loss(base, parecidas, 0.1) < low_rank_loss(base, torch.randn(32, 256), 0.1)
    xs, xt = F.normalize(base, dim=1).T, F.normalize(parecidas, dim=1).T
    z, e = solve_low_rank(xs, xt, 0.1)
    assert (xt - xs @ z - e).abs().max() < 1e-4            # se cumple Xt = Xs Z + E


def test_escalares_con_gradiente():                        # F11
    fs = torch.randn(32, 256, requires_grad=True)
    ft = torch.randn(32, 256, requires_grad=True)
    disc = DomainDiscriminator(256)
    for loss in (low_rank_loss(fs, ft, 0.1), coral_loss(fs, ft),
                 domain_loss(disc, grad_reverse(fs), grad_reverse(ft))):
        assert loss.dim() == 0 and loss.requires_grad


def test_inversion_de_gradiente_y_pesos():                 # F11
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
    w = source_weights(torch.randn(16, 256), DomainDiscriminator(256))
    assert abs(w.mean().item() - 1) < 1e-5 and not w.requires_grad
