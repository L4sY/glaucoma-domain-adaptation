"""Pruebas de las piezas que no necesitan datos (F07, F09, F11, F12, F27).

Ejecutar desde la raíz del repositorio:  python -m pytest tests -q
Usan pesos aleatorios (pretrained=False) para no depender de internet ni de GPU.
Cada prueba explica en su docstring qué comprueba y por qué; la tabla resumen está en
docs/GUIA.md, sección 5.
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.evaluate import binary_metrics, recovered_fraction
from src.losses import (DomainDiscriminator, coral_loss, domain_loss, grad_reverse, ld_loss,
                        low_rank_loss, ramp, solve_low_rank, source_weights)
from src.models import build_model, freeze_bn, set_phase2, trainable_parameters
import torch.nn.functional as F

torch.manual_seed(0)


def test_modelo_congelado_y_formas():                      # F07
    """Fase 1: solo layer4, G, F y la cabeza tienen gradiente (regla 3 de WORKFLOW.md), y las
    formas cumplen el contrato: una imagen [2, 3, 224, 224] da logits [2, 2] y features [2, 2048]."""
    m = build_model(gf=True, pretrained=False)
    entrenables = {n.split(".")[1] if n.startswith("backbone") else n.split(".")[0]
                   for n, p in m.named_parameters() if p.requires_grad}
    assert entrenables == {"layer4", "G", "F", "head"}
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    assert m(x).shape == (2, 2) and m.features(x).shape == (2, 2048)


def test_freeze_bn_no_actualiza_estadisticas():           # F07
    """Tras model.train() + freeze_bn, pasar un lote no cambia la media acumulada de una BatchNorm
    de layer3. Si cambiara, las estadísticas de ImageNet se mezclarían con las de GLEAM y GAMMA."""
    m = build_model(pretrained=False)
    m.train(); freeze_bn(m)
    antes = m.backbone.layer3[0].bn1.running_mean.clone()
    m(torch.randn(4, 3, 224, 224))
    assert torch.equal(antes, m.backbone.layer3[0].bn1.running_mean)


def test_metricas_coinciden_con_sklearn():                # F09
    """binary_metrics da el mismo AUC que sklearn, y la sensibilidad y la especificidad salen de su
    propia matriz de confusión. recovered_fraction(0,75; 0,6; 0,9) = 0,5: recupera la mitad del
    hueco entre la cota inferior (0,6) y la superior (0,9)."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.3 * y + 0.7 * rng.random(200), 0, 1)
    r = binary_metrics(y, p)
    assert np.isclose(r["auc"], roc_auc_score(y, p))
    tn, fp, fn, tp = r["cm"].ravel()
    assert np.isclose(r["sens"], tp / (tp + fn)) and np.isclose(r["spec"], tn / (tn + fp))
    assert recovered_fraction(0.75, 0.6, 0.9) == 0.5


def test_rampa():                                          # F12
    """La rampa vale 0 al empezar (p = 0) y casi 1 al terminar (p = 1): las pérdidas de adaptación
    arrancan apagadas y acaban con su peso completo."""
    assert ramp(0) == 0 and abs(ramp(1) - 1) < 1e-3


def test_coral_y_ld():                                     # F12
    """Mínimos teóricos: CORAL entre dos lotes iguales vale 0 (covarianzas idénticas) y Ld vale 0
    cuando todas las salidas softmax son 0,5."""
    a = torch.randn(32, 64)
    assert coral_loss(a, a.clone()) == 0
    assert ld_loss(torch.full((4, 2), 0.5)) == 0


def test_bajo_rango():                                     # F12
    """Llr es menor cuando las features objetivo son combinaciones de las fuente (dominios
    parecidos) que cuando son aleatorias, y la solución del ALM cumple la restricción
    X_t = X_s Z + E con error menor que 1e-4."""
    base = torch.randn(32, 256)
    parecidas = torch.rand(32, 32).softmax(1) @ base + 0.01 * torch.randn(32, 256)
    assert low_rank_loss(base, parecidas, 0.1) < low_rank_loss(base, torch.randn(32, 256), 0.1)
    xs, xt = F.normalize(base, dim=1).T, F.normalize(parecidas, dim=1).T
    z, e = solve_low_rank(xs, xt, 0.1)
    assert (xt - xs @ z - e).abs().max() < 1e-4            # se cumple Xt = Xs Z + E


def test_escalares_con_gradiente():                        # F11
    """Llr, CORAL y la pérdida del discriminador devuelven un escalar con gradiente: si no,
    no podrían entrenar la red."""
    fs = torch.randn(32, 256, requires_grad=True)
    ft = torch.randn(32, 256, requires_grad=True)
    disc = DomainDiscriminator(256)
    for loss in (low_rank_loss(fs, ft, 0.1), coral_loss(fs, ft),
                 domain_loss(disc, grad_reverse(fs), grad_reverse(ft))):
        assert loss.dim() == 0 and loss.requires_grad


def test_inversion_de_gradiente_y_pesos():                 # F11
    """grad_reverse(x, 0,5) deja pasar x igual pero multiplica su gradiente por -0,5 (base de DANN).
    Los pesos de la fuente (Lw de GDA) tienen media 1 y no tienen gradiente."""
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
    w = source_weights(torch.randn(16, 256), DomainDiscriminator(256))
    assert abs(w.mean().item() - 1) < 1e-5 and not w.requires_grad


def _entrenables(m):
    """Nombres de los bloques con parámetros entrenables (layer4, G, F, head...)."""
    return {n.split(".")[1] if n.startswith("backbone") else n.split(".")[0]
            for n, p in m.named_parameters() if p.requires_grad}


def test_fase2_congela_la_cabeza():                        # F27
    """Cambio C5: tras set_phase2, con "G" solo se entrenan G y F; con "layer4", también layer4.
    La cabeza de clasificación no tiene gradiente en ninguna de las dos variantes."""
    for train_from, esperado in (("G", {"G", "F"}), ("layer4", {"layer4", "G", "F"})):
        m = build_model(gf=True, pretrained=False)
        set_phase2(m, train_from)
        assert _entrenables(m) == esperado


def test_fase2_un_paso_no_mueve_la_cabeza():               # F27
    """Cambio C5 en la práctica: un paso real de SGD en la fase 2 (variante "layer4") cambia los
    pesos de layer4 y las estadísticas de sus BatchNorm, pero deja la cabeza idéntica."""
    m = build_model(gf=True, pretrained=False)
    set_phase2(m, "layer4")
    cabeza = m.head.weight.detach().clone()
    capa4 = m.backbone.layer4[0].conv1.weight.detach().clone()
    bn4 = m.backbone.layer4[0].bn1.running_mean.clone()
    opt = torch.optim.SGD(trainable_parameters(m), lr=0.1)
    m.train(); freeze_bn(m)
    loss = F.cross_entropy(m(torch.randn(4, 3, 224, 224)), torch.tensor([0, 1, 0, 1]))
    loss.backward(); opt.step()
    assert torch.equal(m.head.weight, cabeza)                       # la cabeza no cambia
    assert not torch.equal(m.backbone.layer4[0].conv1.weight, capa4)  # layer4 sí
    assert not torch.equal(m.backbone.layer4[0].bn1.running_mean, bn4)  # y sus BatchNorm se adaptan


def test_fase2_con_G_congela_bn_de_layer4():               # F27
    """Con la variante "G", layer4 queda congelada: tras train() + freeze_bn sus BatchNorm siguen
    en eval() y no adaptan sus estadísticas a la mezcla de GLEAM y GAMMA."""
    m = build_model(gf=True, pretrained=False)
    set_phase2(m, "G")
    m.train(); freeze_bn(m)
    assert not m.backbone.layer4[0].bn1.training
