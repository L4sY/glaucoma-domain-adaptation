import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.evaluate import binary_metrics, recovered_fraction
from src.losses import (DomainDiscriminator, coral_loss, domain_loss, grad_reverse, ld_loss,
                        low_rank_loss, ramp, solve_low_rank, source_weights)
from src.models import build_model, freeze_bn, set_phase2, trainable_parameters
import torch.nn.functional as F

torch.manual_seed(0)


def test_modelo_congelado_y_formas():
    m = build_model(gf=True, pretrained=False)
    entrenables = {n.split(".")[1] if n.startswith("backbone") else n.split(".")[0]
                   for n, p in m.named_parameters() if p.requires_grad}
    assert entrenables == {"layer4", "G", "F", "head"}
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    assert m(x).shape == (2, 2) and m.features(x).shape == (2, 2048)


def test_freeze_bn_no_actualiza_estadisticas():
    m = build_model(pretrained=False)
    m.train(); freeze_bn(m)
    antes = m.backbone.layer3[0].bn1.running_mean.clone()
    m(torch.randn(4, 3, 224, 224))
    assert torch.equal(antes, m.backbone.layer3[0].bn1.running_mean)


def test_metricas_coinciden_con_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.3 * y + 0.7 * rng.random(200), 0, 1)
    r = binary_metrics(y, p)
    assert np.isclose(r["auc"], roc_auc_score(y, p))
    tn, fp, fn, tp = r["cm"].ravel()
    assert np.isclose(r["sens"], tp / (tp + fn)) and np.isclose(r["spec"], tn / (tn + fp))
    assert recovered_fraction(0.75, 0.6, 0.9) == 0.5


def test_rampa():
    assert ramp(0) == 0 and abs(ramp(1) - 1) < 1e-3


def test_coral_y_ld():
    a = torch.randn(32, 64)
    assert coral_loss(a, a.clone()) == 0
    assert ld_loss(torch.full((4, 2), 0.5)) == 0


def test_bajo_rango():
    base = torch.randn(32, 256)
    parecidas = torch.rand(32, 32).softmax(1) @ base + 0.01 * torch.randn(32, 256)
    assert low_rank_loss(base, parecidas, 0.1) < low_rank_loss(base, torch.randn(32, 256), 0.1)
    xs, xt = F.normalize(base, dim=1).T, F.normalize(parecidas, dim=1).T
    z, e = solve_low_rank(xs, xt, 0.1)
    assert (xt - xs @ z - e).abs().max() < 1e-4


def test_escalares_con_gradiente():
    fs = torch.randn(32, 256, requires_grad=True)
    ft = torch.randn(32, 256, requires_grad=True)
    disc = DomainDiscriminator(256)
    for loss in (low_rank_loss(fs, ft, 0.1), coral_loss(fs, ft),
                 domain_loss(disc, grad_reverse(fs), grad_reverse(ft))):
        assert loss.dim() == 0 and loss.requires_grad


def test_inversion_de_gradiente_y_pesos():
    x = torch.ones(3, requires_grad=True)
    grad_reverse(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
    w = source_weights(torch.randn(16, 256), DomainDiscriminator(256))
    assert abs(w.mean().item() - 1) < 1e-5 and not w.requires_grad


def _entrenables(m):
    return {n.split(".")[1] if n.startswith("backbone") else n.split(".")[0]
            for n, p in m.named_parameters() if p.requires_grad}


def test_fase2_congela_la_cabeza():
    for train_from, esperado in (("G", {"G", "F"}), ("layer4", {"layer4", "G", "F"})):
        m = build_model(gf=True, pretrained=False)
        set_phase2(m, train_from)
        assert _entrenables(m) == esperado


def test_fase2_un_paso_no_mueve_la_cabeza():
    m = build_model(gf=True, pretrained=False)
    set_phase2(m, "layer4")
    cabeza = m.head.weight.detach().clone()
    capa4 = m.backbone.layer4[0].conv1.weight.detach().clone()
    bn4 = m.backbone.layer4[0].bn1.running_mean.clone()
    opt = torch.optim.SGD(trainable_parameters(m), lr=0.1)
    m.train(); freeze_bn(m)
    loss = F.cross_entropy(m(torch.randn(4, 3, 224, 224)), torch.tensor([0, 1, 0, 1]))
    loss.backward(); opt.step()
    assert torch.equal(m.head.weight, cabeza)
    assert not torch.equal(m.backbone.layer4[0].conv1.weight, capa4)
    assert not torch.equal(m.backbone.layer4[0].bn1.running_mean, bn4)


def test_fase2_con_G_congela_bn_de_layer4():
    m = build_model(gf=True, pretrained=False)
    set_phase2(m, "G")
    m.train(); freeze_bn(m)
    assert not m.backbone.layer4[0].bn1.training


def test_tabla_final_junta_folds(tmp_path):
    from src.evaluate import final_table, format_table, prediction_file
    rng = np.random.default_rng(0)
    for method, tf, ruido in (("source", "", 1.0), ("oracle", "", 0.1), ("dann", "G", 0.5)):
        for fold in range(5):
            y = np.r_[np.zeros(10), np.ones(10)].astype(int)
            p = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, ruido * 0.3, 20), 0, 1)
            np.savetxt(prediction_file(tmp_path, method, "none", fold, tf), np.c_[y, p],
                       delimiter=",", header="y_true,y_prob", comments="", fmt=["%d", "%.6f"])
    df = final_table(tmp_path, [("source", "", "none"), ("dann", "G", "none"), ("oracle", "", "none")],
                     n_boot=200)
    assert list(df["n"]) == [100, 100, 100]
    assert df["recuperado"].iloc[0] == 0 and abs(df["recuperado"].iloc[2] - 1) < 1e-9
    assert (df["auc_lo"] <= df["auc"]).all() and (df["auc"] <= df["auc_hi"]).all()
    assert len(format_table(df)) == 3
