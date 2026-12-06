"""Pruebas de la preparación de datos, los loaders y el bucle de la fase 2 (rol B).

Usan imágenes y tensores sintéticos: no necesitan los datos reales ni GPU.
Se ejecutan desde la raíz del repositorio con  python -m pytest tests -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src import prep
from src.data import HistMatcher, NORMS, build_transform, gamma_split
from src.methods import coral, dann
from src.models import build_model, set_phase2
from src.train import _fit, make_cfg


def test_folds_estratificados_y_sin_repetir():
    """make_folds reparte las 100 etiquetadas de GAMMA en 5 folds de 20, cada imagen en uno solo,
    con 10 sin glaucoma en cada fold y la misma partición si se repite (semilla fija)."""
    grades = [0] * 50 + [1] * 26 + [2] * 24
    index = pd.DataFrame({"id": range(1, 101), "labeled": 1, "grade": grades})
    folds = prep.make_folds(index)
    assert folds["id"].is_unique and len(folds) == 100
    merged = folds.merge(index, on="id")
    assert (merged.groupby("fold").size() == 20).all()
    assert (merged[merged["grade"] == 0].groupby("fold").size() == 10).all()
    pd.testing.assert_frame_equal(folds, prep.make_folds(index))


def test_detecta_el_disco_en_una_retinografia_sintetica():
    """Un círculo naranja (el campo) con una mancha brillante y vasos oscuros que salen de ella:
    detect_disc debe encontrar la mancha, aunque haya un halo brillante en el borde."""
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((1000, 1200, 3), np.uint8)
    cv2.circle(img, (600, 500), 450, (200, 90, 40), -1)                  # campo
    cv2.circle(img, (600, 500), 450, (230, 230, 120), 25)                # halo en el borde
    disc = (820, 470)
    cv2.circle(img, disc, 50, (255, 220, 170), -1)                       # disco
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):             # vasos
        end = (int(disc[0] + 300 * np.cos(ang)), int(disc[1] + 300 * np.sin(ang)))
        cv2.line(img, disc, end, (120, 30, 20), 6)
    x, y, fov_d = prep.detect_disc(img)
    assert abs(x - disc[0]) < 40 and abs(y - disc[1]) < 40
    assert abs(fov_d - 900) < 60


def test_recorte_centrado_con_relleno():
    """crop_disc devuelve un cuadrado del lado pedido aunque el disco esté pegado al borde."""
    img = np.full((100, 120, 3), 7, np.uint8)
    crop = prep.crop_disc(img, 2, 3, 40)
    assert crop.shape == (40, 40, 3)
    assert crop[0, 0].sum() == 0 and crop[20, 20].sum() == 21


def test_normalizaciones_dan_tensor_del_contrato():
    """Con las 4 normalizaciones, una imagen sale como tensor float [3, 224, 224]."""
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8))
    matcher = HistMatcher(np.tile(np.linspace(0, 1, 256), (3, 1)))
    for norm in NORMS:
        for train in (True, False):
            x = build_transform(norm, train, matcher)(img)
            assert x.shape == (3, 224, 224) and x.dtype == torch.float32


def test_ajuste_de_histograma_no_toca_el_fondo_negro():
    """HistMatcher cambia los colores del campo pero deja negro el relleno de fuera."""
    a = np.zeros((50, 50, 3), np.uint8)
    a[10:40, 10:40] = (200, 80, 30)
    ref = np.zeros((3, 256)); ref[:, 128:] = 1.0                         # todo a 128
    out = np.asarray(HistMatcher(ref)(Image.fromarray(a)))
    assert out[0, 0].sum() == 0
    assert (out[20, 20] == 128).all()


def test_particion_de_gamma_sin_fugas(tmp_path):
    """En cada fold, las imágenes de test no aparecen en 'target' ni en 'labeled', y 'target'
    tiene las 100 sin etiqueta + 80 etiquetadas de los otros folds."""
    (tmp_path / "gamma").mkdir()
    idx = pd.DataFrame({"id": range(1, 201), "labeled": [1] * 100 + [0] * 100,
                        "grade": [0] * 50 + [1] * 50 + [-1] * 100})
    idx["label"] = np.where(idx["labeled"] == 1, (idx["grade"] > 0).astype(int), -1)
    idx.to_csv(tmp_path / "gamma" / "index.csv", index=False)
    prep.make_folds(idx).to_csv(tmp_path / "gamma" / "folds.csv", index=False)
    for fold in range(5):
        parts = gamma_split(fold, tmp_path)
        test = set(parts["test"]["id"])
        assert len(test) == 20 and len(parts["target"]) == 180 and len(parts["labeled"]) == 80
        assert test.isdisjoint(parts["target"]["id"]) and test.isdisjoint(parts["labeled"]["id"])


@pytest.mark.parametrize("method", [coral, dann])
@pytest.mark.parametrize("train_from", ["G", "layer4"])
def test_fase2_entrena_extractor_y_no_la_cabeza(method, train_from):
    """Unos pasos de CORAL o DANN en la fase 2 cambian G y F (y el discriminador de DANN),
    pero no la cabeza congelada ni las capas que no tocan según train_from."""
    torch.manual_seed(0)
    model = build_model(gf=True, pretrained=False)
    set_phase2(model, train_from)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = make_cfg({"num_workers": 0, "log_every": 100, "amp": False})
    modules = method.setup(model, cfg) if hasattr(method, "setup") else {}
    disc_before = {k: v.clone() for m in modules.values() for k, v in m.state_dict().items()}
    src = iter([(torch.randn(4, 3, 64, 64), torch.tensor([0, 1, 0, 1]))] * 2)
    tgt = iter([torch.randn(4, 3, 64, 64)] * 2)
    _fit(model, method.step, method.__name__, src, tgt, 2, 0.1, cfg, modules)
    after = model.state_dict()
    assert torch.equal(before["head.weight"], after["head.weight"])
    assert not torch.equal(before["G.0.weight"], after["G.0.weight"])
    l4 = "backbone.layer4.0.conv1.weight"
    assert torch.equal(before[l4], after[l4]) == (train_from == "G")
    assert torch.equal(before["backbone.layer3.0.conv1.weight"], after["backbone.layer3.0.conv1.weight"])
    for m in modules.values():
        assert any(not torch.equal(disc_before[k], v) for k, v in m.state_dict().items())
