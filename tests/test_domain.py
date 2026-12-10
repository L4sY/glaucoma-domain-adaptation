"""Pruebas del análisis del cambio de dominio (F13, rol C).

Usan features sintéticas e imágenes aleatorias: no necesitan los datos reales, internet ni GPU.
Se ejecutan desde la raíz del repositorio con  python -m pytest tests -q
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from src.domain import (channel_histograms, domain_distance, extract_embeddings, extract_features,
                        plot_tsne)
from src.models import build_model

rng = np.random.default_rng(0)
pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")


def test_distancia_con_dominios_separados():
    """Dos gaussianas muy separadas: el clasificador de dominio acierta casi siempre, la distancia A
    sale cerca de 2 (su máximo) y el MMD es claramente mayor que 0 (criterio de F13)."""
    f_s = rng.normal(0, 1, (200, 50))
    f_t = rng.normal(3, 1, (150, 50))
    d = domain_distance(f_s, f_t)
    assert d["domain_acc"] > 0.95
    assert d["a_distance"] > 1.8
    assert d["mmd"] > 0.5


def test_distancia_con_el_mismo_dominio():
    """La misma gaussiana en los dos «dominios»: el clasificador no pasa del azar, la distancia A
    sale cerca de 0 y el MMD también (criterio de F13)."""
    f_s = rng.normal(0, 1, (200, 50))
    f_t = rng.normal(0, 1, (150, 50))
    d = domain_distance(f_s, f_t)
    assert 0.35 < d["domain_acc"] < 0.65
    assert d["a_distance"] < 0.4
    assert abs(d["mmd"]) < 0.05


def test_extraccion_de_features_y_de_la_salida_de_F():
    """extract_features da [N, 2048] y extract_embeddings [N, 256], con loaders que dan (x, y) o
    solo x, y dejan el modelo en el modo en que estaba (aquí, entrenamiento)."""
    model = build_model(gf=True, pretrained=False)
    model.train()
    xs = torch.randn(5, 3, 64, 64)
    con_y = [(xs[:3], torch.tensor([0, 1, 0])), (xs[3:], torch.tensor([1, 1]))]
    sin_y = [xs[:3], xs[3:]]
    f1, f2 = extract_features(model, con_y), extract_features(model, sin_y)
    assert f1.shape == (5, 2048) and np.allclose(f1, f2, atol=1e-5)
    assert extract_embeddings(model, sin_y).shape == (5, 256)
    assert model.training


def test_figuras_se_guardan(tmp_path):
    """plot_tsne y channel_histograms terminan y guardan la figura; el fondo negro no rompe nada."""
    f_s, f_t = rng.normal(0, 1, (40, 20)), rng.normal(1, 1, (30, 20))
    plot_tsne(f_s, f_t, rng.integers(0, 2, 40), np.full(30, -1), path=tmp_path / "tsne.png")
    x = torch.randn(4, 3, 32, 32)
    x[:, :, :8] = torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225]).view(1, 3, 1, 1)
    channel_histograms([(x, torch.zeros(4))], [x], path=tmp_path / "hist.png")
    assert (tmp_path / "tsne.png").exists() and (tmp_path / "hist.png").exists()
