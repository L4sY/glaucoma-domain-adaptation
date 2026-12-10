"""Análisis del cambio de dominio (rol C). Contrato en WORKFLOW.md, sección 4.

- Extracción de características de 2048 dimensiones (salida de la ResNet-50).
- Clasificador de dominio (GLEAM frente a GAMMA) y distancia A = 2(1 - 2·error).
- MMD entre las características de ambos dominios.
- t-SNE coloreado por dominio y con marcador por clase.
- Histogramas por canal R, G y B.

Funciones del contrato: extract_features, domain_distance, plot_tsne, channel_histograms.
Funciones añadidas (no forman parte del contrato; las usan los notebooks C_*):
- extract_embeddings: salida de F (256). Con train_from="G" la ResNet-50 no cambia en la fase 2,
  así que sus 2048 features son idénticas antes y después de adaptar; para ver el efecto de la
  adaptación (F26) hay que mirar la salida de F, que es lo que alinean las pérdidas.
- domain_loaders: loaders sin aumentos de GLEAM test y de las 200 imágenes de GAMMA.
- plot_tsne_panel: dibuja un t-SNE en un eje dado, para juntar varios en una figura.

Ninguna de estas medidas usa etiquetas de GAMMA para decidir nada: las etiquetas solo cambian el
marcador del t-SNE.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .data import (BLACK_LEVEL, IMAGENET_MEAN, IMAGENET_STD, ImageDataset, _paths,
                   build_transform, get_hist_matcher)
from .utils import DATA_DIR, SEED

DOMAIN_COLORS = {"GLEAM": "tab:blue", "GAMMA": "tab:orange"}
CLASS_MARKERS = {0: "o", 1: "^", -1: "x"}          # sano, glaucoma, sin etiqueta
CLASS_NAMES = {0: "sano", 1: "glaucoma", -1: "sin etiqueta"}


# ----------------------------------------------------------------------------------------------
# Características
# ----------------------------------------------------------------------------------------------
def _split_batch(batch):
    """Un lote puede ser x o (x, y): devuelve (x, y o None)."""
    if isinstance(batch, (list, tuple)):
        return batch[0], batch[1]
    return batch, None


@torch.no_grad()
def _extract(model, loader, embed: bool) -> tuple[np.ndarray, np.ndarray | None]:
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    feats, labels = [], []
    for batch in loader:
        x, y = _split_batch(batch)
        f = model.features(x.to(dev, non_blocking=True))
        if embed:
            f = model.embed(f)
        feats.append(f.float().cpu().numpy())
        if y is not None:
            labels.append(y.cpu().numpy())
    model.train(was_training)
    y_all = np.concatenate(labels) if labels else None
    return np.concatenate(feats), y_all


def extract_features(model, loader) -> np.ndarray:
    """Características de la ResNet-50 tras el avgpool, [N, 2048], en modo evaluación.

    Vale para loaders que dan (x, y) o solo x. Deja el modelo en el modo (train/eval) en que estaba.
    """
    return _extract(model, loader, embed=False)[0]


def extract_embeddings(model, loader) -> np.ndarray:
    """Salida de F, [N, 256]: lo que recibe la cabeza y lo que alinean las pérdidas de adaptación."""
    return _extract(model, loader, embed=True)[0]


def extract_labels(loader) -> np.ndarray | None:
    """Etiquetas de un loader que da (x, y), en el mismo orden que extract_features (sin barajar)."""
    ys = [_split_batch(b)[1] for b in loader]
    return None if ys[0] is None else np.concatenate([y.numpy() for y in ys])


def domain_loaders(norm: str, batch_size: int = 32, data_dir: Path = DATA_DIR,
                   num_workers: int = 2) -> dict[str, DataLoader]:
    """Loaders para el análisis del cambio de dominio, sin aumentos y sin barajar.

    'gleam': GLEAM test (240), da (x, y). Se usa test y no train porque el modelo de la fase 1 se
             ajustó a train y sus features estarían sesgadas.
    'gamma': las 200 imágenes de GAMMA, da (x, y) con y = -1 en las 100 sin etiqueta.
    Los aumentos de 'target' en get_gamma_loaders cambiarían las features en cada pasada; aquí se
    usa la transformación de evaluación, igual en los dos dominios.
    """
    data_dir = Path(data_dir)
    tf = build_transform(norm, False, get_hist_matcher(data_dir) if norm == "hist" else None)
    gleam = pd.read_csv(data_dir / "gleam" / "index.csv")
    gleam = gleam[gleam["split"] == "test"]
    gamma = pd.read_csv(data_dir / "gamma" / "index.csv")
    gamma_y = gamma["label"].where(gamma["labeled"] == 1, -1).fillna(-1).astype(int).tolist()
    kw = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers,
              pin_memory=torch.cuda.is_available())
    return {
        "gleam": DataLoader(ImageDataset(_paths(data_dir / "gleam", gleam["id"]),
                                         gleam["label"].tolist(), tf), **kw),
        "gamma": DataLoader(ImageDataset(_paths(data_dir / "gamma", gamma["id"]), gamma_y, tf), **kw),
    }


# ----------------------------------------------------------------------------------------------
# Distancia entre dominios
# ----------------------------------------------------------------------------------------------
def _balance(f_s: np.ndarray, f_t: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Submuestrea el dominio mayor para que los dos tengan el mismo número de imágenes.
    Sin esto, un clasificador que siempre dice «GLEAM» ya tendría una precisión alta."""
    rng = np.random.default_rng(seed)
    n = min(len(f_s), len(f_t))
    pick = lambda f: f[np.sort(rng.choice(len(f), n, replace=False))] if len(f) > n else f
    return pick(f_s), pick(f_t)


def domain_accuracy(f_s: np.ndarray, f_t: np.ndarray, n_splits: int = 5, seed: int = SEED) -> float:
    """Precisión de un clasificador lineal (regresión logística) que distingue los dominios,
    medida con validación cruzada estratificada (los dominios ya vienen equilibrados)."""
    x = np.concatenate([f_s, f_t])
    d = np.concatenate([np.ones(len(f_s)), np.zeros(len(f_t))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, x, d, cv=cv, scoring="accuracy").mean())


def mmd_rbf(f_s: np.ndarray, f_t: np.ndarray) -> float:
    """MMD² insesgado con núcleo gaussiano (Gretton et al., 2012).

    Ancho del núcleo: mediana de las distancias entre todos los pares (heurística de la mediana),
    así el valor no depende de la escala de las features y se puede comparar entre modelos.
    0 = mismas distribuciones; cuanto mayor, más separados están los dominios.
    """
    x = np.concatenate([f_s, f_t]).astype(np.float64)
    sq = np.sum(x ** 2, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)
    sigma2 = np.median(d2[np.triu_indices(len(x), k=1)])
    k = np.exp(-d2 / max(sigma2, 1e-12))
    n, m = len(f_s), len(f_t)
    kss, ktt, kst = k[:n, :n], k[n:, n:], k[:n, n:]
    mmd2 = ((kss.sum() - np.trace(kss)) / (n * (n - 1))
            + (ktt.sum() - np.trace(ktt)) / (m * (m - 1))
            - 2 * kst.mean())
    return float(mmd2)


def domain_distance(f_s: np.ndarray, f_t: np.ndarray) -> dict:
    """{'domain_acc', 'a_distance', 'mmd'} entre las features de GLEAM (f_s) y de GAMMA (f_t).

    domain_acc: precisión del clasificador de dominio (0,5 = indistinguibles; 1 = separables).
    a_distance: dA = 2(1 - 2ε), con ε = 1 - domain_acc (Ben-David et al., 2010). Va de 0 a 2;
                se recorta en 0 porque un clasificador peor que el azar no indica distancia negativa.
    mmd:        MMD² con núcleo gaussiano (mmd_rbf).
    Antes de medir se equilibra el número de imágenes de cada dominio (_balance).
    """
    f_s, f_t = _balance(np.asarray(f_s), np.asarray(f_t))
    acc = domain_accuracy(f_s, f_t)
    return {"domain_acc": acc,
            "a_distance": max(0.0, 2 * (1 - 2 * (1 - acc))),
            "mmd": mmd_rbf(f_s, f_t)}


# ----------------------------------------------------------------------------------------------
# t-SNE
# ----------------------------------------------------------------------------------------------
def tsne_embedding(f_s: np.ndarray, f_t: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Proyección t-SNE 2D de las features de ambos dominios juntas (primero fuente, luego objetivo).
    Antes se reduce a 50 dimensiones con PCA, como es habitual, para quitar ruido y acelerar."""
    x = StandardScaler().fit_transform(np.concatenate([f_s, f_t]))
    x = PCA(n_components=min(50, *x.shape), random_state=seed).fit_transform(x)
    perplexity = min(30.0, (len(x) - 1) / 3)
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(x)


def plot_tsne_panel(ax, f_s, f_t, y_s=None, y_t=None, title: str | None = None) -> None:
    """Dibuja el t-SNE en el eje ax: color por dominio y marcador por clase."""
    z = tsne_embedding(f_s, f_t)
    n = len(f_s)
    for name, zz, y in (("GLEAM", z[:n], y_s), ("GAMMA", z[n:], y_t)):
        y = np.full(len(zz), -1) if y is None else np.asarray(y)
        for cls in (0, 1, -1):
            sel = y == cls
            if sel.any():
                ax.scatter(zz[sel, 0], zz[sel, 1], s=12, alpha=0.6, c=DOMAIN_COLORS[name],
                           marker=CLASS_MARKERS[cls], label=f"{name}, {CLASS_NAMES[cls]}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=1.5, loc="best")
    if title:
        ax.set_title(title)


def plot_tsne(f_s, f_t, y_s=None, y_t=None, path=None) -> None:
    """t-SNE de las features de GLEAM (f_s) y GAMMA (f_t), coloreado por dominio y con marcador
    por clase (círculo = sano, triángulo = glaucoma, aspa = sin etiqueta). Guarda en path si se da."""
    fig, ax = plt.subplots(figsize=(6, 5))
    plot_tsne_panel(ax, f_s, f_t, y_s, y_t)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.show()


# ----------------------------------------------------------------------------------------------
# Histogramas por canal
# ----------------------------------------------------------------------------------------------
def _channel_hist(loader, bins: int) -> np.ndarray:
    """Histograma normalizado [3, bins] de los píxeles del campo (sin el fondo negro), en [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    hist = np.zeros((3, bins))
    for batch in loader:
        x = (_split_batch(batch)[0].float().cpu() * std + mean).clamp(0, 1)   # deshace ImageNet
        valid = x.amax(dim=1) > BLACK_LEVEL / 255                            # [B, H, W]
        for c in range(3):
            hist[c] += np.histogram(x[:, c][valid].numpy(), bins=bins, range=(0, 1))[0]
    return hist / np.maximum(hist.sum(axis=1, keepdims=True), 1)


def channel_histograms(loader_s, loader_t, path=None, bins: int = 64) -> None:
    """Histogramas de intensidad por canal (R, G, B) de GLEAM (loader_s) y GAMMA (loader_t).

    Se deshace la normalización de ImageNet y se ignora el fondo negro fuera del campo, con el
    mismo umbral que el ajuste de histograma de data.py. Conviene pasar loaders sin aumentos.
    """
    h_s, h_t = _channel_hist(loader_s, bins), _channel_hist(loader_t, bins)
    centers = (np.arange(bins) + 0.5) / bins
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for c, (ax, name) in enumerate(zip(axes, ("R", "G", "B"))):
        ax.plot(centers, h_s[c], color=DOMAIN_COLORS["GLEAM"], label="GLEAM")
        ax.plot(centers, h_t[c], color=DOMAIN_COLORS["GAMMA"], label="GAMMA")
        ax.set_title(f"Canal {name}")
        ax.set_xlabel("intensidad")
    axes[0].set_ylabel("fracción de píxeles")
    axes[0].legend()
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.show()
