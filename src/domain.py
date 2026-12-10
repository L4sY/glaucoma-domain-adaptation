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
CLASS_MARKERS = {0: "o", 1: "^", -1: "x"}
CLASS_NAMES = {0: "sano", 1: "glaucoma", -1: "sin etiqueta"}


def _split_batch(batch):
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
    return _extract(model, loader, embed=False)[0]


def extract_embeddings(model, loader) -> np.ndarray:
    return _extract(model, loader, embed=True)[0]


def extract_labels(loader) -> np.ndarray | None:
    ys = [_split_batch(b)[1] for b in loader]
    return None if ys[0] is None else np.concatenate([y.numpy() for y in ys])


def domain_loaders(norm: str, batch_size: int = 32, data_dir: Path = DATA_DIR,
                   num_workers: int = 2) -> dict[str, DataLoader]:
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


def _balance(f_s: np.ndarray, f_t: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = min(len(f_s), len(f_t))

    def subsample(f):
        if len(f) <= n:
            return f
        return f[np.sort(rng.choice(len(f), n, replace=False))]

    return subsample(f_s), subsample(f_t)


def domain_accuracy(f_s: np.ndarray, f_t: np.ndarray, n_splits: int = 5, seed: int = SEED) -> float:
    x = np.concatenate([f_s, f_t])
    d = np.concatenate([np.ones(len(f_s)), np.zeros(len(f_t))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, x, d, cv=cv, scoring="accuracy").mean())


def mmd_rbf(f_s: np.ndarray, f_t: np.ndarray) -> float:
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
    f_s, f_t = _balance(np.asarray(f_s), np.asarray(f_t))
    acc = domain_accuracy(f_s, f_t)
    return {"domain_acc": acc,
            "a_distance": max(0.0, 2 * (1 - 2 * (1 - acc))),
            "mmd": mmd_rbf(f_s, f_t)}


def tsne_embedding(f_s: np.ndarray, f_t: np.ndarray, seed: int = SEED) -> np.ndarray:
    x = StandardScaler().fit_transform(np.concatenate([f_s, f_t]))
    x = PCA(n_components=min(50, *x.shape), random_state=seed).fit_transform(x)
    perplexity = min(30.0, (len(x) - 1) / 3)
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(x)


def plot_tsne_panel(ax, f_s, f_t, y_s=None, y_t=None, title: str | None = None) -> None:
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
    fig, ax = plt.subplots(figsize=(6, 5))
    plot_tsne_panel(ax, f_s, f_t, y_s, y_t)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.show()


def _channel_hist(loader, bins: int) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    hist = np.zeros((3, bins))
    for batch in loader:
        x = (_split_batch(batch)[0].float().cpu() * std + mean).clamp(0, 1)
        valid = x.amax(dim=1) > BLACK_LEVEL / 255
        for c in range(3):
            hist[c] += np.histogram(x[:, c][valid].numpy(), bins=bins, range=(0, 1))[0]
    return hist / np.maximum(hist.sum(axis=1, keepdims=True), 1)


def channel_histograms(loader_s, loader_t, path=None, bins: int = 64) -> None:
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
