"""Carga de datos para el entrenamiento (rol B). Contrato en WORKFLOW.md, sección 4.

Lee los datos ya preparados por src/prep.py (gleam.zip y gamma.zip, descomprimidos en DATA_DIR):
    gleam/images/*.jpg + gleam/index.csv            (id, grade, label, split)
    gamma/images/*.jpg + gamma/index.csv + folds.csv (id, labeled, grade, label, ...) y (id, fold)

Normalizaciones de imagen (experimento 5.4.3), aplicadas igual a los dos dominios:
    none   sin cambios
    gray   escala de grises (repetida en los 3 canales)
    green  solo el canal verde (repetido en los 3 canales)
    hist   ajuste de histogramas: cada canal se lleva al histograma medio de GLEAM train
Después: 224x224, aumentos solo en entrenamiento (rotación, volteo, brillo y contraste) y
normalización con la media y la desviación de ImageNet.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .utils import DATA_DIR, SEED

NORMS = ("none", "gray", "green", "hist")
N_FOLDS = 5
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BLACK_LEVEL = 15           # por debajo, el píxel es fondo negro (fuera del campo) y no se toca


# ----------------------------------------------------------------------------------------------
# Normalizaciones de imagen
# ----------------------------------------------------------------------------------------------
class HistMatcher:
    """Ajuste de histogramas entre dominios.

    La referencia es el histograma medio, canal a canal, de imágenes de GLEAM train (nunca de
    GAMMA). Cualquier imagen se transforma para que la distribución de cada canal se parezca a
    esa referencia. Los píxeles casi negros (fondo fuera del campo de GAMMA, con ruido de JPEG) no cuentan ni cambian.
    """

    def __init__(self, reference_cdf: np.ndarray):
        self.ref = reference_cdf                         # [3, 256], acumulada normalizada

    @classmethod
    def from_images(cls, paths: list[Path], max_images: int = 200, seed: int = SEED) -> "HistMatcher":
        rng = np.random.default_rng(seed)
        hist = np.zeros((3, 256))
        for k in rng.choice(len(paths), min(max_images, len(paths)), replace=False):
            a = np.asarray(Image.open(paths[k]).convert("RGB"))
            valid = a.max(axis=2) > BLACK_LEVEL
            for c in range(3):
                hist[c] += np.bincount(a[..., c][valid], minlength=256)
        cdf = np.cumsum(hist, axis=1)
        return cls(cdf / cdf[:, -1:])

    def __call__(self, img: Image.Image) -> Image.Image:
        a = np.asarray(img.convert("RGB")).copy()
        valid = a.max(axis=2) > BLACK_LEVEL
        for c in range(3):
            values = a[..., c][valid]
            h = np.bincount(values, minlength=256).astype(float)
            cdf = np.cumsum(h) / max(h.sum(), 1.0)
            lut = np.searchsorted(self.ref[c], cdf - 1e-9).clip(0, 255).astype(np.uint8)   # primer nivel con la misma proporción acumulada
            channel = a[..., c]
            channel[valid] = lut[values]
        return Image.fromarray(a)


def _to_gray(img: Image.Image) -> Image.Image:
    return img.convert("L").convert("RGB")


def _to_green(img: Image.Image) -> Image.Image:
    g = img.getchannel("G")
    return Image.merge("RGB", (g, g, g))


def _identity(img: Image.Image) -> Image.Image:
    return img


def build_transform(norm: str, train: bool, matcher: HistMatcher | None = None) -> transforms.Compose:
    """Normalización de imagen + 224x224 + (aumentos si train) + tensor normalizado de ImageNet."""
    if norm not in NORMS:
        raise ValueError(f"norm debe ser uno de {NORMS}, no {norm!r}")
    if norm == "hist" and matcher is None:
        raise ValueError("norm='hist' necesita un HistMatcher")
    first = {"none": _identity, "gray": _to_gray, "green": _to_green, "hist": matcher}[norm]
    steps = [first, transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        steps += [transforms.RandomRotation(15),
                  transforms.RandomHorizontalFlip(),
                  transforms.ColorJitter(brightness=0.1, contrast=0.1)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


# ----------------------------------------------------------------------------------------------
# Dataset y utilidades de los loaders
# ----------------------------------------------------------------------------------------------
class ImageDataset(Dataset):
    """Lista de imágenes. Con etiquetas devuelve (x, y); sin etiquetas, solo x."""

    def __init__(self, paths: list[Path], labels: list[int] | None, transform):
        self.paths = list(paths)
        self.labels = None if labels is None else list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, k):
        x = self.transform(Image.open(self.paths[k]).convert("RGB"))
        if self.labels is None:
            return x
        return x, torch.tensor(self.labels[k], dtype=torch.long)


_MATCHERS: dict[str, HistMatcher] = {}


def get_hist_matcher(data_dir: Path = DATA_DIR) -> HistMatcher:
    """Referencia de histograma calculada con GLEAM train; se calcula una vez por sesión."""
    key = str(Path(data_dir).resolve())
    if key not in _MATCHERS:
        idx = pd.read_csv(Path(data_dir) / "gleam" / "index.csv")
        ids = idx.loc[idx["split"] == "train", "id"]
        _MATCHERS[key] = HistMatcher.from_images(_paths(Path(data_dir) / "gleam", ids))
    return _MATCHERS[key]


def _paths(folder: Path, ids) -> list[Path]:
    return [folder / "images" / f"{int(i):04d}.jpg" for i in ids]


def _balanced_sampler(labels: list[int], seed: int = SEED) -> WeightedRandomSampler:
    """Muestreo equilibrado: cada clase sale con la misma probabilidad en cada lote."""
    labels = np.asarray(labels)
    weights = 1.0 / np.bincount(labels)[labels]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(labels),
                                 replacement=True, generator=g)


def _loader(ds: Dataset, batch_size: int, train: bool, sampler=None, num_workers: int = 2) -> DataLoader:
    """train=True: barajado (o sampler) y drop_last, para que todos los lotes tengan el mismo tamaño
    (las pérdidas de adaptación comparan lotes de fuente y objetivo)."""
    return DataLoader(ds, batch_size=batch_size, shuffle=train and sampler is None, sampler=sampler,
                      drop_last=train and len(ds) >= batch_size, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
                      generator=torch.Generator().manual_seed(SEED))


# ----------------------------------------------------------------------------------------------
# Contrato
# ----------------------------------------------------------------------------------------------
def get_gleam_loaders(norm: str, batch_size: int = 32, data_dir: Path = DATA_DIR,
                      num_workers: int = 2) -> dict:
    """{'train', 'val', 'test'} -> DataLoader que dan (x, y).
    x: tensor float [B, 3, 224, 224] normalizado con media/desviación de ImageNet.
    y: tensor long [B], 0 = sin glaucoma, 1 = glaucoma. 'train' usa muestreo equilibrado y aumentos."""
    data_dir = Path(data_dir)
    matcher = get_hist_matcher(data_dir) if norm == "hist" else None
    idx = pd.read_csv(data_dir / "gleam" / "index.csv")
    loaders = {}
    for split in ("train", "val", "test"):
        part = idx[idx["split"] == split]
        train = split == "train"
        labels = part["label"].tolist()
        ds = ImageDataset(_paths(data_dir / "gleam", part["id"]), labels,
                          build_transform(norm, train, matcher))
        loaders[split] = _loader(ds, batch_size, train, _balanced_sampler(labels) if train else None,
                                 num_workers)
    return loaders


def gamma_split(fold: int, data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Qué imágenes de GAMMA van a cada parte en un fold (útil para comprobar que no se mezclan)."""
    if not 0 <= fold < N_FOLDS:
        raise ValueError(f"fold debe estar entre 0 y {N_FOLDS - 1}")
    data_dir = Path(data_dir)
    idx = pd.read_csv(data_dir / "gamma" / "index.csv")
    idx = idx.merge(pd.read_csv(data_dir / "gamma" / "folds.csv"), on="id", how="left")
    labeled = idx["labeled"] == 1
    in_fold = idx["fold"] == fold
    return {
        "target": idx[~labeled | (labeled & ~in_fold)],      # sin etiqueta para adaptar
        "test": idx[labeled & in_fold],
        "labeled": idx[labeled & ~in_fold],
    }


def get_gamma_loaders(norm: str, fold: int, batch_size: int = 32, data_dir: Path = DATA_DIR,
                      num_workers: int = 2) -> dict:
    """fold en 0..4, según folds.csv.
    'target':  imágenes sin etiqueta para adaptar (las 100 sin etiqueta + las etiquetadas de los
               otros folds, sin su etiqueta); da solo x. Con aumentos, como la fuente.
    'test':    las etiquetadas del fold; da (x, y). Sin aumentos.
    'labeled': las etiquetadas de los otros folds; da (x, y). Solo para el oráculo."""
    data_dir = Path(data_dir)
    matcher = get_hist_matcher(data_dir) if norm == "hist" else None
    parts = gamma_split(fold, data_dir)
    folder = data_dir / "gamma"
    train_tf, eval_tf = build_transform(norm, True, matcher), build_transform(norm, False, matcher)
    lab = parts["labeled"]["label"].tolist()
    return {
        "target": _loader(ImageDataset(_paths(folder, parts["target"]["id"]), None, train_tf),
                          batch_size, True, num_workers=num_workers),
        "test": _loader(ImageDataset(_paths(folder, parts["test"]["id"]), parts["test"]["label"].tolist(),
                                     eval_tf), batch_size, False, num_workers=num_workers),
        "labeled": _loader(ImageDataset(_paths(folder, parts["labeled"]["id"]), lab, train_tf),
                           batch_size, True, _balanced_sampler(lab), num_workers),
    }


def show_normalizations(image_path: Path, data_dir: Path = DATA_DIR):
    """Figura con la misma imagen con las 4 normalizaciones (criterio de F06)."""
    import matplotlib.pyplot as plt
    img = Image.open(image_path).convert("RGB")
    matcher = get_hist_matcher(data_dir)
    fns = {"none": _identity, "gray": _to_gray, "green": _to_green, "hist": matcher}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, (name, fn) in zip(axes, fns.items()):
        ax.imshow(fn(img)); ax.set_title(name); ax.axis("off")
    fig.tight_layout()
    return fig
