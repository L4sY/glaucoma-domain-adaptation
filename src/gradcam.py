"""Grad-CAM (extra X3, rol A).

Mapa de calor de las zonas de la imagen que más pesan en la decisión del modelo (Selvaraju et al.,
2017). Se calcula sobre la salida de layer4 de la ResNet-50 (mapa de 7x7 con 2048 canales):

    1. Se propaga la imagen y se guarda la activación A de layer4.
    2. Se propaga hacia atrás el logit de la clase elegida (por defecto, glaucoma) hasta A.
    3. El peso de cada canal es la media espacial de su gradiente.
    4. Mapa = ReLU(suma de los canales de A ponderados), reescalado a 224x224 y a [0, 1].

Solo hace inferencia: no entrena ni escribe en results.csv, y funciona en CPU.

Uso típico (ver notebooks/A_03_gradcam.ipynb):

    from src.gradcam import gradcam_figure
    gradcam_figure([ruta1, ruta2], ["sano", "glaucoma"], norms=("none", "hist"), save="figura.png")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import DATA_DIR, build_transform, get_hist_matcher


class GradCAM:
    """Grad-CAM sobre una capa del modelo (por defecto, model.backbone.layer4).

    Funciona aunque la capa esté congelada: el gancho sustituye su salida por una copia que sí
    pide gradiente, así que los pesos del modelo no cambian. Llamar a remove() al terminar.
    """

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module | None = None):
        self.model = model.eval()
        self.layer = layer if layer is not None else model.backbone.layer4
        self._act = None
        self._hook = self.layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        output = output.detach().requires_grad_(True)
        self._act = output
        return output

    def remove(self) -> None:
        self._hook.remove()

    def __call__(self, x: torch.Tensor, target: int | None = None) -> tuple[np.ndarray, float, int]:
        """x: tensor [1, 3, 224, 224] ya normalizado. target: clase cuyo mapa se calcula (0 = sano,
        1 = glaucoma); por defecto, la que predice el modelo. Devuelve (mapa [224, 224] en 0-1,
        p(glaucoma), clase del mapa)."""
        device = next(self.model.parameters()).device
        x = x.to(device)
        with torch.enable_grad():
            logits = self.model(x)
            prob = torch.softmax(logits.float(), dim=1)[0, 1].item()
            if target is None:
                target = int(logits[0].argmax())
            self.model.zero_grad(set_to_none=True)
            logits[0, target].backward()
        act, grad = self._act, self._act.grad                       # [1, 2048, 7, 7]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), prob, target


@torch.no_grad()
def predict_prob(model: torch.nn.Module, x: torch.Tensor) -> float:
    """p(glaucoma) de una imagen, con el modelo en modo evaluación (sin dropout y con las
    estadísticas guardadas de la BatchNorm), igual que en la evaluación del proyecto."""
    model.eval()
    device = next(model.parameters()).device
    return torch.softmax(model(x.to(device)).float(), dim=1)[0, 1].item()


def prepare(path: Path, norm: str, data_dir: Path = DATA_DIR) -> tuple[torch.Tensor, np.ndarray]:
    """Imagen lista para el modelo (mismo preprocesado que en test) y la versión que se muestra:
    con la normalización de imagen y a 224x224, pero sin la normalización de ImageNet."""
    matcher = get_hist_matcher(data_dir) if norm == "hist" else None
    tf = build_transform(norm, train=False, matcher=matcher)
    img = Image.open(path).convert("RGB")
    shown = img
    for step in tf.transforms[:2]:            # normalización de imagen y Resize(224, 224)
        shown = step(shown)
    return tf(img).unsqueeze(0), np.asarray(shown.convert("RGB"))


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpone el mapa (colormap jet) a la imagen. Devuelve RGB en [0, 1]."""
    import matplotlib.cm as cm
    heat = cm.jet(cam)[..., :3]
    return np.clip((1 - alpha) * rgb / 255.0 + alpha * heat, 0, 1)


def gradcam_figure(paths: list[Path], row_titles: list[str], norms=("none", "hist"),
                   save: Path | str | None = None, data_dir: Path = DATA_DIR):
    """Figura con una fila por imagen: la imagen original y el Grad-CAM del modelo de la fase 1
    de cada normalización, con la probabilidad de glaucoma que le da cada modelo. Cada mapa es el
    de la clase que predice ese modelo (indicada en el título)."""
    import matplotlib.pyplot as plt
    from .train import load_source_model

    cams = {n: GradCAM(load_source_model(n, map_location="cpu")) for n in norms}
    n_rows, n_cols = len(paths), 1 + len(norms)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 3.0 * n_rows), squeeze=False)
    try:
        for r, (path, title) in enumerate(zip(paths, row_titles)):
            _, original = prepare(path, "none", data_dir)
            axes[r, 0].imshow(original)
            axes[r, 0].set_title("original", fontsize=9)
            axes[r, 0].set_ylabel(title, fontsize=9)
            for c, n in enumerate(norms, start=1):
                x, shown = prepare(path, n, data_dir)
                cam, prob, target = cams[n](x)
                axes[r, c].imshow(overlay(shown, cam))
                clase = "glaucoma" if target == 1 else "sano"
                axes[r, c].set_title(f"{n} · p(glaucoma) = {prob:.2f}\nmapa de «{clase}»", fontsize=9)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        if save is not None:
            Path(save).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save, dpi=200, bbox_inches="tight")
            print("Guardada en", save)
    finally:
        for cam in cams.values():
            cam.remove()
    return fig
