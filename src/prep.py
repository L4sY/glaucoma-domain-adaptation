"""Preparación de los datos, una sola vez y en local (rol B).

Toma los datos originales descargados (GLEAM de Kaggle y GAMMA de Hugging Face) y genera las
carpetas ligeras que se suben a Drive. No necesita PyTorch: solo numpy, pandas, Pillow, OpenCV y
matplotlib.

    python -m src.prep <carpeta GLEAM> <carpeta GAMMA> <carpeta de salida>

Resultado (después se comprime cada carpeta en gleam.zip y gamma.zip y se sube a APIC/data/):
    gleam/images/0001.jpg ...   SLO originales (450x450)
    gleam/index.csv             id, grade (0-3), label (0/1), split (train/val/test)
    gamma/images/0001.jpg ...   recortes centrados en el disco óptico, 450x450
    gamma/index.csv             id, labeled (0/1), grade y label (-1 si no tiene etiqueta),
                                disc_x, disc_y, side (en píxeles de la imagen original), manual (1 si
                                el centro se corrigió a mano)
    gamma/folds.csv             id, fold (0-4), solo las 100 etiquetadas
    crop_check.png              8 recortes de GAMMA junto a 8 SLO de GLEAM (F04)
    crop_sheet.jpg              los 200 recortes de GAMMA en miniatura, para revisarlos todos
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
N_FOLDS = 5
PREP_SIZE = 450            # lado de los recortes de GAMMA (el mismo que las SLO de GLEAM)

# Escala del recorte de GAMMA (cambio C6: no hay máscaras de disco).
# En GLEAM el disco mide alrededor de 1/4 del lado de la imagen. En las retinografías de GAMMA
# (45 grados) el disco mide alrededor de 0,11 veces el diámetro del campo circular. Para que el
# disco ocupe la misma proporción que en GLEAM, el lado del recorte es DISC_TO_SIDE veces el
# diámetro estimado del disco. Decisión propia; se comprueba con crop_check.png y crop_sheet.jpg.
DISC_FRAC_OF_FOV = 0.11
DISC_TO_SIDE = 5.0

# Correcciones manuales del centro del disco (id -> (x, y) en píxeles de la imagen original) para
# las imágenes en las que falle la detección automática. Se rellenan tras revisar crop_sheet.jpg.
# Revisadas el 6/12: en estas 14 de 200 la detección caía en una arcada vascular o en el halo.
MANUAL_CENTERS: dict[int, tuple[int, int]] = {
    3: (2169, 914), 11: (972, 1000), 42: (972, 1000), 44: (1945, 1020), 52: (1945, 1060),
    62: (972, 952), 70: (1945, 1048), 84: (1960, 1012), 86: (2057, 936), 113: (2057, 1012),
    164: (860, 840), 174: (711, 936), 175: (2169, 840), 197: (1945, 936),
}


# ----------------------------------------------------------------------------------------------
# GLEAM
# ----------------------------------------------------------------------------------------------
def read_label_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV de etiquetas de GLEAM tolerando el BOM y los IDs con o sin ceros ("0961" o "1")."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    return pd.DataFrame({"id": df["id"].astype(int), "grade": df["label"].astype(int)})


def prepare_gleam(src: Path, out: Path) -> pd.DataFrame:
    """Copia las SLO.jpg y escribe gleam/index.csv con la partición oficial (720/240/240).
    Etiqueta binaria: 0 = sin glaucoma (grado 0), 1 = cualquier estadio (grados 1 a 3)."""
    src, out = Path(src), Path(out) / "gleam"
    (out / "images").mkdir(parents=True, exist_ok=True)
    parts = []
    for split in ("train", "val", "test"):
        df = read_label_csv(src / "split" / f"{split}setlabel.csv")
        df["split"] = split
        parts.append(df)
    index = pd.concat(parts, ignore_index=True)
    assert index["id"].is_unique, "Un ID de GLEAM aparece en más de una partición"
    index["label"] = (index["grade"] > 0).astype(int)
    for i in index["id"]:
        Image.open(src / "all_samples" / f"{i:04d}" / "SLO.jpg").convert("RGB") \
             .save(out / "images" / f"{i:04d}.jpg", quality=95)
    index = index.sort_values("id")[["id", "grade", "label", "split"]]
    index.to_csv(out / "index.csv", index=False)
    return index


# ----------------------------------------------------------------------------------------------
# GAMMA: detección automática del disco óptico y recorte
# ----------------------------------------------------------------------------------------------
def fov_mask(rgb: np.ndarray) -> np.ndarray:
    """Máscara del campo circular de la retinografía (fuera es fondo negro)."""
    import cv2
    mask = (rgb[..., 0] > 20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:                                           # quedarse con la región más grande
        mask = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return mask


def detect_disc(rgb: np.ndarray) -> tuple[int, int, float]:
    """Localiza el disco óptico en una retinografía en color, sin máscaras.

    Se trabaja a 512 píxeles de lado y se combinan dos pistas, cada una suavizada a la escala del
    disco y estandarizada (z-score) dentro del campo circular:
    1. Brillo local: el disco es más brillante que lo que le rodea. Se usa la suma de los canales
       rojo y verde menos su media en un entorno grande, para que una zona iluminada en general
       (o el halo verdoso del borde que tienen algunas imágenes) no gane a la papila.
    2. Vasos: los vasos grandes salen del disco, así que allí hay más estructuras finas oscuras.
       Se miden con un black-hat morfológico del canal verde.
    El disco es el máximo de la suma de las dos. Devuelve (x, y, diámetro del campo) en píxeles
    de la imagen original. Puede fallar en imágenes muy oscuras o desenfocadas: por eso se revisan
    todas con crop_sheet.jpg y se pueden corregir a mano con MANUAL_CENTERS.
    """
    import cv2
    h, w = rgb.shape[:2]
    scale = 512 / max(h, w)
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    mask = fov_mask(small)
    ys, xs = np.nonzero(mask)
    fov_d = max(xs.max() - xs.min(), ys.max() - ys.min())
    disc_d = DISC_FRAC_OF_FOV * fov_d
    k = int(0.3 * disc_d) | 1
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0

    bright = small[..., 0].astype(np.float32) + small[..., 1].astype(np.float32)
    m = mask.astype(np.float32)
    local = cv2.GaussianBlur(bright, (0, 0), disc_d / 2)
    background = cv2.GaussianBlur(bright * m, (0, 0), 2 * disc_d) / \
        np.maximum(cv2.GaussianBlur(m, (0, 0), 2 * disc_d), 1e-3)
    contrast = local - background

    green = small[..., 1]
    vessels = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(np.float32)
    vessels[mask == 0] = 0
    vessels = cv2.GaussianBlur(vessels, (0, 0), disc_d / 2)

    z = lambda a: (a - a[inner].mean()) / (a[inner].std() + 1e-6)
    score = z(contrast) + z(vessels)
    score[~inner] = -np.inf
    y, x = np.unravel_index(np.argmax(score), score.shape)
    return int(round(x / scale)), int(round(y / scale)), float(fov_d / scale)


def crop_disc(rgb: np.ndarray, x: int, y: int, side: int) -> np.ndarray:
    """Recorte cuadrado de lado `side` centrado en (x, y); lo que cae fuera se rellena de negro."""
    half = side // 2
    padded = np.pad(rgb, ((half, half), (half, half), (0, 0)))
    return padded[y:y + side, x:x + side]


def gamma_labels(src: Path) -> pd.Series:
    """Grado de las 100 etiquetadas: 0 = non, 1 = early, 2 = mid_advanced (el Excel es one-hot)."""
    xlsx = next((Path(src) / "grading").rglob("glaucoma_grading_training_GT.xlsx"))
    gt = pd.read_excel(xlsx)
    gt.columns = [str(c).strip() for c in gt.columns]
    grade = gt[["non", "early", "mid_advanced"]].to_numpy().argmax(axis=1)
    return pd.Series(grade, index=gt["data"].astype(int))


def prepare_gamma(src: Path, out: Path) -> pd.DataFrame:
    """Recorta las 200 retinografías alrededor del disco y escribe gamma/index.csv."""
    import cv2
    src, out = Path(src), Path(out) / "gamma"
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = gamma_labels(src)
    rows = []
    for sub, labeled in (("train", 1), ("val", 0)):
        for path in sorted((src / "data" / sub).glob("*.jpg")):
            i = int(path.stem)
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            x, y, fov_d = detect_disc(rgb)
            if i in MANUAL_CENTERS:
                x, y = MANUAL_CENTERS[i]
            side = int(round(DISC_TO_SIDE * DISC_FRAC_OF_FOV * fov_d))
            crop = cv2.resize(crop_disc(rgb, x, y, side), (PREP_SIZE, PREP_SIZE),
                              interpolation=cv2.INTER_AREA)
            Image.fromarray(crop).save(out / "images" / f"{i:04d}.jpg", quality=95)
            grade = int(labels[i]) if labeled else -1
            rows.append({"id": i, "labeled": labeled, "grade": grade,
                         "label": int(grade > 0) if labeled else -1,
                         "disc_x": x, "disc_y": y, "side": side, "manual": int(i in MANUAL_CENTERS)})
    index = pd.DataFrame(rows).sort_values("id")
    assert index["labeled"].sum() == len(labels), "Faltan imágenes etiquetadas de GAMMA"
    index.to_csv(out / "index.csv", index=False)
    return index


# ----------------------------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------------------------
def make_folds(gamma_index: pd.DataFrame, k: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Validación cruzada estratificada por grado (0, 1, 2) sobre las imágenes etiquetadas.

    Dentro de cada grado se barajan las imágenes con la semilla fija y se reparten por turnos entre
    los k folds, así cada fold tiene una proporción de grados casi igual (y por tanto también de la
    etiqueta binaria). Se estratifica por grado para que haya tempranos y avanzados en todos.
    """
    rng = np.random.default_rng(seed)
    lab = gamma_index[gamma_index["labeled"] == 1]
    rows, start = [], 0
    for _, group in lab.groupby("grade"):
        ids = rng.permutation(group["id"].to_numpy())
        rows += [(int(i), (start + n) % k) for n, i in enumerate(ids)]
        start = (start + len(ids)) % k              # el siguiente grado sigue el turno: folds más parejos
    return pd.DataFrame(rows, columns=["id", "fold"]).sort_values("id").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Figuras de comprobación
# ----------------------------------------------------------------------------------------------
def crop_check_figure(out: Path, n: int = 8, seed: int = SEED) -> Path:
    """n recortes de GAMMA (arriba) junto a n SLO de GLEAM (abajo): la papila debe verse centrada
    y a una escala parecida en las dos filas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    rng = np.random.default_rng(seed)
    gam = pd.read_csv(out / "gamma" / "index.csv")
    gle = pd.read_csv(out / "gleam" / "index.csv")
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.4))
    for ax, i in zip(axes[0], rng.choice(gam["id"], n, replace=False)):
        ax.imshow(Image.open(out / "gamma" / "images" / f"{i:04d}.jpg"))
        ax.set_title(f"GAMMA {i}", fontsize=8)
    for ax, i in zip(axes[1], rng.choice(gle["id"], n, replace=False)):
        ax.imshow(Image.open(out / "gleam" / "images" / f"{i:04d}.jpg"))
        ax.set_title(f"GLEAM {i}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    path = out / "crop_check.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def crop_sheet(out: Path, cols: int = 20, thumb: int = 96) -> Path:
    """Los 200 recortes de GAMMA en miniatura (orden de ID), para ver de un vistazo si falla alguno."""
    out = Path(out)
    ids = pd.read_csv(out / "gamma" / "index.csv")["id"].tolist()
    rows = int(np.ceil(len(ids) / cols))
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(ids):
        im = Image.open(out / "gamma" / "images" / f"{i:04d}.jpg").resize((thumb, thumb))
        x0, y0 = (k % cols) * thumb, (k // cols) * thumb
        sheet.paste(im, (x0, y0))
        draw.text((x0 + 3, y0 + 2), str(i), fill=(255, 255, 255))
    path = out / "crop_sheet.jpg"
    sheet.save(path, quality=90)
    return path


def main(gleam_src: Path, gamma_src: Path, out: Path) -> None:
    out = Path(out)
    g = prepare_gleam(gleam_src, out)
    print("GLEAM (split, label):", g.groupby(["split", "label"]).size().to_dict())
    t = prepare_gamma(gamma_src, out)
    print("GAMMA (labeled, grade):", t.groupby(["labeled", "grade"]).size().to_dict())
    f = make_folds(t)
    f.to_csv(out / "gamma" / "folds.csv", index=False)
    print("Folds (filas) por grado (columnas):")
    print(f.merge(t, on="id").groupby(["fold", "grade"]).size().unstack().to_string())
    print("Figuras:", crop_check_figure(out), crop_sheet(out))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Uso: python -m src.prep <carpeta GLEAM> <carpeta GAMMA> <carpeta de salida>")
    main(*map(Path, sys.argv[1:]))
