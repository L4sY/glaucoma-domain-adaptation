"""Utilidades comunes: semillas, rutas y guardado de resultados."""
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch

DRIVE_DIR = Path("/content/drive/MyDrive/APIC")
DATA_DIR = Path("/content/data")          # copia local de los datos en cada sesión
RESULTS_DIR = DRIVE_DIR / "results"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fija las semillas de Python, NumPy y PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def append_result(row: dict, path: Path = RESULTS_DIR / "results.csv") -> None:
    """Añade una fila a results.csv, creando el fichero y la cabecera si no existen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)
