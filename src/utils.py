import csv
import os
import random
from pathlib import Path

import numpy as np
import torch

DRIVE_DIR = Path("/content/drive/MyDrive/APIC")
DATA_DIR = Path("/content/data")
RESULTS_DIR = DRIVE_DIR / "results"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def append_result(row: dict, path: Path = RESULTS_DIR / "results.csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)
