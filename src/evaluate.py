import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score


@torch.no_grad()
def predict(model, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    device = next(model.parameters()).device
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def _auc(y_true, y_prob) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def binary_metrics(y_true, y_prob, thr: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "auc": _auc(y_true, y_prob),
        "acc": float((tp + tn) / cm.sum()),
        "sens": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "spec": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "cm": cm,
    }


def bootstrap_ci(y_true, y_prob, metric: str = "auc", n: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        value = binary_metrics(y_true[idx], y_prob[idx])[metric]
        if not np.isnan(value):
            values.append(value)
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def recovered_fraction(auc: float, auc_lower: float, auc_upper: float) -> float:
    gap = auc_upper - auc_lower
    if gap == 0:
        return float("nan")
    return float((auc - auc_lower) / gap)
