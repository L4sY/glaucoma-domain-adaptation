from pathlib import Path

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


def prediction_file(pred_dir, method: str, norm: str, fold: int, train_from: str = ""):
    suffix = f"_{train_from}" if train_from else ""
    return Path(pred_dir) / f"{method}{suffix}_{norm}_fold{fold}.csv"


def pooled_predictions(pred_dir, method: str, norm: str, train_from: str = "",
                       folds=range(5)) -> tuple[np.ndarray, np.ndarray, list[float]]:
    ys, probs, fold_aucs = [], [], []
    for fold in folds:
        data = np.loadtxt(prediction_file(pred_dir, method, norm, fold, train_from),
                          delimiter=",", skiprows=1, ndmin=2)
        ys.append(data[:, 0].astype(int))
        probs.append(data[:, 1])
        fold_aucs.append(_auc(ys[-1], probs[-1]))
    return np.concatenate(ys), np.concatenate(probs), fold_aucs


def final_table(pred_dir, configs, upper=("oracle", "", "none"), n_boot: int = 1000,
                seed: int = 42):
    import pandas as pd
    pooled = {}

    def get(cfg):
        if cfg not in pooled:
            method, train_from, norm = cfg
            pooled[cfg] = pooled_predictions(pred_dir, method, norm, train_from)
        return pooled[cfg]

    auc_upper = _auc(*get(upper)[:2])
    rows = []
    for method, train_from, norm in configs:
        y, prob, fold_aucs = get((method, train_from, norm))
        m = binary_metrics(y, prob)
        row = {"method": method, "train_from": train_from, "norm": norm, "n": len(y)}
        for metric in ("auc", "sens", "spec"):
            lo, hi = bootstrap_ci(y, prob, metric, n=n_boot, seed=seed)
            row.update({metric: m[metric], f"{metric}_lo": lo, f"{metric}_hi": hi})
        row["acc"] = m["acc"]
        row["auc_folds_mean"] = float(np.mean(fold_aucs))
        row["auc_folds_std"] = float(np.std(fold_aucs, ddof=1))
        auc_lower = _auc(*get(("source", "", norm))[:2])
        row["recuperado"] = recovered_fraction(m["auc"], auc_lower, auc_upper)
        rows.append(row)
    return pd.DataFrame(rows)


def format_table(df, decimals: int = 3):
    import pandas as pd
    f = f"{{:.{decimals}f}}"
    out = pd.DataFrame({
        "Método": df["method"],
        "Fase 2": df["train_from"].replace("", "—"),
        "Norm.": df["norm"],
    })
    for metric, name in (("auc", "AUC"), ("sens", "Sens."), ("spec", "Espec.")):
        out[name] = [f"{f.format(v)} [{f.format(lo)}, {f.format(hi)}]"
                     for v, lo, hi in zip(df[metric], df[f"{metric}_lo"], df[f"{metric}_hi"])]
    out["AUC folds"] = [f"{f.format(m)} ± {f.format(s)}"
                        for m, s in zip(df["auc_folds_mean"], df["auc_folds_std"])]
    out["Recuperado"] = df["recuperado"].map(lambda v: "—" if np.isnan(v) else f.format(v))
    return out
