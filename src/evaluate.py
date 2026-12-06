"""Evaluación (rol B).

- Predicción sobre un DataLoader.
- AUC, exactitud, sensibilidad, especificidad, matriz de confusión.
- Intervalos de confianza al 95 % por bootstrap.
- Fracción recuperada entre la cota inferior y la superior.

Convención: clase 1 = glaucoma (positivo), clase 0 = sin glaucoma (negativo).
"""
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score


@torch.no_grad()
def predict(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """(y_true, y_prob de glaucoma) sobre todo el loader. El loader debe dar (x, y)."""
    model.eval()
    device = next(model.parameters()).device
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def _auc(y_true, y_prob) -> float:
    """AUC, o NaN si solo hay una clase (no se puede calcular)."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def binary_metrics(y_true, y_prob, thr: float = 0.5) -> dict:
    """auc, acc, sens, spec y cm (matriz de confusión [[TN, FP], [FN, TP]]) con umbral thr.

    - sensibilidad = TP / (TP + FN): de los que tienen glaucoma, cuántos detectamos.
    - especificidad = TN / (TN + FP): de los sanos, cuántos dejamos como sanos.
    El umbral se fija en 0,5 y no se ajusta con GAMMA (regla 1 de WORKFLOW.md).
    """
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
    """Intervalo de confianza (1 - alpha) por bootstrap de percentiles.

    Se remuestrean las imágenes con reemplazo n veces, se recalcula la métrica en cada muestra
    y el intervalo son los percentiles 2,5 y 97,5. Con ~20 imágenes por fold el intervalo será
    ancho: eso es información, no un error (por eso conviene juntar las predicciones de los 5 folds).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        value = binary_metrics(y_true[idx], y_prob[idx])[metric]
        if not np.isnan(value):            # muestras con una sola clase no dan AUC
            values.append(value)
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def recovered_fraction(auc: float, auc_lower: float, auc_upper: float) -> float:
    """Qué parte de la distancia entre la cota inferior (sin adaptar) y la superior (oráculo)
    recupera un método: 0 = igual que no adaptar, 1 = igual que el oráculo.
    Puede ser negativa (el método empeora) o mayor que 1 (supera al oráculo)."""
    gap = auc_upper - auc_lower
    if gap == 0:
        return float("nan")
    return float((auc - auc_lower) / gap)
