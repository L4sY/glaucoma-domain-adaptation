"""Bucle de entrenamiento común a todos los métodos (rol B).

Dos fases (WORKFLOW.md, regla 3):
  - Fase 1, train_source(norm): solo GLEAM con entropía cruzada. Se entrenan layer4, G, F y la
    cabeza; se elige la mejor época con la validación de GLEAM. Una vez por normalización.
  - Fase 2, run(método, norm, fold): carga el modelo de la fase 1, congela la cabeza
    (set_phase2) y entrena el extractor con GLEAM + GAMMA sin etiqueta y las pérdidas del método,
    un número fijo de iteraciones (no hay etiquetas de GAMMA con las que decidir cuándo parar).

Los métodos están en src/methods/ y se registran en METHODS. Cada uno expone
    step(model, batch_src, batch_tgt, p, cfg) -> (pérdida, {nombre: valor})
y, si necesita módulos propios con parámetros (por ejemplo el discriminador de DANN), también
    setup(model, cfg) -> dict[str, nn.Module]
Esos módulos se mueven a la GPU, se entrenan con el mismo optimizador y llegan a step dentro de
cfg["modules"].

SGD con momento 0,9, muestreo equilibrado por lote y precisión mixta en GPU. Hiperparámetros
fijos en DEFAULT_CFG para todos los métodos. Cada ejecución guarda su checkpoint y una fila en
results.csv (en Drive), porque Colab puede desconectarse.
"""
from __future__ import annotations

import copy
import datetime as dt
import os
import subprocess
import time
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import data as data_mod
from .evaluate import binary_metrics, bootstrap_ci, predict
from .methods import coral, dann, gda, source
from .models import build_model, freeze_bn, set_phase2, trainable_parameters
from .utils import RESULTS_DIR, SEED, append_result, set_seed

METHODS = {
    "source": source,
    "oracle": source,
    "coral": coral,
    "dann": dann,
    "gda_a": gda,
    "gda_b": gda,
    "gda_c": gda,
}
ADAPTATION = ("coral", "dann", "gda_a", "gda_b", "gda_c")

DEFAULT_CFG = {
    # Comunes
    "batch_size": 32,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "num_workers": 2,
    "amp": True,                 # precisión mixta (solo con GPU)
    "seed": SEED,
    # Fase 1 (GLEAM)
    "lr_source": 1e-2,
    "epochs_source": 40,
    # Fase 2 (adaptación)
    "lr_adapt": 1e-3,
    "iters_adapt": 1000,
    "train_from": "G",           # "G" o "layer4" (las dos variantes se ejecutan)
    # Oráculo (GAMMA con etiquetas, mismas iteraciones fijas)
    "lr_oracle": 1e-3,
    "iters_oracle": 1000,
    # Pesos de las pérdidas de adaptación (multiplicados por la rampa 0 -> 1)
    "coral_weight": 1.0,
    "dann_weight": 1.0,
    "lr_mult_discriminator": 10.0,   # el discriminador aprende más rápido que el extractor
    # GDA
    "ld_weight": 1.0,       # peso de Ld (regularización de la salida en GAMMA)
    "llr_weight": 1.0,      # peso de Llr (bajo rango)
    "llr_lambda": 0.1,      # lambda de Llr: peso de ||E||_1 frente a ||Z||_*
    "lw_threshold": 0.1,    # la ponderación de la fuente se activa si Llr > umbral (artículo: 0,1)
    # Registro
    "log_every": 50,
    "save_checkpoint": True,
    "autor": os.environ.get("APIC_AUTOR", ""),
    "notas": "",
}

CKPT_DIR = RESULTS_DIR / "checkpoints"


# ----------------------------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------------------------
def make_cfg(cfg: dict | None = None) -> dict:
    """DEFAULT_CFG con los cambios de cfg. Avisa si una clave no existe (suele ser una errata)."""
    out = copy.deepcopy(DEFAULT_CFG)
    for key, value in (cfg or {}).items():
        if key not in DEFAULT_CFG and not key.startswith("_"):
            raise KeyError(f"Clave de configuración desconocida: {key!r}")
        out[key] = value
    return out


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit() -> str:
    """Hash corto del código usado, para saber qué versión dio cada resultado."""
    try:
        here = Path(__file__).resolve().parent
        return subprocess.check_output(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def source_checkpoint(norm: str) -> Path:
    return CKPT_DIR / f"source_{norm}.pt"


def run_checkpoint(method: str, norm: str, fold: int, train_from: str | None) -> Path:
    tf = f"_{train_from}" if train_from else ""
    return CKPT_DIR / f"{method}{tf}_{norm}_fold{fold}.pt"


def _train_mode(model: nn.Module, modules: dict) -> None:
    model.train()
    freeze_bn(model)                       # las BN congeladas no actualizan sus estadísticas
    for m in modules.values():
        m.train()


def _sgd(param_groups: list[dict], cfg: dict, lr: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(param_groups, lr=lr, momentum=cfg["momentum"],
                           weight_decay=cfg["weight_decay"])


def _fit(model: nn.Module, step_fn, method: str, src_iter, tgt_iter, n_iters: int, lr: float,
         cfg: dict, modules: dict | None = None, on_epoch=None) -> list[dict]:
    """Bucle común: n_iters pasos de SGD con la pérdida que devuelve step_fn.

    src_iter da (x_s, y_s); tgt_iter da x_t o es None. p = fracción completada, para la rampa.
    on_epoch(it) se llama cada cfg['_epoch_len'] iteraciones (solo lo usa la fase 1).
    """
    dev = device()
    modules = modules or {}
    groups = [{"params": trainable_parameters(model)}]
    for m in modules.values():
        groups.append({"params": list(m.parameters()), "lr": lr * cfg["lr_mult_discriminator"]})
    opt = _sgd(groups, cfg, lr)
    use_amp = cfg["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cfg = {**cfg, "method": method, "modules": modules}

    log, running, t0 = [], {}, time.time()
    _train_mode(model, modules)
    for it in range(n_iters):
        p = it / max(n_iters - 1, 1)
        x_s, y_s = next(src_iter)
        batch_src = (x_s.to(dev, non_blocking=True), y_s.to(dev, non_blocking=True))
        batch_tgt = next(tgt_iter).to(dev, non_blocking=True) if tgt_iter is not None else None
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            loss, parts = step_fn(model, batch_src, batch_tgt, p, cfg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        for k, v in parts.items():
            running[k] = running.get(k, 0.0) + float(v)
        if (it + 1) % cfg["log_every"] == 0 or it + 1 == n_iters:
            n = cfg["log_every"] if (it + 1) % cfg["log_every"] == 0 else (it + 1) % cfg["log_every"]
            entry = {"iter": it + 1, **{k: v / n for k, v in running.items()}}
            log.append(entry)
            print(f"[{method}] iter {it + 1}/{n_iters}  " +
                  "  ".join(f"{k}={v:.4f}" for k, v in entry.items() if k != "iter") +
                  f"  ({time.time() - t0:.0f} s)")
            running = {}
        if on_epoch is not None and (it + 1) % cfg["_epoch_len"] == 0:
            on_epoch(it + 1)
            _train_mode(model, modules)
    return log


def _forever(loader):
    """Itera un DataLoader sin fin (cada vuelta es una época nueva con su propio barajado)."""
    while True:
        for batch in loader:
            yield batch


def _save(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)                  # así no queda un fichero a medias si Colab se corta


def load_source_model(norm: str, map_location=None) -> nn.Module:
    """Modelo de la fase 1 para una normalización (con G y F)."""
    ckpt = torch.load(source_checkpoint(norm), map_location=map_location or device())
    model = build_model(gf=True, pretrained=False)
    model.load_state_dict(ckpt["model"])
    freeze_bn(model)
    return model.to(map_location or device())


def load_run_model(method: str, norm: str, fold: int, train_from: str | None = None) -> nn.Module:
    """Modelo adaptado de una ejecución de la fase 2 (o el del oráculo), para t-SNE o Grad-CAM.
    Los checkpoints de la fase 2 solo guardan lo que se entrenó; el resto sale de la fase 1."""
    ckpt = torch.load(run_checkpoint(method, norm, fold, train_from), map_location=device())
    model = build_model(gf=True, pretrained=False).to(device()) if method == "oracle" \
        else load_source_model(norm)
    model.load_state_dict(ckpt["model"], strict=method == "oracle")
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------
# Fase 1
# ----------------------------------------------------------------------------------------------
def train_source(norm: str, cfg: dict | None = None) -> Path:
    """Fase 1: entrena en GLEAM solo con Lc (selección con su validación), guarda el checkpoint en
    Drive y devuelve su ruta. Se ejecuta una vez por normalización; su modelo es la cota inferior."""
    cfg = make_cfg(cfg)
    set_seed(cfg["seed"])
    dev = device()
    loaders = data_mod.get_gleam_loaders(norm, cfg["batch_size"], num_workers=cfg["num_workers"],
                                         **_data_kw(cfg))
    model = build_model(gf=True).to(dev)
    epoch_len = len(loaders["train"])
    n_iters = cfg["epochs_source"] * epoch_len
    best = {"auc": -1.0, "epoch": 0, "state": None}
    history = []

    def on_epoch(it):
        y, prob = predict(model, loaders["val"])
        auc = binary_metrics(y, prob)["auc"]
        epoch = it // epoch_len
        history.append({"epoch": epoch, "val_auc": auc})
        print(f"  época {epoch}: AUC validación GLEAM = {auc:.4f}")
        if auc > best["auc"]:
            best.update(auc=auc, epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    log = _fit(model, source.step, "source", _forever(loaders["train"]), None, n_iters,
               cfg["lr_source"], {**cfg, "_epoch_len": epoch_len}, on_epoch=on_epoch)

    model.load_state_dict(best["state"])
    y, prob = predict(model, loaders["test"])
    test = binary_metrics(y, prob)
    print(f"Mejor época {best['epoch']} (AUC val {best['auc']:.4f}); AUC test GLEAM = {test['auc']:.4f}")
    path = source_checkpoint(norm)
    _save({"model": best["state"], "norm": norm, "best_epoch": best["epoch"], "val_auc": best["auc"],
           "gleam_test": {k: v for k, v in test.items() if k != "cm"}, "history": history,
           "log": log, "cfg": _plain(cfg), "commit": git_commit()}, path)
    print("Guardado en", path)
    return path


# ----------------------------------------------------------------------------------------------
# Fase 2 y cotas
# ----------------------------------------------------------------------------------------------
def run(method: str, norm: str, fold: int, cfg: dict | None = None) -> dict:
    """source: evalúa el modelo de la fase 1. oracle: como en la especificación.
    Métodos de adaptación: carga el modelo de la fase 1, llama a set_phase2(model, cfg["train_from"])
    y entrena. Evalúa en el test de GAMMA del fold, guarda el checkpoint en Drive,
    añade una fila a results.csv y devuelve las métricas."""
    if method not in METHODS:
        raise ValueError(f"Método desconocido {method!r}; opciones: {list(METHODS)}")
    cfg = make_cfg(cfg)
    set_seed(cfg["seed"])
    dev = device()
    kw = _data_kw(cfg)
    gamma = data_mod.get_gamma_loaders(norm, fold, cfg["batch_size"], num_workers=cfg["num_workers"], **kw)
    train_from = cfg["train_from"] if method in ADAPTATION else None
    notes = [cfg["notas"]] if cfg["notas"] else []

    if method == "source":
        if not source_checkpoint(norm).exists():
            raise FileNotFoundError(f"Falta la fase 1 de norm={norm!r}: ejecuta train_source({norm!r}).")
        model = load_source_model(norm)

    elif method == "oracle":
        # Cota superior: la misma red, entrenada directamente con las etiquetadas de GAMMA de los
        # otros folds (80 imágenes), número fijo de iteraciones y misma receta que la fase 1.
        model = build_model(gf=True).to(dev)
        _fit(model, source.step, method, _forever(gamma["labeled"]), None, cfg["iters_oracle"],
             cfg["lr_oracle"], cfg)
        if cfg["save_checkpoint"]:
            _save({"model": model.state_dict(), "cfg": _plain(cfg), "commit": git_commit()},
                  run_checkpoint(method, norm, fold, None))

    else:
        model = load_source_model(norm)
        set_phase2(model, train_from)
        mod = METHODS[method]
        modules = mod.setup(model, cfg) if hasattr(mod, "setup") else {}
        modules = {k: m.to(dev) for k, m in modules.items()}
        gleam = data_mod.get_gleam_loaders(norm, cfg["batch_size"], num_workers=cfg["num_workers"], **kw)
        _fit(model, mod.step, method, _forever(gleam["train"]), _forever(gamma["target"]),
             cfg["iters_adapt"], cfg["lr_adapt"], cfg, modules)
        # Comprobación del riesgo de la sección 5.7: ¿la adaptación ha estropeado GLEAM?
        y_v, p_v = predict(model, gleam["val"])
        notes.append(f"gleam_val_auc={binary_metrics(y_v, p_v)['auc']:.4f}")
        if cfg["save_checkpoint"]:
            trained = {n for n, p in model.named_parameters() if p.requires_grad}
            prefixes = tuple({n.rsplit(".", 1)[0] for n in trained})
            state = {k: v for k, v in model.state_dict().items() if k.startswith(prefixes)}
            _save({"model": state, "train_from": train_from, "cfg": _plain(cfg), "commit": git_commit()},
                  run_checkpoint(method, norm, fold, train_from))

    y, prob = predict(model, gamma["test"])
    metrics = binary_metrics(y, prob)
    lo, hi = bootstrap_ci(y, prob, "auc", seed=cfg["seed"])
    row = {
        "fecha": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "autor": cfg["autor"],
        "method": method,
        "train_from": train_from or "",
        "norm": norm,
        "fold": fold,
        "auc": round(metrics["auc"], 4),
        "acc": round(metrics["acc"], 4),
        "sens": round(metrics["sens"], 4),
        "spec": round(metrics["spec"], 4),
        "auc_ci_lo": round(lo, 4),
        "auc_ci_hi": round(hi, 4),
        "seed": cfg["seed"],
        "commit": git_commit(),
        "notas": "; ".join(notes),
    }
    if not cfg.get("_no_results"):
        append_result(row)
    _save_predictions(method, norm, fold, train_from, y, prob, cfg)
    print(f"{method} {train_from or ''} norm={norm} fold={fold}: AUC={row['auc']} "
          f"sens={row['sens']} spec={row['spec']}")
    return {**row, "y_true": y, "y_prob": prob}


def _save_predictions(method, norm, fold, train_from, y, prob, cfg) -> None:
    """Guarda las probabilidades del test, para el bootstrap juntando los 5 folds (F25)."""
    if cfg.get("_no_results"):
        return
    path = RESULTS_DIR / "predictions" / run_checkpoint(method, norm, fold, train_from).with_suffix(".csv").name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.c_[y, prob], delimiter=",", header="y_true,y_prob", comments="", fmt=["%d", "%.6f"])


def _data_kw(cfg: dict) -> dict:
    """Permite probar con otra carpeta de datos (cfg['_data_dir'])."""
    return {"data_dir": cfg["_data_dir"]} if cfg.get("_data_dir") else {}


def _plain(cfg: dict) -> dict:
    """La configuración sin objetos que no se pueden guardar."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()
            if k not in ("modules",) and not callable(v)}


def done_runs(path: Path | None = None) -> set[tuple]:
    """(method, train_from, norm, fold) que ya tienen fila en results.csv."""
    import pandas as pd
    path = path or RESULTS_DIR / "results.csv"
    if not Path(path).exists():
        return set()
    df = pd.read_csv(path, dtype={"train_from": str}).fillna({"train_from": ""})
    return set(zip(df["method"], df["train_from"], df["norm"], df["fold"].astype(int)))


def run_all(methods, norms, folds=range(5), train_froms=("G", "layer4"), cfg: dict | None = None) -> None:
    """Lanza todas las combinaciones que falten (se salta las que ya están en results.csv).

    Si Colab se desconecta, basta con volver a ejecutar la misma celda: sigue por donde iba.
    Si falta la fase 1 de una normalización, se entrena antes (todos los métodos salvo el oráculo
    parten de ella).
    """
    done = done_runs()
    for norm in norms:
        for method in methods:
            if method != "oracle" and not source_checkpoint(norm).exists():
                train_source(norm, cfg)
            variants = train_froms if method in ADAPTATION else ("",)
            for tf in variants:
                for fold in folds:
                    if (method, tf, norm, fold) in done:
                        continue
                    run(method, norm, fold, {**(cfg or {}), **({"train_from": tf} if tf else {})})
