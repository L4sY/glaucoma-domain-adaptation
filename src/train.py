from __future__ import annotations

import copy
import datetime as dt
import os
import subprocess
import time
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
    "batch_size": 32,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "num_workers": 2,
    "amp": True,
    "seed": SEED,

    "lr_source": 1e-2,
    "epochs_source": 40,

    "lr_adapt": 1e-3,
    "iters_adapt": 1000,
    "train_from": "G",
    "lr_oracle": 1e-3,
    "iters_oracle": 1000,

    "coral_weight": 1.0,
    "dann_weight": 1.0,
    "lr_mult_discriminator": 10.0,
    "ld_weight": 1.0,
    "llr_weight": 1.0,
    "llr_lambda": 0.1,
    "lw_threshold": 0.1,

    "log_every": 50,
    "save_checkpoint": True,
    "autor": os.environ.get("APIC_AUTOR", ""),
    "notas": "",
}

CKPT_DIR = RESULTS_DIR / "checkpoints"


def make_cfg(cfg: dict | None = None) -> dict:
    out = copy.deepcopy(DEFAULT_CFG)
    for key, value in (cfg or {}).items():
        if key not in DEFAULT_CFG and not key.startswith("_"):
            raise KeyError(f"Clave de configuración desconocida: {key!r}")
        out[key] = value
    return out


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        return subprocess.check_output(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def source_checkpoint(norm: str) -> Path:
    return CKPT_DIR / f"source_{norm}.pt"


def run_checkpoint(method: str, norm: str, fold: int, train_from: str | None) -> Path:
    suffix = f"_{train_from}" if train_from else ""
    return CKPT_DIR / f"{method}{suffix}_{norm}_fold{fold}.pt"


def _train_mode(model: nn.Module, modules: dict) -> None:
    model.train()
    freeze_bn(model)
    for m in modules.values():
        m.train()


def _fit(model: nn.Module, step_fn, method: str, src_iter, tgt_iter, n_iters: int, lr: float,
         cfg: dict, modules: dict | None = None, on_epoch=None) -> list[dict]:
    dev = device()
    modules = modules or {}
    groups = [{"params": trainable_parameters(model)}]
    for m in modules.values():
        groups.append({"params": list(m.parameters()), "lr": lr * cfg["lr_mult_discriminator"]})
    opt = torch.optim.SGD(groups, lr=lr, momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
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
    while True:
        for batch in loader:
            yield batch


def _save(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_source_model(norm: str, map_location=None) -> nn.Module:
    ckpt = torch.load(source_checkpoint(norm), map_location=map_location or device())
    model = build_model(gf=True, pretrained=False)
    model.load_state_dict(ckpt["model"])
    freeze_bn(model)
    return model.to(map_location or device())


def load_run_model(method: str, norm: str, fold: int, train_from: str | None = None) -> nn.Module:
    ckpt = torch.load(run_checkpoint(method, norm, fold, train_from), map_location=device())
    model = build_model(gf=True, pretrained=False).to(device()) if method == "oracle" \
        else load_source_model(norm)
    model.load_state_dict(ckpt["model"], strict=method == "oracle")
    model.eval()
    return model


def train_source(norm: str, cfg: dict | None = None) -> Path:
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
           "log": log, "cfg": _cfg_to_save(cfg), "commit": git_commit()}, path)
    print("Guardado en", path)
    return path


def _train_oracle(norm: str, fold: int, gamma: dict, cfg: dict) -> nn.Module:
    model = build_model(gf=True).to(device())
    _fit(model, source.step, "oracle", _forever(gamma["labeled"]), None, cfg["iters_oracle"],
         cfg["lr_oracle"], cfg)
    if cfg["save_checkpoint"]:
        _save({"model": model.state_dict(), "cfg": _cfg_to_save(cfg), "commit": git_commit()},
              run_checkpoint("oracle", norm, fold, None))
    return model


def _adapt(method: str, norm: str, fold: int, gamma: dict, cfg: dict, notes: list) -> nn.Module:
    train_from = cfg["train_from"]
    model = load_source_model(norm)
    set_phase2(model, train_from)
    method_module = METHODS[method]
    modules = method_module.setup(model, cfg) if hasattr(method_module, "setup") else {}
    modules = {name: m.to(device()) for name, m in modules.items()}
    gleam = data_mod.get_gleam_loaders(norm, cfg["batch_size"], num_workers=cfg["num_workers"],
                                       **_data_kw(cfg))
    _fit(model, method_module.step, method, _forever(gleam["train"]), _forever(gamma["target"]),
         cfg["iters_adapt"], cfg["lr_adapt"], cfg, modules)

    y_val, p_val = predict(model, gleam["val"])
    notes.append(f"gleam_val_auc={binary_metrics(y_val, p_val)['auc']:.4f}")

    if cfg["save_checkpoint"]:
        trained = {name for name, p in model.named_parameters() if p.requires_grad}
        prefixes = tuple({name.rsplit(".", 1)[0] for name in trained})
        state = {k: v for k, v in model.state_dict().items() if k.startswith(prefixes)}
        _save({"model": state, "train_from": train_from, "cfg": _cfg_to_save(cfg), "commit": git_commit()},
              run_checkpoint(method, norm, fold, train_from))
    return model


def _result_row(method, norm, fold, train_from, metrics, ci, notes, cfg) -> dict:
    lo, hi = ci
    return {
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


def run(method: str, norm: str, fold: int, cfg: dict | None = None) -> dict:
    if method not in METHODS:
        raise ValueError(f"Método desconocido {method!r}; opciones: {list(METHODS)}")
    cfg = make_cfg(cfg)
    set_seed(cfg["seed"])
    gamma = data_mod.get_gamma_loaders(norm, fold, cfg["batch_size"], num_workers=cfg["num_workers"],
                                       **_data_kw(cfg))
    train_from = cfg["train_from"] if method in ADAPTATION else None
    notes = [cfg["notas"]] if cfg["notas"] else []

    if method == "source":
        if not source_checkpoint(norm).exists():
            raise FileNotFoundError(f"Falta la fase 1 de norm={norm!r}: ejecuta train_source({norm!r}).")
        model = load_source_model(norm)
    elif method == "oracle":
        model = _train_oracle(norm, fold, gamma, cfg)
    else:
        model = _adapt(method, norm, fold, gamma, cfg, notes)

    y, prob = predict(model, gamma["test"])
    ci = bootstrap_ci(y, prob, "auc", seed=cfg["seed"])
    row = _result_row(method, norm, fold, train_from, binary_metrics(y, prob), ci, notes, cfg)
    if not cfg.get("_no_results"):
        append_result(row)
    _save_predictions(method, norm, fold, train_from, y, prob, cfg)
    print(f"{method} {train_from or ''} norm={norm} fold={fold}: AUC={row['auc']} "
          f"sens={row['sens']} spec={row['spec']}")
    return {**row, "y_true": y, "y_prob": prob}


def _save_predictions(method, norm, fold, train_from, y, prob, cfg) -> None:
    if cfg.get("_no_results"):
        return
    path = RESULTS_DIR / "predictions" / run_checkpoint(method, norm, fold, train_from).with_suffix(".csv").name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.c_[y, prob], delimiter=",", header="y_true,y_prob", comments="", fmt=["%d", "%.6f"])


def _data_kw(cfg: dict) -> dict:
    return {"data_dir": cfg["_data_dir"]} if cfg.get("_data_dir") else {}


def _cfg_to_save(cfg: dict) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()
            if k != "modules" and not callable(v)}


def done_runs(path: Path | None = None) -> set[tuple]:
    import pandas as pd
    path = path or RESULTS_DIR / "results.csv"
    if not Path(path).exists():
        return set()
    df = pd.read_csv(path, dtype={"train_from": str}).fillna({"train_from": ""})
    return set(zip(df["method"], df["train_from"], df["norm"], df["fold"].astype(int)))


def run_all(methods, norms, folds=range(5), train_froms=("G", "layer4"), cfg: dict | None = None) -> None:
    done = done_runs()
    for norm in norms:
        for method in methods:
            if method != "oracle" and not source_checkpoint(norm).exists():
                train_source(norm, cfg)
            variants = train_froms if method in ADAPTATION else ("",)
            for train_from in variants:
                for fold in folds:
                    if (method, train_from, norm, fold) in done:
                        continue
                    run_cfg = dict(cfg or {})
                    if train_from:
                        run_cfg["train_from"] = train_from
                    run(method, norm, fold, run_cfg)
