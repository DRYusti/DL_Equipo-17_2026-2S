"""Optimización sistemática de hiperparámetros con Keras Tuner (adenda §3).

Reutilizable por las tres arquitecturas. Garantías:
* Solo usa train / internal_val (``DataBundle.training_view``): ni ADM/val ni los
  generadores externos intervienen en la selección.
* Objetivo: F1 macro de validación interna (``val_f1_macro``); ROC-AUC se registra.
* Presupuesto comparable entre arquitecturas (mismo nº de configuraciones y
  épocas por configuración dentro de cada modo: fast / standard / extended).
* EarlyStopping + ReduceLROnPlateau en cada configuración.
* Registro de TODAS las configuraciones (incluidas fallidas o desfavorables).
* Artefactos (§3.7): search_space.json, tuning_config.json, tuning_results.csv,
  best_hyperparameters.json, best_tuned_model.keras, tuning_history.csv.
* Reanudable: si Colab se desconecta, volver a ejecutar continúa la búsqueda.
"""
from __future__ import annotations

import gc
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..common.interfaces import ArchitectureSpec, DataBundle, ResultStore
from ..common.io import get_logger, load_json, save_json
from ..common.seeds import SeedPlan, set_global_seed
from ..data.pipelines import Pipeline
from ..models.common import validate_hparams
from .trainer import epochs_for, train_model

logger = get_logger()


def _append_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def _make_hypermodel(spec: ArchitectureSpec, cfg, bundle: DataBundle, pipeline: Pipeline, out_dir: Path,
                     budget: Dict[str, Any], weights: Optional[str]):
    import keras
    import keras_tuner as kt

    space = cfg.tuning[spec.name]["search_space"]
    tc = cfg.tuning_common
    plan = SeedPlan.from_config(cfg)

    class GenImageHyperModel(kt.HyperModel):
        def __init__(self):
            super().__init__(name=f"{spec.name}_{pipeline.name}")
            self.trial_id = "?"
            best_file = out_dir / "_best_so_far.json"
            self.global_best = load_json(best_file)["value"] if best_file.exists() else -np.inf

        def build(self, hp):
            hparams = spec.define_search_space(hp, space)
            return spec.build(hparams, (*pipeline.size, 3), weights=weights if spec.pretrained else None)

        def fit(self, hp, model, *args, callbacks=None, **kwargs):
            hparams = dict(hp.values)
            hparams = {k: v for k, v in hparams.items() if not k.startswith("tuner/")}
            eps = epochs_for(cfg, spec, budget)
            if "epochs" in kwargs and tc["method"] == "hyperband":   # presupuesto asignado por Hyperband
                total = int(kwargs["epochs"]) - int(kwargs.get("initial_epoch", 0))
                eps = ({"head": max(1, total // 3), "finetune": max(0, total - max(1, total // 3))}
                       if spec.pretrained else {"single": max(1, total)})
            t0 = time.time()
            row = {"trial_id": self.trial_id, "architecture": spec.name, "pipeline": pipeline.name,
                   "is_initial": False, **{f"hp_{k}": v for k, v in hparams.items()}}
            try:
                res = train_model(spec, hparams, bundle, pipeline, plan.tuning, eps, cfg["training"],
                                  cfg["augmentation"], plan.augmentation_seed(plan.tuning),
                                  patience=int(tc["early_stopping_patience"]), model=model,
                                  extra_callbacks=list(callbacks or []),
                                  threshold_mode=tc.get("objective_threshold", "best"),
                                  threshold_strategy="f1_macro", cache_mode=cfg.by_mode(cfg["training"]["cache_mode"]),
                                  cache_root=cfg.cache_root,
                                  progressive_steps=int(cfg.tuning[spec.name].get("finetune", {}).get("progressive_steps", 2)))
            except Exception as err:  # se registra y se propaga para que Keras Tuner marque el trial como fallido
                row.update(status="FAILED", error=f"{type(err).__name__}: {err}", time_s=round(time.time() - t0, 1),
                           traceback=traceback.format_exc(limit=3))
                _append_csv([row], out_dir / "tuning_results.csv")
                raise
            info, hist = res["info"], res["history"]
            row.update(status="COMPLETED", val_f1_macro=info["best_val_f1_macro"],
                       val_roc_auc=info["best_val_roc_auc"], selected_phase=info.get("selected_phase"),
                       best_epoch=info["best_epoch"], epochs_run=info["epochs_run"], time_s=info["train_time_s"],
                       params_total=info["params_total"],
                       val_f1_macro_phase1=info.get("val_f1_macro_phase1"),
                       val_f1_macro_phase2=info.get("val_f1_macro_phase2"))
            _append_csv([row], out_dir / "tuning_results.csv")
            _append_csv(hist.assign(trial_id=self.trial_id).to_dict("records"), out_dir / "tuning_history.csv")
            if info["best_val_f1_macro"] > self.global_best:   # mejor modelo global de la búsqueda
                self.global_best = info["best_val_f1_macro"]
                res["model"].save(out_dir / "best_tuned_model.keras")
                save_json({"value": self.global_best, "trial_id": self.trial_id, "hyperparameters": hparams,
                           "info": info}, out_dir / "_best_so_far.json")
            return {"val_f1_macro": float(info["best_val_f1_macro"]),
                    "val_roc_auc": float(np.nan_to_num(info["best_val_roc_auc"]))}

    return GenImageHyperModel()


def _tuner_class(method: str):
    import keras_tuner as kt
    base = {"bayesian": kt.BayesianOptimization, "hyperband": kt.Hyperband, "random": kt.RandomSearch}[method]

    class TrialAwareTuner(base):  # type: ignore[misc, valid-type]
        def run_trial(self, trial, *args, **kwargs):
            self.hypermodel.trial_id = trial.trial_id
            return super().run_trial(trial, *args, **kwargs)

    return TrialAwareTuner


def run_search(cfg, spec: ArchitectureSpec, bundle: DataBundle, pipeline: Pipeline, store: ResultStore,
               include_initial: bool = True, weights: Optional[str] = "default") -> Dict[str, Any]:
    """Ejecuta (o reanuda) la búsqueda para una arquitectura y un pipeline."""
    import keras
    import keras_tuner as kt

    tc = cfg.tuning_common
    budget = cfg.tuning_budget()
    plan = SeedPlan.from_config(cfg)
    weights = cfg["training"].get("transfer_weights") if weights == "default" else weights
    out_dir = store.tuning_path(spec.name, pipeline.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    view = bundle.training_view().subsample_train(float(cfg.by_mode(tc["train_fraction"])), plan.tuning)
    space = cfg.tuning[spec.name]["search_space"]
    save_json(space, out_dir / "search_space.json")
    tuning_config = {"architecture": spec.name, "pipeline": pipeline.name, "method": tc["method"],
                     "objective": tc["objective"], "objective_threshold": tc.get("objective_threshold", "best"),
                     "secondary_metric": tc["secondary_metric"], "budget": budget, "mode": cfg.mode,
                     "tuning_seed": plan.tuning, "train_fraction": cfg.by_mode(tc["train_fraction"]),
                     "n_train": len(view.train), "n_internal_val": len(view.internal_val),
                     "manifest_version": bundle.manifest_version, "preprocessing": pipeline.describe(),
                     "architecture_preprocessing": spec.preprocessing_description(),
                     "transfer_weights": weights if spec.pretrained else None,
                     "data_used": "solo train + internal_val (sin ADM/val ni generadores externos)",
                     "is_scientific": cfg.is_scientific}
    save_json(tuning_config, out_dir / "tuning_config.json")

    set_global_seed(plan.tuning)
    hm = _make_hypermodel(spec, cfg, view, pipeline, out_dir, budget, weights)
    objective = kt.Objective("val_f1_macro", direction="max")
    common = dict(objective=objective, directory=str(out_dir), project_name="kt", overwrite=False,
                  seed=plan.tuning, max_consecutive_failed_trials=int(tc["max_consecutive_failed_trials"]))
    cls = _tuner_class(tc["method"])
    if tc["method"] == "hyperband":
        tuner = cls(hm, max_epochs=int(budget["hyperband_max_epochs"]), factor=int(budget["hyperband_factor"]),
                    hyperband_iterations=1, **common)
    else:
        tuner = cls(hm, max_trials=int(budget["max_trials"]), **common)
    t0 = time.time()
    tuner.search(epochs=int(budget.get("hyperband_max_epochs", budget["epochs_per_trial"])))
    search_time = time.time() - t0

    # Configuración inicial (mismo presupuesto) para la comparación inicial vs optimizada
    results_path = out_dir / "tuning_results.csv"
    have_initial = results_path.exists() and pd.read_csv(results_path).get("is_initial", pd.Series([])).astype(bool).any()
    if include_initial and not have_initial:
        init = dict(cfg.tuning[spec.name]["initial_hyperparameters"])
        validate_hparams(init, space)
        t1 = time.time()
        res = train_model(spec, init, view, pipeline, plan.tuning, epochs_for(cfg, spec, budget), cfg["training"],
                          cfg["augmentation"], plan.augmentation_seed(plan.tuning),
                          patience=int(tc["early_stopping_patience"]), weights=weights,
                          threshold_mode=tc.get("objective_threshold", "best"),
                          cache_mode=cfg.by_mode(cfg["training"]["cache_mode"]), cache_root=cfg.cache_root,
                          progressive_steps=int(cfg.tuning[spec.name].get("finetune", {}).get("progressive_steps", 2)))
        info = res["info"]
        _append_csv([{"trial_id": "inicial", "architecture": spec.name, "pipeline": pipeline.name, "is_initial": True,
                      **{f"hp_{k}": v for k, v in init.items()}, "status": "COMPLETED",
                      "val_f1_macro": info["best_val_f1_macro"], "val_roc_auc": info["best_val_roc_auc"],
                      "selected_phase": info.get("selected_phase"), "best_epoch": info["best_epoch"],
                      "epochs_run": info["epochs_run"], "time_s": round(time.time() - t1, 1),
                      "params_total": info["params_total"], "val_f1_macro_phase1": info.get("val_f1_macro_phase1"),
                      "val_f1_macro_phase2": info.get("val_f1_macro_phase2")}], results_path)
        _append_csv(res["history"].assign(trial_id="inicial").to_dict("records"), out_dir / "tuning_history.csv")
        del res
        keras.backend.clear_session()
        gc.collect()

    results = pd.read_csv(results_path)
    done = results[(results["status"] == "COMPLETED") & (~results["is_initial"].astype(bool))]
    if done.empty:
        raise RuntimeError(f"Ninguna configuración de {spec.name}/{pipeline.name} terminó correctamente.")
    best_row = done.sort_values(["val_f1_macro", "val_roc_auc"], ascending=False).iloc[0]
    check_search_not_degenerate(done, f"{spec.name}/{pipeline.name}", out_dir)
    best_hp = {k[3:]: _py(best_row[k]) for k in done.columns if k.startswith("hp_") and pd.notna(best_row[k])}
    best = {"architecture": spec.name, "pipeline": pipeline.name, "trial_id": str(best_row["trial_id"]),
            "hyperparameters": best_hp, "val_f1_macro": float(best_row["val_f1_macro"]),
            "val_roc_auc": float(best_row["val_roc_auc"]), "selection": "max val_f1_macro (desempate: val_roc_auc)",
            "selected_with": "internal_val", "n_trials_completed": int(len(done)),
            "n_trials_failed": int((results["status"] == "FAILED").sum()), "search_time_s": round(search_time, 1),
            "manifest_version": bundle.manifest_version, "is_scientific": cfg.is_scientific}
    save_json(best, out_dir / "best_hyperparameters.json")
    results.sort_values("val_f1_macro", ascending=False).to_csv(out_dir / "tuning_ranking.csv", index=False)
    return best


def check_search_not_degenerate(done: pd.DataFrame, label: str, out_dir: Path) -> None:
    """Rechaza una búsqueda inválida (p. ej. hecha sin imágenes en disco): F1 macro <= 0 o ROC-AUC NaN
    en TODAS las configuraciones completadas. En ese caso NO se escribe best_hyperparameters.json."""
    f1 = pd.to_numeric(done["val_f1_macro"], errors="coerce")
    auc = pd.to_numeric(done.get("val_roc_auc", pd.Series(np.nan, index=done.index)), errors="coerce")
    valid = (f1 > 0) & auc.notna()
    if not valid.any():
        raise RuntimeError(
            f"❌ Búsqueda degenerada en {label}: ninguna de las {len(done)} configuraciones tiene val_f1_macro > 0 "
            "con ROC-AUC definido (típico de entrenar sin imágenes en disco). No se congelan hiperparámetros. "
            f"Acción: borra {out_dir} y vuelve a ejecutar la búsqueda con las imágenes del manifiesto restauradas.")


def is_degenerate_best(best: Dict[str, Any]) -> bool:
    f1, auc = best.get("val_f1_macro"), best.get("val_roc_auc")
    try:
        return not (float(f1) > 0) or auc is None or not np.isfinite(float(auc))
    except (TypeError, ValueError):
        return True


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        f = float(v)
        return int(f) if f.is_integer() and abs(f) >= 1 else f
    return v


def load_best_hyperparameters(store: ResultStore, arch: str, pipeline: str, space: Dict[str, Any]) -> Dict[str, Any]:
    """Hiperparámetros congelados para los entrenamientos definitivos (sin repetir la búsqueda)."""
    path = store.tuning_path(arch, pipeline) / "best_hyperparameters.json"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero la búsqueda (notebook del integrante).")
    best = load_json(path)
    if is_degenerate_best(best):
        raise RuntimeError(
            f"❌ {path} proviene de una búsqueda degenerada (val_f1_macro={best.get('val_f1_macro')}, "
            f"val_roc_auc={best.get('val_roc_auc')}). No se usan esos hiperparámetros. "
            f"Acción: borra la carpeta {path.parent} (y las réplicas entrenadas con ella) y repite la búsqueda.")
    hp = best["hyperparameters"]
    for k, spec in space.items():   # tipos exactos (los CSV convierten enteros en float)
        if spec["type"] == "int":
            hp[k] = int(hp[k])
        elif spec["type"] == "choice":
            vals = spec["values"]
            match = [v for v in vals if str(v) == str(hp[k]) or (isinstance(v, (int, float)) and
                                                                    not isinstance(hp[k], str) and float(v) == float(hp[k]))]
            hp[k] = match[0] if match else hp[k]
        else:
            hp[k] = float(hp[k])
    validate_hparams(hp, space)
    return hp
