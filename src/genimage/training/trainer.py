"""Entrenamiento, fine-tuning en dos fases e inferencia (interfaz común; módulos 2-4).

* ``train_model``: entrena un modelo con un conjunto de hiperparámetros sobre
  train / internal_val. CNN: una fase. Transferencia: Fase 1 (cabeza, extractor
  congelado) + Fase 2 (descongelamiento progresivo, BN congeladas). Se conserva
  el mejor estado en validación interna ENTRE ambas fases y se registra el
  rendimiento antes y después del fine-tuning.
* ``train_final``: entrenamiento definitivo con hiperparámetros congelados para
  una semilla; selecciona el umbral en internal_val, predice las pruebas y guarda
  todos los artefactos (modelo + preprocessing.json + predicciones + run_info).
* ``predict_frame``: inferencia trazable (image_id ↔ etiqueta ↔ score ↔ pred).
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..common.contracts import PREDICTION_COLUMNS, assert_train_side_only
from ..common.env import library_versions
from ..common.interfaces import ArchitectureSpec, DataBundle, ResultStore
from ..common.io import get_logger, save_json
from ..common.seeds import SeedPlan, set_global_seed
from ..data import dataset as dsmod
from ..data.augment import build_augmenter
from ..data.pipelines import Pipeline
from ..evaluation.metrics import compute_metrics
from ..evaluation.thresholds import select_threshold
from ..models.common import compile_binary, count_params, progressive_schedule, unfreeze_blocks

logger = get_logger()


# ------------------------------------------------------------------ callback de validación
def _make_val_callback_class():
    import keras

    class ValidationMetricsCallback(keras.callbacks.Callback):
        """Calcula F1 macro y ROC-AUC en internal_val al final de cada época, los añade a
        ``logs`` (para EarlyStopping / Keras Tuner) y guarda en memoria los pesos del
        mejor estado. Una misma instancia se reutiliza en todas las fases => el mejor
        checkpoint se elige ENTRE fases."""

        def __init__(self, val_ds, labels: np.ndarray, threshold_mode: str = "best",
                     strategy: str = "f1_macro"):
            super().__init__()
            self.val_ds = val_ds
            self.labels = labels
            self.threshold_mode = threshold_mode
            self.strategy = strategy
            self.best_value = -np.inf
            self.best_weights = None
            self.best_epoch = -1
            self.best_phase = ""
            self.phase = ""
            self.phase_best: Dict[str, float] = {}
            self.records: List[Dict[str, Any]] = []
            self._epoch_offset = 0
            self.diverged_phases: List[str] = []

        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}
            loss = logs.get("loss")
            scores, idx = (np.zeros(0), np.zeros(0, int))
            loss_v = _f(loss)
            loss_bad = isinstance(loss_v, float) and not np.isfinite(loss_v)
            if not loss_bad:
                scores, idx = predict_scores(self.model, self.val_ds)
            if loss_bad or not np.all(np.isfinite(scores)):
                # Pérdida/pesos NaN o inf (p. ej. TerminateOnNaN cortó la época): no se evalúa ni se
                # guarda este estado; la fase se marca como divergente y el entrenamiento se detiene.
                logger.warning("Fase '%s', época %d: pérdida o predicciones no finitas (NaN/inf). "
                               "Se descarta este estado y se conserva el mejor anterior.", self.phase, epoch + 1)
                if self.phase not in self.diverged_phases:
                    self.diverged_phases.append(self.phase)
                logs["val_f1_macro"] = 0.0
                self.records.append({"phase": self.phase, "epoch": epoch + 1, "diverged": True,
                                     **{k: _f(v) for k, v in logs.items()}})
                self.model.stop_training = True
                return
            y = self.labels[idx]
            if self.threshold_mode == "best":
                thr, _ = select_threshold(y, scores, self.strategy)
            else:
                thr = 0.5
            m = compute_metrics(y, scores, thr)
            f1 = 0.0 if not np.isfinite(m["f1_macro"]) else m["f1_macro"]
            logs["val_f1_macro"] = f1
            logs["val_roc_auc"] = m["roc_auc"]
            logs["val_threshold"] = thr
            logs["val_balanced_accuracy"] = m["balanced_accuracy"]
            rec = {"phase": self.phase, "epoch": epoch + 1, **{k: _f(v) for k, v in logs.items()}}
            try:
                rec["learning_rate"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
            except Exception:  # noqa: BLE001 - solo informativo
                pass
            self.records.append(rec)
            self.phase_best[self.phase] = max(self.phase_best.get(self.phase, -np.inf), f1)
            if f1 > self.best_value:
                self.best_value = f1
                self.best_weights = self.model.get_weights()
                self.best_epoch = len(self.records)
                self.best_phase = self.phase
                self.best_auc = m["roc_auc"]

    return ValidationMetricsCallback


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def predict_scores(model, ds_with_index) -> Tuple[np.ndarray, np.ndarray]:
    """Scores de ai=1 y el índice de fila de cada uno (las imágenes ilegibles ya fueron excluidas)."""
    scores, idx = [], []
    for xb, _, ib in ds_with_index:
        scores.append(np.asarray(model(xb, training=False), dtype=np.float32).ravel())
        idx.append(np.asarray(ib).ravel())
    if not scores:
        return np.zeros(0, np.float32), np.zeros(0, np.int64)
    return np.concatenate(scores).astype(float), np.concatenate(idx).astype(int)


# ------------------------------------------------------------------ entrenamiento
def _callbacks(cfg_train: Dict[str, Any], patience: int, extra: Optional[List] = None):
    import keras
    cbs = [keras.callbacks.EarlyStopping(monitor="val_f1_macro", mode="max", patience=patience,
                                         restore_best_weights=False, verbose=0),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=cfg_train["reduce_lr_factor"],
                                             patience=cfg_train["reduce_lr_patience"],
                                             min_lr=float(cfg_train.get("min_lr", 1e-7)), verbose=0),
           keras.callbacks.TerminateOnNaN()]
    return cbs + list(extra or [])


def train_model(spec: ArchitectureSpec, hparams: Dict[str, Any], bundle: DataBundle, pipeline: Pipeline,
                seed: int, epochs: Dict[str, int], train_cfg: Dict[str, Any], aug_params: Dict[str, Any],
                aug_seed: int, patience: int, weights: Optional[str] = None, model=None,
                extra_callbacks: Optional[List] = None, threshold_mode: str = "best",
                threshold_strategy: str = "f1_macro", cache_mode: str = "none",
                cache_root: Optional[Path] = None, progressive_steps: int = 2, verbose: int = 0) -> Dict[str, Any]:
    """Entrena y devuelve {'model', 'history', 'info'} con el mejor estado de internal_val cargado.

    ``epochs``: {'single': n} para la CNN o {'head': n1, 'finetune': n2} para transferencia."""
    import keras
    col = f"split_{bundle.experiment}"
    assert_train_side_only(pd.concat([bundle.train, bundle.internal_val]), col)
    set_global_seed(seed)
    bs = int(hparams.get("batch_size", train_cfg.get("batch_size", 32)))
    aug = build_augmenter(aug_params, aug_seed)            # instancia NUEVA por entrenamiento
    common = dict(pipeline=pipeline, preprocess=spec.preprocess, data_root=bundle.data_root,
                  cache_mode=cache_mode, cache_root=cache_root, manifest_version=bundle.manifest_version)
    train_ds = dsmod.make_dataset(bundle.train, name=f"{bundle.experiment}_train", batch_size=bs, training=True,
                                  shuffle_seed=seed, augmenter=aug, **common)
    val_ds = dsmod.make_dataset(bundle.internal_val, name=f"{bundle.experiment}_internal_val", batch_size=bs,
                                **common)
    val_idx_ds = dsmod.make_dataset(bundle.internal_val, name=f"{bundle.experiment}_internal_val", batch_size=bs,
                                    with_index=True, **common)
    y_val = bundle.internal_val["label"].values.astype(int)
    class_weight = None
    counts = bundle.train["label"].value_counts()
    if counts.min() > 0 and counts.max() / counts.min() > 1.05:
        n = len(bundle.train)
        class_weight = {int(k): float(n / (2 * v)) for k, v in counts.items()}

    if model is None:
        model = spec.build(hparams, (*pipeline.size, 3), weights=weights if spec.pretrained else None)
    vcb = _make_val_callback_class()(val_idx_ds, y_val, threshold_mode, threshold_strategy)
    t0 = time.time()
    info: Dict[str, Any] = {"architecture": spec.name, "params_total": int(model.count_params())}

    def _fit(n_epochs: int, phase: str, lr: float):
        if n_epochs <= 0:
            return
        compile_binary(model, hparams["optimizer"], lr)  # recompilar tras cambiar 'trainable'
        vcb.phase = phase
        start = len(vcb.records)
        model.fit(train_ds, validation_data=val_ds, epochs=start + n_epochs, initial_epoch=start,
                  callbacks=[vcb] + _callbacks(train_cfg, patience, extra_callbacks), class_weight=class_weight,
                  verbose=verbose)
        if phase in vcb.diverged_phases:
            if vcb.best_weights is None:
                raise RuntimeError(
                    f"❌ El entrenamiento divergió (pérdida NaN/inf) en la fase '{phase}' antes de tener una época "
                    "válida. Causa típica: learning rate demasiado alto para estos hiperparámetros o inestabilidad "
                    "numérica (precisión mixta). No se guardan resultados de esta réplica.")
            model.set_weights(vcb.best_weights)   # vuelve al último estado válido (mejor de internal_val)
            logger.warning("Fase '%s' divergió: se restauran los pesos del mejor estado (fase '%s', época %d) "
                           "y no se ejecutan más fases.", phase, vcb.best_phase, vcb.best_epoch)

    if not spec.pretrained:
        info["trainable_params"] = count_params(model.trainable_weights)
        _fit(int(epochs["single"]), "unica", float(hparams["learning_rate"]))
    else:
        info["trainable_params_phase1"] = count_params(model.trainable_weights)
        _fit(int(epochs["head"]), "fase1_cabeza", float(hparams["head_learning_rate"]))
        info["val_f1_macro_phase1"] = vcb.phase_best.get("fase1_cabeza", float("nan"))
        n_blocks = int(hparams.get("unfreeze_blocks", 0))
        sched = progressive_schedule(n_blocks, progressive_steps, int(epochs.get("finetune", 0)))
        if sched and vcb.best_weights is not None:
            model.set_weights(vcb.best_weights)   # el fine-tuning parte del mejor estado de la fase 1
        groups = spec.block_groups(model)
        info["n_blocks_available"] = len(groups)
        for k, stage in enumerate(sched, start=1):
            if vcb.diverged_phases:
                break   # una fase anterior divergió: se conserva el mejor estado válido
            stats = unfreeze_blocks(model, groups, stage["blocks"])
            info[f"finetune_stage{k}"] = {**stage, **stats, "trainable_params": count_params(model.trainable_weights)}
            _fit(stage["epochs"], f"fase2_finetune_{k}", float(hparams["finetune_learning_rate"]))
        ft = [v for p, v in vcb.phase_best.items() if p.startswith("fase2")]
        info["val_f1_macro_phase2"] = max(ft) if ft else float("nan")
        info["finetune_gain_f1_macro"] = (info["val_f1_macro_phase2"] - info["val_f1_macro_phase1"]) if ft else float("nan")
    info["train_time_s"] = round(time.time() - t0, 1)
    info["diverged_phases"] = list(vcb.diverged_phases)   # trazabilidad: fases cortadas por NaN/inf
    if vcb.best_weights is None:
        raise RuntimeError("El entrenamiento no produjo ninguna época válida (¿pérdida NaN?). Reduce el learning rate.")
    model.set_weights(vcb.best_weights)
    info.update(best_val_f1_macro=float(vcb.best_value), best_val_roc_auc=_f(getattr(vcb, "best_auc", np.nan)),
                best_epoch=int(vcb.best_epoch), selected_phase=vcb.best_phase, epochs_run=len(vcb.records))
    hist = pd.DataFrame(vcb.records)
    return {"model": model, "history": hist, "info": info}


def epochs_for(cfg, spec: ArchitectureSpec, budget: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    if budget is not None:
        if spec.pretrained:
            return {"head": int(budget["epochs_head"]), "finetune": int(budget["epochs_finetune"])}
        return {"single": int(budget["epochs_per_trial"])}
    t = cfg["training"]
    if spec.pretrained:
        return {"head": int(cfg.by_mode(t["epochs_head"])), "finetune": int(cfg.by_mode(t["epochs_finetune"]))}
    return {"single": int(cfg.by_mode(t["epochs"]))}


# ------------------------------------------------------------------ inferencia
def predict_frame(model, spec: ArchitectureSpec, df: pd.DataFrame, pipeline: Pipeline, data_root: Path,
                  meta: Dict[str, Any], threshold: float, eval_set: str, split: str, batch_size: int = 64,
                  manifest_version: str = "nov") -> pd.DataFrame:
    """Predicciones con el contrato PREDICTION_COLUMNS (asociación image_id↔label↔score↔pred)."""
    ds = dsmod.make_dataset(df, pipeline=pipeline, preprocess=spec.preprocess, data_root=data_root,
                            name=f"pred_{eval_set}", batch_size=batch_size, with_index=True,
                            manifest_version=manifest_version)
    scores, idx = predict_scores(model, ds)
    rows = df.iloc[idx]
    out = pd.DataFrame({
        "image_id": rows["image_id"].values, "experiment": meta["experiment"], "architecture": spec.name,
        "pipeline": pipeline.name, "seed": int(meta["seed"]), "eval_set": eval_set, "split": split,
        "generator": rows["generator"].values, "label": rows["label"].values.astype(int),
        "score_ai": np.clip(scores, 0.0, 1.0), "threshold": float(threshold),
        "pred": (scores >= threshold).astype(int), "is_synthetic": False, "manifest_version": manifest_version})
    return out[list(PREDICTION_COLUMNS)]


# ------------------------------------------------------------------ entrenamiento definitivo
def train_final(cfg, spec: ArchitectureSpec, hparams: Dict[str, Any], bundle: DataBundle, pipeline: Pipeline,
                seed: int, store: ResultStore, tuning_source: str = "", verbose: int = 0,
                skip_if_done: bool = True) -> Dict[str, Any]:
    """Entrena con hiperparámetros congelados y guarda todos los artefactos de la réplica."""
    import keras
    out = store.run_path(bundle.experiment, spec.name, pipeline.name, seed)
    if skip_if_done and (out / "run_info.json").exists():
        from ..common.io import load_json
        prev = load_json(out / "run_info.json")
        m = prev.get("internal_val_metrics") or {}
        f1, auc = m.get("f1_macro"), m.get("roc_auc")
        bad = f1 is None or not float(f1) > 0 or auc is None or not np.isfinite(float(auc))
        if bad:
            raise RuntimeError(
                f"❌ La réplica guardada en {out} es inválida (load_failures={prev.get('load_failures')}, "
                f"f1_macro={f1}, roc_auc={auc}). No se reutiliza. Acción: borra esa carpeta y vuelve a ejecutar.")
        logger.info("Réplica ya completada: %s", out)
        return prev
    out.mkdir(parents=True, exist_ok=True)
    plan = SeedPlan.from_config(cfg)
    dsmod.reset_failures()
    tcfg = cfg["training"]
    res = train_model(spec, hparams, bundle.training_view(), pipeline, seed, epochs_for(cfg, spec), tcfg,
                      cfg["augmentation"], plan.augmentation_seed(seed),
                      patience=int(cfg.by_mode(tcfg["early_stopping_patience"])),
                      weights=tcfg.get("transfer_weights"), threshold_strategy=cfg["evaluation"]["threshold_strategy"],
                      cache_mode=cfg.by_mode(tcfg["cache_mode"]), cache_root=cfg.cache_root,
                      progressive_steps=int(cfg.tuning[spec.name].get("finetune", {}).get("progressive_steps", 2)),
                      verbose=verbose)
    model, hist, info = res["model"], res["history"], res["info"]
    meta = {"experiment": bundle.experiment, "seed": seed}
    common = dict(pipeline=pipeline, data_root=bundle.data_root, manifest_version=bundle.manifest_version)
    # Umbral: SOLO internal_val
    val_pred = predict_frame(model, spec, bundle.internal_val, meta=meta, threshold=0.5, eval_set="internal_val",
                             split="internal_val", **common)
    strategy = cfg["evaluation"]["threshold_strategy"]
    thr, curve = select_threshold(val_pred["label"].values, val_pred["score_ai"].values, strategy)
    val_pred["threshold"] = thr
    val_pred["pred"] = (val_pred["score_ai"] >= thr).astype(int)
    store.save_predictions(val_pred, out / "predictions_internal_val.csv")
    curve.to_csv(out / "threshold_curve_internal_val.csv", index=False)
    for eval_set, df in bundle.tests.items():
        split = df[f"split_{bundle.experiment}"].iloc[0]
        p = predict_frame(model, spec, df, meta=meta, threshold=thr, eval_set=eval_set, split=split, **common)
        store.save_predictions(p, out / f"predictions_{eval_set}.csv")
    # Artefactos
    model.save(out / "model.keras")
    preprocessing = {**pipeline.describe(), "architecture_preprocessing": spec.preprocessing_description(),
                     "manifest_version": bundle.manifest_version, "label_map": {"nature": 0, "ai": 1},
                     "threshold": thr, "threshold_strategy": strategy, "threshold_source": "internal_val"}
    save_json(preprocessing, out / "preprocessing.json")
    save_json(hparams, out / "hyperparameters.json")
    hist.to_csv(out / "history.csv", index=False)
    failures = list(dsmod.LOAD_FAILURES)
    if failures:
        pd.DataFrame(failures).to_csv(out / "load_failures.csv", index=False)
    val_m = compute_metrics(val_pred["label"], val_pred["score_ai"], thr)
    run_info = {
        "experiment": bundle.experiment, "architecture": spec.name, "pipeline": pipeline.name, "seed": seed,
        "hyperparameters": hparams, "tuning_source": tuning_source, "manifest_version": bundle.manifest_version,
        "preprocessing": preprocessing, "threshold": thr, "threshold_strategy": strategy,
        "internal_val_metrics": val_m, "load_failures": len(failures), "is_scientific": cfg.is_scientific,
        "mode": cfg.mode, "versions": library_versions(), "transfer_weights": tcfg.get("transfer_weights")
        if spec.pretrained else None, "eval_sets": list(bundle.tests), **info,
        "params_total": int(model.count_params()), "model_size_mb": round((out / "model.keras").stat().st_size / 1e6, 2),
    }
    save_json(run_info, out / "run_info.json")
    del model
    keras.backend.clear_session()
    gc.collect()
    return run_info
