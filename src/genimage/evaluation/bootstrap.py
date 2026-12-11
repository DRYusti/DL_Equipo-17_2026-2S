"""Intervalos de confianza bootstrap (95 %) y bootstrap PAREADO entre condiciones (adenda §4).

Remuestreo estratificado por clase (mantiene la proporción ai/nature de cada
conjunto). El bootstrap pareado remuestrea las MISMAS imágenes para las dos
condiciones comparadas, de modo que la variabilidad de la muestra de prueba se
cancela en la diferencia.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import compute_metrics, primary_metrics

DEFAULT_METRICS = ("f1_macro", "roc_auc", "balanced_accuracy")


def _metric_fn(metrics):
    """Usa la versión rápida si solo se piden métricas principales."""
    return primary_metrics if set(metrics) <= set(DEFAULT_METRICS) else compute_metrics


def _strat_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for lab in (0, 1):
        pos = np.flatnonzero(y == lab)
        if len(pos):
            parts.append(rng.choice(pos, size=len(pos), replace=True))
    return np.concatenate(parts)


def bootstrap_ci(y: Sequence[int], s: Sequence[float], threshold: float, n_iter: int = 1000, seed: int = 0,
                 level: float = 0.95, metrics: Sequence[str] = DEFAULT_METRICS) -> Dict[str, Dict[str, float]]:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    point = compute_metrics(y, s, threshold)
    samples = {m: [] for m in metrics}
    fn = _metric_fn(metrics)
    for _ in range(n_iter):
        idx = _strat_indices(y, rng)
        mm = fn(y[idx], s[idx], threshold)
        for m in metrics:
            samples[m].append(mm[m])
    a = (1 - level) / 2
    out = {}
    for m in metrics:
        arr = np.asarray(samples[m], dtype=float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.quantile(arr, [a, 1 - a]) if len(arr) else (np.nan, np.nan))
        out[m] = {"value": point[m], "ci_low": float(lo), "ci_high": float(hi), "n_boot": int(len(arr))}
    return out


def paired_bootstrap(y: Sequence[int], s_a: Sequence[float], thr_a: float, s_b: Sequence[float], thr_b: float,
                     n_iter: int = 1000, seed: int = 0, level: float = 0.95,
                     metrics: Sequence[str] = DEFAULT_METRICS) -> Dict[str, Dict[str, float]]:
    """Diferencia B - A con IC pareado y p-valor bilateral aproximado (proporción de signo)."""
    y = np.asarray(y).astype(int)
    s_a, s_b = np.asarray(s_a, float), np.asarray(s_b, float)
    if not (len(y) == len(s_a) == len(s_b)):
        raise ValueError("El bootstrap pareado requiere las mismas imágenes en ambas condiciones.")
    rng = np.random.default_rng(seed)
    pa, pb = compute_metrics(y, s_a, thr_a), compute_metrics(y, s_b, thr_b)
    diffs = {m: [] for m in metrics}
    fn = _metric_fn(metrics)
    for _ in range(n_iter):
        idx = _strat_indices(y, rng)
        ma, mb = fn(y[idx], s_a[idx], thr_a), fn(y[idx], s_b[idx], thr_b)
        for m in metrics:
            diffs[m].append(mb[m] - ma[m])
    a = (1 - level) / 2
    out = {}
    for m in metrics:
        d = np.asarray(diffs[m], float)
        d = d[np.isfinite(d)]
        if not len(d):
            out[m] = {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
            continue
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        lo, hi = np.quantile(d, [a, 1 - a])
        out[m] = {"diff": pb[m] - pa[m], "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(1.0, p))}
    return out


def align_pair(pred_a: pd.DataFrame, pred_b: pd.DataFrame) -> pd.DataFrame:
    """Une dos tablas de predicciones por image_id (mismo conjunto de prueba)."""
    m = pred_a[["image_id", "label", "score_ai", "threshold"]].merge(
        pred_b[["image_id", "label", "score_ai", "threshold"]], on="image_id", suffixes=("_a", "_b"))
    if not (m["label_a"] == m["label_b"]).all():
        raise ValueError("Etiquetas distintas para la misma imagen: revisa el manifiesto.")
    if len(m) != len(pred_a) or len(m) != len(pred_b):
        raise ValueError("Los conjuntos de prueba no coinciden (comparación no pareada).")
    return m
