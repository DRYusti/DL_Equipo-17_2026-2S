"""Selección de umbral EXCLUSIVAMENTE con validación interna (adenda §4).

Estrategias: ``f1_macro`` (maximiza F1 macro) o ``youden`` (maximiza J = TPR - FPR).
El umbral elegido se aplica sin cambios a ADM/val y a todos los generadores externos.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import compute_metrics


def threshold_curve(y: Sequence[int], s: Sequence[float], grid: Optional[np.ndarray] = None) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if grid is None:
        uniq = np.unique(s)
        grid = uniq if len(uniq) <= 512 else np.quantile(s, np.linspace(0, 1, 513))
        grid = np.unique(np.concatenate([grid, [0.5]]))
    grid = np.asarray(grid, dtype=float)
    # Vectorizado: pred = s >= t para cada umbral de la rejilla
    pred = s[None, :] >= grid[:, None]
    pos, neg = (y == 1), (y == 0)
    tp = (pred & pos).sum(1).astype(float)
    fp = (pred & neg).sum(1).astype(float)
    fn = pos.sum() - tp
    tn = neg.sum() - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        f1p = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1n = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return pd.DataFrame({"threshold": grid, "f1_macro": (f1p + f1n) / 2, "youden": recall + spec - 1,
                         "precision": prec, "recall": recall, "specificity": spec,
                         "balanced_accuracy": (recall + spec) / 2})


def select_threshold(y_val: Sequence[int], s_val: Sequence[float], strategy: str = "f1_macro") -> Tuple[float, pd.DataFrame]:
    """Devuelve (umbral, curva). Desempate: el umbral más cercano a 0.5."""
    if strategy not in ("f1_macro", "youden"):
        raise ValueError("strategy debe ser 'f1_macro' o 'youden'")
    curve = threshold_curve(y_val, s_val)
    col = strategy
    vals = curve[col].fillna(-np.inf)
    best = vals.max()
    cands = curve[np.isclose(vals, best)]
    thr = float(cands.iloc[(cands["threshold"] - 0.5).abs().argmin()]["threshold"])
    return thr, curve
