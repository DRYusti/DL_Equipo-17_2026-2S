"""Métricas (Integrante 5; adenda §4).

Principales: F1 macro, ROC-AUC, balanced accuracy.
Complementarias: precision, recall (sensibilidad de ai), especificidad, F1 de la clase positiva (ai=1).
Detección automática de clasificadores degenerados.
Solo depende de NumPy/scikit-learn: puede usarse sin TensorFlow.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

PRIMARY = ("f1_macro", "roc_auc", "balanced_accuracy")
SECONDARY = ("precision", "recall", "specificity", "f1_pos", "accuracy", "pr_auc")


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def confusion(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    return {"tp": int(((y == 1) & (pred == 1)).sum()), "tn": int(((y == 0) & (pred == 0)).sum()),
            "fp": int(((y == 0) & (pred == 1)).sum()), "fn": int(((y == 1) & (pred == 0)).sum())}


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC por rangos (Mann-Whitney), NaN si hay una sola clase."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def compute_metrics(y_true: Sequence[int], scores: Sequence[float], threshold: float = 0.5,
                    degenerate_fraction: float = 0.95) -> Dict[str, float]:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    c = confusion(y, pred)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    npv = _safe_div(tn, tn + fn)
    f1_pos = _safe_div(2 * tp, 2 * tp + fp + fn)
    f1_neg = _safe_div(2 * tn, 2 * tn + fn + fp)
    f1s = [v for v in (f1_pos, f1_neg) if np.isfinite(v)]
    has_both = (y == 1).any() and (y == 0).any()
    f1_macro = float(np.mean([0.0 if not np.isfinite(v) else v for v in (f1_pos, f1_neg)])) if has_both else (
        float(np.mean(f1s)) if f1s else float("nan"))
    bal = np.nanmean([recall, specificity]) if has_both else float("nan")
    try:
        from sklearn.metrics import average_precision_score
        pr_auc = float(average_precision_score(y, s)) if has_both else float("nan")
    except ImportError:
        pr_auc = float("nan")
    pos_rate = float(pred.mean()) if len(pred) else float("nan")
    out = {"f1_macro": f1_macro, "roc_auc": roc_auc(y, s), "balanced_accuracy": float(bal),
           "precision": precision, "recall": recall, "specificity": specificity, "npv": npv,
           "f1_pos": f1_pos, "accuracy": _safe_div(tp + tn, len(y)), "pr_auc": pr_auc,
           "pred_pos_rate": pos_rate, "n": int(len(y)), "n_pos": int((y == 1).sum()),
           "n_neg": int((y == 0).sum()), **c}
    out["degenerate"] = bool(is_degenerate(pred, y, degenerate_fraction))
    return out


def is_degenerate(pred: np.ndarray, y: np.ndarray, majority_fraction: float = 0.95) -> bool:
    """Degenerado si predice casi siempre una clase cuando ambas están presentes."""
    pred = np.asarray(pred).astype(int)
    y = np.asarray(y).astype(int)
    if len(pred) == 0 or not ((y == 1).any() and (y == 0).any()):
        return False
    frac = max(pred.mean(), 1 - pred.mean())
    return bool(frac >= majority_fraction)


def primary_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> Dict[str, float]:
    """Versión rápida (para bootstrap) de las métricas principales: f1_macro, roc_auc, balanced_accuracy.
    Mismos resultados que ``compute_metrics`` para esas claves."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pred = s >= threshold
    pos = y == 1
    tp = int((pred & pos).sum()); fp = int((pred & ~pos).sum())
    n_pos = int(pos.sum()); n_neg = len(y) - n_pos
    fn, tn = n_pos - tp, n_neg - fp
    if n_pos == 0 or n_neg == 0:
        return {"f1_macro": float("nan"), "roc_auc": float("nan"), "balanced_accuracy": float("nan")}
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    from scipy.stats import rankdata
    r = rankdata(s)
    auc = (r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"f1_macro": (f1p + f1n) / 2, "roc_auc": float(auc), "balanced_accuracy": (tp / n_pos + tn / n_neg) / 2}
