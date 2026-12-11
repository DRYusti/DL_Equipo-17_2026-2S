"""Análisis experimental agregado (Integrante 5; adenda §2 y §4).

Entrada: predicciones con el contrato PREDICTION_COLUMNS (de cualquier integrante).
Salida: tablas por réplica, media ± desviación estándar entre semillas, análisis
por generador, brecha de generalización, comparaciones pareadas y detección de
clasificadores degenerados. No necesita TensorFlow.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .bootstrap import align_pair, bootstrap_ci, paired_bootstrap
from .metrics import PRIMARY, SECONDARY, compute_metrics, primary_metrics

CONDITION = ["experiment", "architecture", "pipeline"]
REPLICA = CONDITION + ["seed"]


def per_replica_metrics(pred: pd.DataFrame, degenerate_fraction: float = 0.95) -> pd.DataFrame:
    """Métricas por réplica (condición + semilla) y conjunto de evaluación."""
    rows = []
    for keys, d in pred.groupby(REPLICA + ["eval_set", "split"], sort=True):
        m = compute_metrics(d["label"].values, d["score_ai"].values, float(d["threshold"].iloc[0]),
                            degenerate_fraction)
        rows.append({**dict(zip(REPLICA + ["eval_set", "split"], keys)), "threshold": float(d["threshold"].iloc[0]),
                     "is_synthetic": bool(d["is_synthetic"].any()), **m})
    return pd.DataFrame(rows)


def seed_summary(rep: pd.DataFrame, metrics: Sequence[str] = PRIMARY + SECONDARY) -> pd.DataFrame:
    """Media, desviación estándar (ddof=1) y nº de semillas por condición y conjunto."""
    agg = {}
    for m in metrics:
        agg[f"{m}_mean"] = (m, "mean")
        agg[f"{m}_std"] = (m, lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else np.nan)
    agg["n_seeds"] = ("seed", "nunique")
    agg["n_degenerate"] = ("degenerate", "sum")
    return rep.groupby(CONDITION + ["eval_set", "split"]).agg(**agg).reset_index()


def generalization_gap(rep: pd.DataFrame, in_domain: str = "ADM", metric: str = "f1_macro") -> pd.DataFrame:
    """Brecha = métrica en ADM (in-domain) - métrica en cada generador externo, por réplica."""
    base = rep[rep["eval_set"] == in_domain].set_index(REPLICA)[metric]
    ext = rep[rep["split"] == "external_test"].copy()
    ext["in_domain_value"] = ext.set_index(REPLICA).index.map(base)
    ext[f"gap_{metric}"] = ext["in_domain_value"] - ext[metric]
    return ext[REPLICA + ["eval_set", metric, "in_domain_value", f"gap_{metric}"]]


def bootstrap_table(pred: pd.DataFrame, n_iter: int, seed: int, level: float = 0.95) -> pd.DataFrame:
    """IC 95 % bootstrap por réplica y conjunto."""
    rows = []
    for keys, d in pred.groupby(REPLICA + ["eval_set"], sort=True):
        ci = bootstrap_ci(d["label"].values, d["score_ai"].values, float(d["threshold"].iloc[0]), n_iter, seed, level)
        for m, v in ci.items():
            rows.append({**dict(zip(REPLICA + ["eval_set"], keys)), "metric": m, **v})
    return pd.DataFrame(rows)


def pooled_seed_bootstrap(pred: pd.DataFrame, n_iter: int, seed: int, level: float = 0.95) -> pd.DataFrame:
    """IC de la media entre semillas: remuestrea imágenes (pareadas entre semillas) y promedia
    la métrica de las réplicas en cada iteración."""
    rows = []
    for keys, d in pred.groupby(CONDITION + ["eval_set"], sort=True):
        piv_s = d.pivot_table(index="image_id", columns="seed", values="score_ai")
        labels = d.drop_duplicates("image_id").set_index("image_id").loc[piv_s.index, "label"].values
        thr = d.groupby("seed")["threshold"].first()
        if piv_s.isna().any().any():
            continue  # semillas con distintas imágenes: no pareable
        rng = np.random.default_rng(seed)
        S = piv_s.values
        point = {m: np.mean([compute_metrics(labels, S[:, j], thr[c])[m] for j, c in enumerate(piv_s.columns)])
                 for m in ("f1_macro", "roc_auc", "balanced_accuracy")}
        samples = {m: [] for m in point}
        for _ in range(n_iter):
            idx = np.concatenate([rng.choice(np.flatnonzero(labels == l), (labels == l).sum(), replace=True)
                                  for l in (0, 1) if (labels == l).any()])
            ms = [primary_metrics(labels[idx], S[idx, j], thr[c]) for j, c in enumerate(piv_s.columns)]
            for m in point:
                samples[m].append(np.mean([x[m] for x in ms]))
        a = (1 - level) / 2
        for m in point:
            arr = np.asarray(samples[m], float)
            arr = arr[np.isfinite(arr)]
            lo, hi = np.quantile(arr, [a, 1 - a]) if len(arr) else (np.nan, np.nan)
            rows.append({**dict(zip(CONDITION + ["eval_set"], keys)), "metric": m, "mean_over_seeds": point[m],
                         "ci_low": float(lo), "ci_high": float(hi), "n_seeds": int(S.shape[1])})
    return pd.DataFrame(rows)


def paired_comparisons(pred: pd.DataFrame, factor: str, n_iter: int, seed: int, level: float = 0.95,
                       fixed: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Compara niveles de ``factor`` (p. ej. 'pipeline' o 'architecture') manteniendo fijos
    los demás factores, con bootstrap pareado por semilla y conjunto de prueba."""
    rows = []
    others = [c for c in REPLICA if c != factor]
    d = pred if not fixed else pred[np.logical_and.reduce([pred[k] == v for k, v in fixed.items()])]
    for keys, g in d.groupby(others + ["eval_set"], sort=True):
        levels = sorted(g[factor].unique())
        for a, b in combinations(levels, 2):
            pa, pb = g[g[factor] == a], g[g[factor] == b]
            try:
                m = align_pair(pa, pb)
            except ValueError:
                continue
            res = paired_bootstrap(m["label_a"], m["score_ai_a"], float(m["threshold_a"].iloc[0]), m["score_ai_b"],
                                   float(m["threshold_b"].iloc[0]), n_iter, seed, level)
            for metric, v in res.items():
                rows.append({**dict(zip(others + ["eval_set"], keys)), "factor": factor, "A": a, "B": b,
                             "metric": metric, **v})
    return pd.DataFrame(rows)


def degenerate_report(rep: pd.DataFrame) -> pd.DataFrame:
    cols = REPLICA + ["eval_set", "pred_pos_rate", "recall", "specificity", "balanced_accuracy"]
    return rep.loc[rep["degenerate"], cols].sort_values(REPLICA)
