"""Tablas y figuras automáticas (adenda §3.6 y §4).

Funciones puras sobre DataFrames: sirven igual para resultados reales y para
datos simulados (en cuyo caso cada figura lleva la marca de agua
"DATOS SIMULADOS — NO SON RESULTADOS EXPERIMENTALES").
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .synthetic import SYNTHETIC_BANNER


def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    return matplotlib, plt


def _finish(fig, path: Optional[Path], synthetic: bool = False, show: bool = False):
    _, plt = _plt()
    if synthetic:
        fig.text(0.5, 0.5, SYNTHETIC_BANNER, ha="center", va="center", fontsize=16, color="red", alpha=0.35,
                 rotation=20, transform=fig.transFigure)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


# ------------------------------------------------------------------ tuning
def load_tuning_results(tuning_root: Path) -> pd.DataFrame:
    """Une tuning_results.csv de todas las arquitecturas/pipelines."""
    frames = []
    for f in sorted(Path(tuning_root).glob("*/*/tuning_results.csv")):
        frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def hyperparameter_table(results: pd.DataFrame) -> pd.DataFrame:
    """Tabla de hiperparámetros evaluados (todas las configuraciones, incluidas fallidas)."""
    hp_cols = [c for c in results.columns if c.startswith("hp_")]
    cols = ["architecture", "pipeline", "trial_id", "is_initial", "status", "val_f1_macro", "val_roc_auc",
            "time_s", "params_total"] + hp_cols
    return results[[c for c in cols if c in results.columns]]


def ranking(results: pd.DataFrame) -> pd.DataFrame:
    ok = results[results["status"] == "COMPLETED"].copy()
    ok["rank"] = ok.groupby(["architecture", "pipeline"])["val_f1_macro"].rank(ascending=False, method="min")
    return ok.sort_values(["architecture", "pipeline", "rank"])


def plot_search_progress(results: pd.DataFrame, path: Optional[Path] = None, show: bool = False):
    """Evolución de la optimización: valor por configuración y mejor acumulado."""
    _, plt = _plt()
    groups = list(results[~results["is_initial"].astype(bool)].groupby(["architecture", "pipeline"]))
    fig, axes = plt.subplots(1, max(1, len(groups)), figsize=(5 * max(1, len(groups)), 3.8), squeeze=False)
    for ax, ((arch, pipe), d) in zip(axes[0], groups):
        d = d.reset_index(drop=True)
        y = d["val_f1_macro"].fillna(np.nan).values
        ax.plot(np.arange(1, len(y) + 1), y, "o", alpha=0.6, label="configuración")
        ax.plot(np.arange(1, len(y) + 1), pd.Series(y).cummax().values, "-", label="mejor acumulado")
        ini = results[(results["architecture"] == arch) & (results["pipeline"] == pipe) & results["is_initial"].astype(bool)]
        if len(ini):
            ax.axhline(float(ini["val_f1_macro"].iloc[0]), color="gray", ls=":", label="configuración inicial")
        ax.set_title(f"{arch} · {pipe}")
        ax.set_xlabel("Nº de configuración")
        ax.set_ylabel("F1 macro (internal_val)")
        ax.legend(fontsize=8)
    return _finish(fig, path, show=show)


def initial_vs_best(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arch, pipe), d in results.groupby(["architecture", "pipeline"]):
        ini = d[d["is_initial"].astype(bool)]
        ok = d[(d["status"] == "COMPLETED") & ~d["is_initial"].astype(bool)]
        if ok.empty:
            continue
        b = ok.sort_values("val_f1_macro", ascending=False).iloc[0]
        rows.append({"architecture": arch, "pipeline": pipe,
                     "f1_inicial": float(ini["val_f1_macro"].iloc[0]) if len(ini) else np.nan,
                     "f1_optimizada": float(b["val_f1_macro"]), "auc_inicial": float(ini["val_roc_auc"].iloc[0]) if len(ini) else np.nan,
                     "auc_optimizada": float(b["val_roc_auc"]), "mejora_f1": float(b["val_f1_macro"]) - (float(ini["val_f1_macro"].iloc[0]) if len(ini) else np.nan)})
    return pd.DataFrame(rows)


def finetune_comparison(results_or_runs: pd.DataFrame) -> pd.DataFrame:
    """F1 macro de validación antes (fase 1) y después (fase 2) del fine-tuning."""
    d = results_or_runs.dropna(subset=["val_f1_macro_phase1"]) if "val_f1_macro_phase1" in results_or_runs else pd.DataFrame()
    if d.empty:
        return d
    d = d.assign(ganancia_finetuning=d["val_f1_macro_phase2"] - d["val_f1_macro_phase1"])
    keep = [c for c in ["architecture", "pipeline", "trial_id", "seed", "val_f1_macro_phase1", "val_f1_macro_phase2",
                        "ganancia_finetuning", "selected_phase"] if c in d.columns]
    return d[keep]


def sensitivity(results: pd.DataFrame) -> pd.DataFrame:
    """Sensibilidad: correlación de Spearman (numéricos) o rango de medias (categóricos) con el objetivo."""
    from scipy.stats import spearmanr
    rows = []
    ok = results[(results["status"] == "COMPLETED") & ~results["is_initial"].astype(bool)]
    for (arch, pipe), d in ok.groupby(["architecture", "pipeline"]):
        for c in [c for c in d.columns if c.startswith("hp_")]:
            v = d[c].dropna()
            if v.nunique() < 2 or len(v) < 4:
                continue
            y = d.loc[v.index, "val_f1_macro"]
            if pd.api.types.is_numeric_dtype(v):
                rho, p = spearmanr(v.astype(float), y)
                rows.append({"architecture": arch, "pipeline": pipe, "hiperparametro": c[3:], "tipo": "numérico",
                             "efecto": float(rho), "p_valor": float(p), "n": len(v)})
            else:
                means = y.groupby(v).mean()
                rows.append({"architecture": arch, "pipeline": pipe, "hiperparametro": c[3:], "tipo": "categórico",
                             "efecto": float(means.max() - means.min()), "p_valor": np.nan, "n": len(v),
                             "mejor_valor": str(means.idxmax())})
    return pd.DataFrame(rows)


def plot_cost_vs_performance(results: pd.DataFrame, path: Optional[Path] = None, show: bool = False):
    _, plt = _plt()
    ok = results[results["status"] == "COMPLETED"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arch, d in ok.groupby("architecture"):
        axes[0].scatter(d["time_s"] / 60, d["val_f1_macro"], label=arch, alpha=0.7)
        axes[1].scatter(d["params_total"] / 1e6, d["val_f1_macro"], label=arch, alpha=0.7)
    axes[0].set_xlabel("Tiempo de entrenamiento por configuración (min)")
    axes[1].set_xlabel("Parámetros (millones)")
    for ax in axes:
        ax.set_ylabel("F1 macro (internal_val)")
        ax.legend(fontsize=8)
    return _finish(fig, path, show=show)


# ------------------------------------------------------------------ resultados
def plot_per_generator(summary: pd.DataFrame, metric: str = "f1_macro", path: Optional[Path] = None,
                       synthetic: bool = False, show: bool = False):
    """Media ± DE entre semillas por generador, una figura por experimento y pipeline."""
    _, plt = _plt()
    sub = summary[summary["split"] != "internal_val"]
    groups = list(sub.groupby(["experiment", "pipeline"]))
    fig, axes = plt.subplots(len(groups), 1, figsize=(12, 3.6 * max(1, len(groups))), squeeze=False)
    for ax, ((exp, pipe), d) in zip(axes[:, 0], groups):
        sets = list(dict.fromkeys(d.sort_values("split", ascending=False)["eval_set"]))
        archs = sorted(d["architecture"].unique())
        w = 0.8 / max(1, len(archs))
        for k, a in enumerate(archs):
            da = d[d["architecture"] == a].set_index("eval_set").reindex(sets)
            ax.bar(np.arange(len(sets)) + k * w, da[f"{metric}_mean"], w, yerr=da[f"{metric}_std"], capsize=3, label=a)
        ax.set_xticks(np.arange(len(sets)) + w * (len(archs) - 1) / 2)
        ax.set_xticklabels(sets, rotation=20)
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(f"{metric} (media ± DE, semillas)")
        ax.set_title(f"{exp} · {pipe}")
        ax.legend(fontsize=8)
    return _finish(fig, path, synthetic, show)


def plot_pipeline_heatmap(summary: pd.DataFrame, metric: str = "f1_macro", experiment: str = "adm_only",
                          path: Optional[Path] = None, synthetic: bool = False, show: bool = False):
    _, plt = _plt()
    d = summary[(summary["experiment"] == experiment) & (summary["split"] != "internal_val")]
    piv = d.pivot_table(index=["architecture", "pipeline"], columns="eval_set", values=f"{metric}_mean")
    fig, ax = plt.subplots(figsize=(1.1 * max(4, piv.shape[1]) + 2, 0.45 * max(4, piv.shape[0]) + 1.5))
    im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"{a} · {p}" for a, p in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label=f"{metric} medio")
    ax.set_title(f"{metric} por arquitectura × pipeline × generador ({experiment})")
    return _finish(fig, path, synthetic, show)
