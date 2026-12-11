"""Orquestación del diseño experimental (adenda §2 y §3.5).

* Modalidad 1 — ABLACIÓN CONTROLADA (obligatoria): una búsqueda por arquitectura en
  el pipeline de referencia; los MISMOS hiperparámetros se usan en P0, P1 y P2.
* Modalidad 2 — OPTIMIZACIÓN INDIVIDUAL (opcional): una búsqueda por arquitectura y
  pipeline; sus réplicas se guardan aparte (``<modo>/individual/``).
* Tras congelar los hiperparámetros: 3 réplicas por condición (semillas 42, 123, 2026),
  para ADM-only y para multigenerador (mismo presupuesto total y pruebas compartidas).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

from ..common.env import warn_if_cpu
from ..common.interfaces import DataBundle, ResultStore
from ..common.io import get_logger, save_json
from ..data.pipelines import get_pipeline
from ..models import get_spec
from ..training.trainer import train_final
from ..training.tuning import load_best_hyperparameters, run_search

logger = get_logger()


def stores(cfg) -> Dict[str, ResultStore]:
    return {"controlled": ResultStore(cfg.mode_root), "individual": ResultStore(cfg.mode_root / "individual")}


def tune_architecture(cfg, arch: str, manifest: pd.DataFrame, modality: str = "controlled",
                      pipelines: Optional[Sequence[str]] = None) -> List[Dict]:
    """Búsqueda de hiperparámetros de una arquitectura (siempre con datos ADM-only de train/internal_val)."""
    warn_if_cpu(cfg)
    spec = get_spec(arch)
    bundle = DataBundle.from_manifest(manifest, "adm_only", cfg.data_root)
    exp = cfg["experiment"]
    if modality == "controlled":
        pipes = [exp["tuning_reference_pipeline"]]
        store = stores(cfg)["controlled"]
    else:
        pipes = list(pipelines or exp["pipelines"])
        store = stores(cfg)["individual"]
    out = []
    for p in pipes:
        logger.info("Tuning %s / %s (%s)", arch, p, modality)
        out.append(run_search(cfg, spec, bundle, get_pipeline(cfg, p), store))
    return out


def frozen_hparams(cfg, arch: str, pipeline: str, modality: str = "controlled") -> Dict:
    spec_space = cfg.tuning[arch]["search_space"]
    if modality == "controlled":
        ref = cfg["experiment"]["tuning_reference_pipeline"]
        return load_best_hyperparameters(stores(cfg)["controlled"], arch, ref, spec_space)
    return load_best_hyperparameters(stores(cfg)["individual"], arch, pipeline, spec_space)


def run_final_trainings(cfg, arch: str, manifest: pd.DataFrame, experiments: Sequence[str] = ("adm_only", "multigen"),
                        pipelines: Optional[Sequence[str]] = None, seeds: Optional[Sequence[int]] = None,
                        modality: str = "controlled", hparams_override: Optional[Dict] = None,
                        verbose: int = 0) -> pd.DataFrame:
    """Entrenamientos definitivos (reanudables: omite réplicas ya completadas)."""
    warn_if_cpu(cfg)
    spec = get_spec(arch)
    store = stores(cfg)[modality]
    pipelines = list(pipelines or cfg["experiment"]["pipelines"])
    seeds = list(seeds or cfg.training_seeds)
    rows = []
    for exp in experiments:
        if exp == "multigen" and not cfg["multigenerator"].get("enabled"):
            continue
        bundle = DataBundle.from_manifest(manifest, exp, cfg.data_root)
        for p in pipelines:
            hp = hparams_override or frozen_hparams(cfg, arch, p, modality)
            src = "override" if hparams_override else (
                f"tuning/{arch}/{cfg['experiment']['tuning_reference_pipeline'] if modality == 'controlled' else p}")
            for s in seeds:
                logger.info("Entrenamiento definitivo %s/%s/%s/seed_%d", exp, arch, p, s)
                info = train_final(cfg, spec, hp, bundle, get_pipeline(cfg, p), s, store, tuning_source=src,
                                   verbose=verbose)
                rows.append({k: info.get(k) for k in ("experiment", "architecture", "pipeline", "seed",
                                                      "best_val_f1_macro", "threshold", "selected_phase",
                                                      "train_time_s", "load_failures")})
    return pd.DataFrame(rows)


def analyze(cfg, modality: str = "controlled", allow_synthetic: bool = False, strict: bool = False,
            out_dir: Optional[Path] = None, pred: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """Análisis del Integrante 5 sobre las predicciones guardadas (o las que se pasen)."""
    from ..common.seeds import SeedPlan
    from ..evaluation import reporting, stats
    from ..evaluation.validation import verify_completeness

    store = stores(cfg)[modality]
    out_dir = Path(out_dir or store.mode_root / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = pred if pred is not None else store.load_all_predictions(allow_synthetic=allow_synthetic)
    if pred.empty:
        raise FileNotFoundError("No hay predicciones que analizar.")
    synthetic = bool(pred["is_synthetic"].astype(bool).any())
    plan = SeedPlan.from_config(cfg)
    n_boot = int(cfg.by_mode(cfg["evaluation"]["bootstrap_iterations"]))
    level = float(cfg["evaluation"]["ci_level"])
    rep = stats.per_replica_metrics(pred, float(cfg["evaluation"]["degenerate_majority_fraction"]))
    summ = stats.seed_summary(rep)
    res = {"per_replica": rep, "seed_summary": summ, "gap": stats.generalization_gap(rep),
           "degenerate": stats.degenerate_report(rep),
           "bootstrap_ci": stats.bootstrap_table(pred[pred["split"] != "internal_val"], n_boot, plan.bootstrap, level),
           "pipeline_comparison": stats.paired_comparisons(pred[pred["split"] != "internal_val"], "pipeline", n_boot,
                                                           plan.bootstrap, level),
           "architecture_comparison": stats.paired_comparisons(pred[pred["split"] != "internal_val"], "architecture",
                                                               n_boot, plan.bootstrap, level)}
    runs = store.load_run_infos()
    try:
        from ..data.manifest import manifest_info
        mi = manifest_info(cfg)
        eval_sets, mver = mi["eval_generators"], mi["manifest_version"]
    except FileNotFoundError:
        eval_sets = sorted(pred.loc[pred["split"] != "internal_val", "eval_set"].unique())
        mver = None
    expected_eval = [cfg["dataset"]["train_generator"]] + list(cfg["dataset"]["external_generators"])
    res["completeness"] = verify_completeness(
        pred, runs, experiments=sorted(pred["experiment"].unique()) if synthetic else
        (["adm_only", "multigen"] if cfg["multigenerator"].get("enabled") else ["adm_only"]),
        architectures=sorted(pred["architecture"].unique()) if synthetic else cfg["experiment"]["architectures"],
        pipelines=sorted(pred["pipeline"].unique()) if synthetic else cfg["experiment"]["pipelines"],
        seeds=sorted(pred["seed"].unique()) if synthetic else cfg.training_seeds,
        eval_sets=eval_sets if synthetic else expected_eval, manifest_version=mver, strict=strict)
    prefix = "SIMULADO_" if synthetic else ""
    for name, df in res.items():
        df.to_csv(out_dir / f"{prefix}{name}.csv", index=False)
    reporting.plot_per_generator(summ, path=out_dir / f"{prefix}f1_por_generador.png", synthetic=synthetic)
    for exp in summ["experiment"].unique():
        reporting.plot_pipeline_heatmap(summ, experiment=exp, path=out_dir / f"{prefix}heatmap_{exp}.png",
                                        synthetic=synthetic)
    save_json({"synthetic": synthetic, "mode": cfg.mode, "is_scientific": cfg.is_scientific and not synthetic,
               "n_predictions": len(pred), "bootstrap_iterations": n_boot}, out_dir / f"{prefix}analysis_info.json")
    return res
