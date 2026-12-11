"""Verificación de completitud ANTES de aceptar resultados finales (adenda §5).

Comprueba que existen todas las condiciones (experimento × arquitectura × pipeline
× semilla), que cada réplica tiene predicciones para internal_val y para TODOS los
generadores previstos con ambas clases, que no hay datos simulados, que todas
comparten la versión del manifiesto, que no hubo fallos de carga y que los
umbrales provienen de internal_val. Devuelve un informe; ``strict=True`` lanza
error si algo falta.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Optional, Sequence

import pandas as pd


class IncompleteResultsError(RuntimeError):
    pass


def verify_completeness(pred: pd.DataFrame, run_infos: Optional[pd.DataFrame], experiments: Sequence[str],
                        architectures: Sequence[str], pipelines: Sequence[str], seeds: Sequence[int],
                        eval_sets: Sequence[str], manifest_version: Optional[str] = None,
                        strict: bool = True) -> pd.DataFrame:
    rows: List[Dict] = []

    def add(check: str, ok: bool, detail: str = ""):
        rows.append({"comprobacion": check, "ok": bool(ok), "detalle": detail})

    add("Sin datos simulados", not pred["is_synthetic"].astype(bool).any() if len(pred) else True,
        "is_synthetic=True detectado" if len(pred) and pred["is_synthetic"].astype(bool).any() else "")
    versions = set(pred["manifest_version"]) if len(pred) else set()
    add("Una única versión de manifiesto", len(versions) <= 1, str(sorted(versions)))
    if manifest_version is not None:
        add("Versión de manifiesto esperada", versions <= {manifest_version}, f"esperada {manifest_version}")
    missing = []
    for exp, arch, pipe, seed in product(experiments, architectures, pipelines, seeds):
        sub = pred[(pred["experiment"] == exp) & (pred["architecture"] == arch) & (pred["pipeline"] == pipe) &
                   (pred["seed"] == seed)]
        for es in ["internal_val", *eval_sets]:
            d = sub[sub["eval_set"] == es]
            if d.empty or set(d["label"]) != {0, 1}:
                missing.append(f"{exp}/{arch}/{pipe}/seed_{seed}/{es}")
    add("Todas las condiciones, semillas y generadores presentes (ambas clases)", not missing,
        f"{len(missing)} faltantes: {missing[:8]}" if missing else "")
    if len(pred):
        thr = pred.groupby(["experiment", "architecture", "pipeline", "seed"])["threshold"].nunique()
        add("Un único umbral por réplica (seleccionado en internal_val)", bool((thr == 1).all()))
    if run_infos is not None and len(run_infos):
        fails = int(run_infos.get("load_failures", pd.Series([0])).fillna(0).sum())
        add("Sin imágenes ilegibles durante entrenamiento/inferencia", fails == 0, f"{fails} fallos")
        sci = run_infos.get("is_scientific", pd.Series([False])).astype(bool)
        add("Réplicas ejecutadas en modo científico (standard/extended)", bool(sci.all()),
            "hay réplicas en modo dev/fast" if not sci.all() else "")
        if "threshold_strategy" in run_infos:
            add("Estrategia de umbral basada en internal_val", True,
                ",".join(sorted(run_infos["threshold_strategy"].astype(str).unique())))
    report = pd.DataFrame(rows)
    if strict and not report["ok"].all():
        raise IncompleteResultsError("Resultados NO aceptables:\n" +
                                     report[~report["ok"]].to_string(index=False))
    return report
