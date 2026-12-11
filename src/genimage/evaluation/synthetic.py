"""DATOS SIMULADOS para pruebas del módulo de evaluación (adenda §7).

⚠️ Todo lo que genera este módulo lleva ``is_synthetic=True`` y el prefijo
``SIMULADO_`` en la arquitectura. NO son resultados científicos: sirven solo para
que el Integrante 5 desarrolle y pruebe tablas, estadística y gráficos antes de
que existan predicciones reales. ``validate_predictions`` los rechaza salvo que se
pase ``allow_synthetic=True`` explícitamente, y ``verify_completeness`` nunca los
acepta como resultados finales.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from ..common.contracts import PREDICTION_COLUMNS

SYNTHETIC_BANNER = "DATOS SIMULADOS — NO SON RESULTADOS EXPERIMENTALES"


def synthetic_predictions(manifest: Optional[pd.DataFrame] = None, architectures: Sequence[str] = ("CNN", "ResNet50"),
                          pipelines: Sequence[str] = ("P0", "P1"), seeds: Sequence[int] = (42, 123, 2026),
                          eval_sets: Sequence[str] = ("ADM", "BigGAN", "Midjourney"), n_per_class: int = 50,
                          separation: Optional[Dict[str, float]] = None, seed: int = 0,
                          experiment: str = "adm_only") -> pd.DataFrame:
    """Predicciones simuladas con una separación controlada por conjunto (para tests)."""
    rng = np.random.default_rng(seed)
    separation = separation or {}
    rows = []
    if manifest is not None:
        col = f"split_{experiment}"
        sets = {"internal_val": manifest[manifest[col] == "internal_val"]}
        for g, d in manifest[manifest[col].isin(["in_domain_test", "external_test"])].groupby("eval_set"):
            sets[g] = d
    else:
        sets = {}
        for es in ("internal_val",) + tuple(eval_sets):
            ids = [f"sim_{es}_{i:04d}" for i in range(2 * n_per_class)]
            sets[es] = pd.DataFrame({"image_id": ids, "label": [0] * n_per_class + [1] * n_per_class,
                                     "generator": "ADM" if es in ("internal_val", "ADM") else es})
    for arch in architectures:
        for pipe in pipelines:
            for s in seeds:
                for es, d in sets.items():
                    sep = separation.get(es, 2.0 if es in ("internal_val", "ADM") else 0.8)
                    y = d["label"].values.astype(int)
                    logit = (y * 2 - 1) * sep / 2 + rng.normal(0, 1, len(y))
                    score = 1 / (1 + np.exp(-logit))
                    split = "internal_val" if es == "internal_val" else ("in_domain_test" if es == "ADM" else "external_test")
                    rows.append(pd.DataFrame({
                        "image_id": d["image_id"].values, "experiment": experiment,
                        "architecture": f"SIMULADO_{arch}", "pipeline": pipe, "seed": int(s), "eval_set": es,
                        "split": split, "generator": d["generator"].values, "label": y, "score_ai": score,
                        "threshold": 0.5, "pred": (score >= 0.5).astype(int), "is_synthetic": True,
                        "manifest_version": "SIMULADO" if manifest is None else manifest["manifest_version"].iloc[0]}))
    return pd.concat(rows, ignore_index=True)[list(PREDICTION_COLUMNS)]
