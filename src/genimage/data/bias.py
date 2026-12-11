"""Análisis de sesgos / shortcut learning (Integrante 1; adenda §1).

1. ``metadata_features``: atributos TÉCNICOS de cada imagen (resolución, formato,
   compresión JPEG, relación de aspecto, modo de color, padding que generaría P0).
   NUNCA se usan nombres de archivo ni rutas.
2. ``shortcut_table``: separabilidad univariante (AUC) de cada atributo por
   generador; un AUC lejos de 0.5 indica un posible atajo.
3. ``metadata_baseline``: regresión logística y árbol de decisión entrenados con
   esos metadatos en ``train`` (umbral en ``internal_val``) y evaluados en las
   pruebas. Si un modelo sin píxeles separa las clases, las CNN también pueden
   hacerlo sin aprender rasgos de generación.
4. ``pipeline_artifact_features``: estadísticas de la imagen YA procesada por
   P0/P1/P2 (fracción de borde negro, energía de alta frecuencia, blockiness
   JPEG) para comprobar qué atajos elimina cada pipeline.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

FORBIDDEN_COLUMNS = ("filepath", "filename", "image_id", "path")
NUMERIC_FEATURES = ["width", "height", "log_pixels", "aspect_ratio", "is_square", "pad_fraction_p0",
                    "bytes_per_pixel", "log_file_size", "jpeg_quality_est", "is_jpeg_quality_missing"]
CATEGORICAL_FEATURES = ["pil_format", "mode", "chroma_subsampling"]


def metadata_features(man: pd.DataFrame) -> pd.DataFrame:
    """Matriz de atributos técnicos (sin rutas ni nombres)."""
    w = man["width"].astype(float)
    h = man["height"].astype(float)
    feats = pd.DataFrame(index=man.index)
    feats["width"] = w
    feats["height"] = h
    feats["log_pixels"] = np.log(w * h)
    ar = (w / h).replace([np.inf, -np.inf], np.nan)
    feats["aspect_ratio"] = ar
    feats["is_square"] = np.isclose(ar, 1.0, atol=0.01).astype(float)
    feats["pad_fraction_p0"] = 1.0 - np.minimum(w, h) / np.maximum(w, h)   # área de padding en P0
    feats["bytes_per_pixel"] = man["file_size_bytes"].astype(float) / (w * h)
    feats["log_file_size"] = np.log1p(man["file_size_bytes"].astype(float))
    q = pd.to_numeric(man["jpeg_quality_est"], errors="coerce")
    feats["is_jpeg_quality_missing"] = q.isna().astype(float)
    feats["jpeg_quality_est"] = q.fillna(101.0)   # 101 = sin compresión JPEG (PNG, etc.)
    for c in CATEGORICAL_FEATURES:
        feats[c] = man[c].fillna("n/a").astype(str)
    assert not set(FORBIDDEN_COLUMNS) & set(feats.columns)
    return feats


def _univariate_auc(x: pd.Series, y: pd.Series) -> float:
    from sklearn.metrics import roc_auc_score
    if y.nunique() < 2 or x.nunique() < 2:
        return 0.5
    auc = roc_auc_score(y, x)
    return float(max(auc, 1 - auc))   # separabilidad sin importar la dirección


def shortcut_table(man: pd.DataFrame, split_col: str = "split_adm_only") -> pd.DataFrame:
    """AUC univariante (|AUC-0.5| simétrico) de cada atributo, por conjunto de evaluación."""
    feats = metadata_features(man)
    rows = []
    groups = {"train": man[split_col] == "train"}
    for g in man.loc[man["eval_set"] != "", "eval_set"].unique():
        groups[f"test:{g}"] = man["eval_set"] == g
    for gname, mask in groups.items():
        y = man.loc[mask, "label"]
        for f in NUMERIC_FEATURES:
            rows.append({"conjunto": gname, "atributo": f, "auc_separabilidad": _univariate_auc(feats.loc[mask, f], y)})
        for f in CATEGORICAL_FEATURES:
            # separabilidad de una categórica = AUC del one-hot más discriminante
            best = 0.5
            for v in feats.loc[mask, f].unique():
                best = max(best, _univariate_auc((feats.loc[mask, f] == v).astype(float), y))
            rows.append({"conjunto": gname, "atributo": f, "auc_separabilidad": best})
    out = pd.DataFrame(rows)
    out["riesgo"] = pd.cut(out["auc_separabilidad"], [0, 0.6, 0.75, 0.9, 1.01],
                           labels=["bajo", "moderado", "alto", "muy alto"], right=False)
    return out


def class_profile(man: pd.DataFrame) -> pd.DataFrame:
    """Perfil técnico por generador y clase (formato, modo, cuadradas, resolución, calidad)."""
    feats = metadata_features(man)
    df = pd.concat([man[["generator", "class_name"]], feats], axis=1)
    return df.groupby(["generator", "class_name"]).agg(
        n=("width", "size"), ancho_mediano=("width", "median"), alto_mediano=("height", "median"),
        pct_cuadradas=("is_square", lambda s: 100 * s.mean()),
        padding_medio_p0=("pad_fraction_p0", "mean"),
        pct_jpeg=("pil_format", lambda s: 100 * (s == "JPEG").mean()),
        pct_png=("pil_format", lambda s: 100 * (s == "PNG").mean()),
        calidad_jpeg_mediana=("jpeg_quality_est", lambda s: s[s <= 100].median() if (s <= 100).any() else np.nan),
        pct_rgb=("mode", lambda s: 100 * (s == "RGB").mean()),
        bytes_por_pixel=("bytes_per_pixel", "median")).round(3).reset_index()


def _design_matrix(feats: pd.DataFrame, categories: Optional[Dict[str, List[str]]] = None):
    categories = categories or {c: sorted(feats[c].unique()) for c in CATEGORICAL_FEATURES}
    X = feats[NUMERIC_FEATURES].astype(float).copy()
    for c, vals in categories.items():
        for v in vals:
            X[f"{c}={v}"] = (feats[c] == v).astype(float)
    return X.fillna(0.0), categories


def metadata_baseline(man: pd.DataFrame, experiment: str = "adm_only", seed: int = 0,
                      threshold_strategy: str = "f1_macro") -> Dict[str, pd.DataFrame]:
    """Regresión logística y árbol de decisión sobre metadatos técnicos.

    Entrenamiento: ``train``; umbral: ``internal_val``; evaluación: cada conjunto de prueba.
    Devuelve {'metrics': tabla, 'importances': tabla}."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    from ..evaluation.metrics import compute_metrics
    from ..evaluation.thresholds import select_threshold

    col = f"split_{experiment}"
    feats = metadata_features(man)
    tr, va = man[col] == "train", man[col] == "internal_val"
    X_tr, cats = _design_matrix(feats[tr])
    models = {
        "regresion_logistica": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        "arbol_decision": DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=seed),
    }
    rows, imps = [], []
    sets = {"internal_val": va}
    for g in man.loc[man[col].isin(["in_domain_test", "external_test"]), "eval_set"].unique():
        sets[g] = (man["eval_set"] == g) & man[col].isin(["in_domain_test", "external_test"])
    for mname, model in models.items():
        model.fit(X_tr, man.loc[tr, "label"])
        X_va, _ = _design_matrix(feats[va], cats)
        thr, _ = select_threshold(man.loc[va, "label"].values, model.predict_proba(X_va)[:, 1], threshold_strategy)
        for sname, mask in sets.items():
            if mask.sum() == 0:
                continue
            X, _ = _design_matrix(feats[mask], cats)
            s = model.predict_proba(X)[:, 1]
            m = compute_metrics(man.loc[mask, "label"].values, s, thr)
            rows.append({"modelo": mname, "conjunto": sname, "umbral": thr, **m})
        if mname == "arbol_decision":
            imp = model.feature_importances_
        else:
            imp = np.abs(model[-1].coef_[0])
        imps.append(pd.DataFrame({"modelo": mname, "atributo": X_tr.columns, "importancia": imp}))
    imp_df = pd.concat(imps).sort_values(["modelo", "importancia"], ascending=[True, False])
    return {"metrics": pd.DataFrame(rows), "importances": imp_df}


# ------------------------------------------------------------------ atajos tras el pipeline
def _border_black_fraction(arr: np.ndarray, thr: int = 3) -> float:
    dark = (arr.max(axis=2) <= thr)
    rows_dark = dark.all(axis=1)
    cols_dark = dark.all(axis=0)
    return float((rows_dark.sum() * arr.shape[1] + cols_dark.sum() * arr.shape[0]) / dark.size)


def _hf_energy(gray: np.ndarray) -> float:
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    return float(np.log1p(lap.var()))


def _blockiness(gray: np.ndarray) -> float:
    """Razón de diferencias en fronteras de bloque 8x8 vs dentro (≈1 sin JPEG)."""
    dx = np.abs(np.diff(gray, axis=1))
    cols = np.arange(dx.shape[1])
    at_edge = dx[:, (cols % 8) == 7].mean()
    inside = dx[:, (cols % 8) != 7].mean() + 1e-6
    return float(at_edge / inside)


def pipeline_artifact_features(man: pd.DataFrame, pipeline, data_root, max_images: Optional[int] = 400,
                               seed: int = 0) -> pd.DataFrame:
    """Estadísticas de la imagen procesada por un pipeline (para el baseline post-pipeline)."""
    from pathlib import Path
    sub = man.sample(min(len(man), max_images), random_state=seed) if max_images else man
    rows = []
    for r in sub.itertuples():
        arr = pipeline.load(str(Path(data_root) / r.filepath), r.image_id)
        gray = arr.astype(np.float32).mean(axis=2)
        rows.append({"image_id": r.image_id, "label": r.label, "generator": r.generator,
                     "border_black_fraction": _border_black_fraction(arr), "hf_energy": _hf_energy(gray),
                     "blockiness": _blockiness(gray), "pipeline": pipeline.name})
    return pd.DataFrame(rows)


def artifact_separability(feats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, g), d in feats.groupby(["pipeline", "generator"]):
        for f in ("border_black_fraction", "hf_energy", "blockiness"):
            rows.append({"pipeline": p, "generator": g, "atributo": f,
                         "auc_separabilidad": _univariate_auc(d[f], d["label"])})
    return pd.DataFrame(rows)
