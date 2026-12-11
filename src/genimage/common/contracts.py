"""Contratos de datos compartidos (ver docs/CONTRATOS_DE_DATOS.md).

Cada contrato define columnas obligatorias, tipos y reglas. Las funciones
``validate_*`` lanzan ``ContractError`` con un mensaje accionable; todos los
módulos las llaman al leer o escribir artefactos que cruzan fronteras entre
integrantes.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

LABELS = {"nature": 0, "ai": 1}
SPLIT_VALUES = ("train", "internal_val", "in_domain_test", "external_test", "none")
TRAIN_SIDE = ("train", "internal_val")
TEST_SIDE = ("in_domain_test", "external_test")
EXPERIMENTS = ("adm_only", "multigen")

MANIFEST_COLUMNS: Dict[str, str] = {
    "image_id": "str",          # identificador estable (no depende de DATA_ROOT)
    "filepath": "str",          # relativo a DATA_ROOT, POSIX
    "generator": "str",
    "original_split": "str",    # train | val (split original de GenImage)
    "class_name": "str",        # nature | ai
    "label": "int",             # nature=0, ai=1
    "split_adm_only": "str",    # train | internal_val | in_domain_test | external_test | none
    "split_multigen": "str",    # idem para el experimento multigenerador
    "eval_set": "str",          # generador del conjunto de prueba ("" si no es prueba)
    "sha256": "str",
    "phash": "str",
    "width": "int",
    "height": "int",
    "aspect_ratio": "float",
    "mode": "str",
    "pil_format": "str",
    "file_size_bytes": "int",
    "jpeg_quality_est": "float",   # NaN si no es JPEG
    "chroma_subsampling": "str",   # "4:2:0", "4:4:4", ... o "n/a"
    "dup_group_sha": "str",        # "" si no pertenece a un grupo de duplicados
    "dup_group_phash": "str",
    "manifest_version": "str",
}

PREDICTION_COLUMNS: Dict[str, str] = {
    "image_id": "str",
    "experiment": "str",
    "architecture": "str",
    "pipeline": "str",
    "seed": "int",
    "eval_set": "str",          # internal_val | ADM | BigGAN | ...
    "split": "str",             # internal_val | in_domain_test | external_test
    "generator": "str",
    "label": "int",
    "score_ai": "float",        # salida sigmoide de la clase ai=1
    "threshold": "float",       # umbral seleccionado SOLO con internal_val
    "pred": "int",
    "is_synthetic": "bool",     # True => datos simulados de prueba (NUNCA resultados)
    "manifest_version": "str",
}

RUN_INFO_KEYS = ("experiment", "architecture", "pipeline", "seed", "hyperparameters", "manifest_version",
                 "preprocessing", "threshold", "threshold_strategy", "train_time_s", "params_total",
                 "best_epoch", "selected_phase", "load_failures", "is_scientific", "mode", "versions")

TUNING_ARTIFACTS = ("search_space.json", "tuning_config.json", "tuning_results.csv",
                    "best_hyperparameters.json", "best_tuned_model.keras", "tuning_history.csv")


class ContractError(ValueError):
    """Un artefacto no cumple su contrato de datos."""


def _require_columns(df: pd.DataFrame, cols: Iterable[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ContractError(f"{name}: faltan columnas obligatorias {missing}. "
                            f"Acción: regenera el artefacto con la versión actual del módulo.")


def validate_manifest(df: pd.DataFrame, require_both_classes: bool = True) -> None:
    """Valida el manifiesto común del dataset."""
    _require_columns(df, MANIFEST_COLUMNS, "manifest")
    errs: List[str] = []
    if df["image_id"].duplicated().any():
        errs.append(f"{int(df['image_id'].duplicated().sum())} image_id duplicados")
    if df["filepath"].duplicated().any():
        errs.append("rutas duplicadas")
    if df["filepath"].astype(str).str.startswith("/").any():
        errs.append("filepath debe ser relativo a DATA_ROOT (sin '/' inicial)")
    if not set(df["label"].unique()) <= {0, 1}:
        errs.append("etiquetas fuera de {0, 1}")
    if not (df["label"] == df["class_name"].map(LABELS)).all():
        errs.append("label inconsistente con class_name (nature=0, ai=1)")
    for col in ("split_adm_only", "split_multigen"):
        bad = set(df[col].unique()) - set(SPLIT_VALUES)
        if bad:
            errs.append(f"{col} con valores no permitidos {bad}")
    if df["manifest_version"].nunique() != 1:
        errs.append("el manifiesto mezcla versiones")
    # Los conjuntos de prueba deben ser IDÉNTICOS en ambos experimentos (pruebas compartidas)
    t_a = set(df.loc[df["split_adm_only"].isin(TEST_SIDE), "image_id"])
    t_m = set(df.loc[df["split_multigen"].isin(TEST_SIDE), "image_id"])
    if t_m and t_a != t_m:
        errs.append("los conjuntos de prueba de adm_only y multigen no son idénticos")
    for col in ("split_adm_only", "split_multigen"):
        tr = df[df[col].isin(TRAIN_SIDE)]
        te = df[df[col].isin(TEST_SIDE)]
        if len(tr) and len(te):
            if set(tr["image_id"]) & set(te["image_id"]):
                errs.append(f"{col}: imágenes compartidas entre entrenamiento y prueba")
            shared = set(tr["sha256"].dropna()) & set(te["sha256"].dropna()) - {""}
            if shared:
                errs.append(f"{col}: {len(shared)} hashes SHA-256 compartidos entre entrenamiento y prueba")
        if require_both_classes and len(tr):
            for split in TRAIN_SIDE:
                labs = set(df.loc[df[col] == split, "label"])
                if labs and labs != {0, 1}:
                    errs.append(f"{col}/{split}: no contiene ambas clases")
    if errs:
        raise ContractError("Manifiesto inválido: " + "; ".join(errs))


def validate_predictions(df: pd.DataFrame, allow_synthetic: bool = False) -> None:
    """Valida un CSV de predicciones (asociación image_id ↔ etiqueta ↔ predicción)."""
    _require_columns(df, PREDICTION_COLUMNS, "predictions")
    errs: List[str] = []
    key = ["image_id", "experiment", "architecture", "pipeline", "seed", "eval_set"]
    if df.duplicated(key).any():
        errs.append("predicciones duplicadas para la misma imagen y condición")
    s = df["score_ai"].astype(float)
    if s.isna().any() or (s < 0).any() or (s > 1).any():
        errs.append("score_ai debe estar en [0, 1] y sin NaN")
    if not set(df["label"].unique()) <= {0, 1} or not set(df["pred"].unique()) <= {0, 1}:
        errs.append("label/pred fuera de {0, 1}")
    expected_pred = (s >= df["threshold"].astype(float)).astype(int)
    if not (expected_pred.values == df["pred"].astype(int).values).all():
        errs.append("pred no coincide con score_ai >= threshold")
    if df["is_synthetic"].astype(bool).any() and not allow_synthetic:
        errs.append("contiene DATOS SIMULADOS (is_synthetic=True); no pueden usarse como resultados")
    if errs:
        raise ContractError("Predicciones inválidas: " + "; ".join(errs))


def check_predictions_match_manifest(pred: pd.DataFrame, manifest: pd.DataFrame) -> None:
    """Comprueba que cada predicción corresponde a una imagen y etiqueta del manifiesto."""
    m = manifest.set_index("image_id")["label"]
    missing = set(pred["image_id"]) - set(m.index)
    if missing:
        raise ContractError(f"{len(missing)} image_id de predicciones no existen en el manifiesto.")
    if not (pred["label"].values == m.loc[pred["image_id"]].values).all():
        raise ContractError("Etiquetas de predicciones distintas de las del manifiesto.")
    versions = set(pred["manifest_version"]) - set(manifest["manifest_version"])
    if versions:
        raise ContractError(f"Predicciones generadas con otra versión del manifiesto: {versions}")


def assert_train_side_only(df: pd.DataFrame, split_col: str) -> None:
    """Guardia anti-fuga: la búsqueda de hiperparámetros y el entrenamiento solo
    pueden recibir filas de train/internal_val (adenda §2 y §3.1)."""
    bad = set(df[split_col].unique()) - set(TRAIN_SIDE)
    if bad:
        raise ContractError(f"Se intentó usar filas de {bad} para entrenar/ajustar. "
                            "Los conjuntos de prueba NUNCA se usan para seleccionar modelos, umbrales o hiperparámetros.")


def empty_frame(columns: Dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})
