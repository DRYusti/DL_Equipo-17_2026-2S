"""Interfaces comunes entre módulos (adenda §6).

- Carga de datos:   ``DataBundle`` (dataframes del manifiesto por partición) +
                     ``genimage.data.dataset.make_dataset``.
- Construcción:     ``ArchitectureSpec.build(hparams, input_shape)``.
- Entrenamiento:    ``genimage.training.trainer.train_final(spec, ...)`` y
                     ``genimage.training.tuning.run_search(spec, ...)``.
- Inferencia:       ``genimage.training.trainer.predict_frame(...)`` -> contrato PREDICTION_COLUMNS.
- Resultados:       ``ResultStore`` (rutas estándar + validación de contratos).

Las arquitecturas (CNN, ResNet50, EfficientNet-B0) solo implementan
``ArchitectureSpec``; todo lo demás es común, de modo que cada integrante
trabaja en su archivo sin tocar el de los demás.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .contracts import (PREDICTION_COLUMNS, TEST_SIDE, TRAIN_SIDE, ContractError, assert_train_side_only,
                        validate_predictions)
from .io import load_json, run_dir, save_json, tuning_dir


@dataclass
class DataBundle:
    """Particiones de UN experimento, leídas del manifiesto común (nunca se re-particiona)."""

    experiment: str
    train: pd.DataFrame
    internal_val: pd.DataFrame
    tests: Dict[str, pd.DataFrame]          # eval_set -> filas (ADM y generadores externos)
    manifest_version: str
    data_root: Path

    @classmethod
    def from_manifest(cls, manifest: pd.DataFrame, experiment: str, data_root: Path) -> "DataBundle":
        col = f"split_{experiment}"
        if col not in manifest.columns:
            raise ContractError(f"El manifiesto no define el experimento '{experiment}'.")
        tr = manifest[manifest[col] == "train"].reset_index(drop=True)
        va = manifest[manifest[col] == "internal_val"].reset_index(drop=True)
        te = manifest[manifest[col].isin(TEST_SIDE)]
        tests = {g: d.reset_index(drop=True) for g, d in te.groupby("eval_set", sort=False)}
        if tr.empty or va.empty:
            raise ContractError(f"El experimento '{experiment}' no tiene train/internal_val en el manifiesto.")
        return cls(experiment, tr, va, tests, str(manifest["manifest_version"].iloc[0]), Path(data_root))

    def training_view(self) -> "DataBundle":
        """Copia SIN conjuntos de prueba: es lo único que reciben tuning y entrenamiento."""
        col = f"split_{self.experiment}"
        assert_train_side_only(pd.concat([self.train, self.internal_val]), col)
        return DataBundle(self.experiment, self.train, self.internal_val, {}, self.manifest_version, self.data_root)

    def subsample_train(self, fraction: float, seed: int) -> "DataBundle":
        if fraction >= 1.0:
            return self
        # Muestreo estratificado por etiqueta. Se itera explícitamente (en vez de groupby().apply)
        # porque pandas >= 3 excluye la columna de agrupación ("label") del resultado de apply.
        # Selección idéntica a la versión anterior: grupos en orden y misma semilla por grupo.
        tr = pd.concat([d.sample(frac=fraction, random_state=seed)
                        for _, d in self.train.groupby("label", sort=True)]).reset_index(drop=True)
        return DataBundle(self.experiment, tr, self.internal_val, self.tests, self.manifest_version, self.data_root)


class ArchitectureSpec(abc.ABC):
    """Contrato que implementa cada arquitectura (módulos 2, 3 y 4)."""

    name: str = ""
    pretrained: bool = False

    @abc.abstractmethod
    def define_search_space(self, hp: Any, space: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Declara los hiperparámetros en ``hp`` (keras_tuner.HyperParameters) a partir del
        espacio del YAML y devuelve el diccionario de valores elegidos."""

    @abc.abstractmethod
    def build(self, hparams: Dict[str, Any], input_shape: tuple, weights: Optional[str] = None):
        """Devuelve un ``keras.Model`` con salida sigmoide (1 unidad, float32) = score de ai."""

    @abc.abstractmethod
    def preprocess(self, x):
        """Preprocesamiento específico (después de augmentation). Entrada float32 en [0, 255]."""

    def preprocessing_description(self) -> str:
        return ""

    # Fine-tuning (solo modelos preentrenados)
    def block_groups(self, model) -> List[List[str]]:
        """Grupos de capas del extractor ordenados del ÚLTIMO al primero."""
        return []

    def gradcam_layer(self) -> Optional[str]:
        return None


@dataclass
class ResultStore:
    """Rutas estándar y escritura validada de resultados (contrato común)."""

    mode_root: Path

    def run_path(self, experiment: str, arch: str, pipeline: str, seed: int) -> Path:
        return run_dir(self.mode_root, experiment, arch, pipeline, seed)

    def tuning_path(self, arch: str, pipeline: str) -> Path:
        return tuning_dir(self.mode_root, arch, pipeline)

    def save_predictions(self, df: pd.DataFrame, path: Path, allow_synthetic: bool = False) -> Path:
        validate_predictions(df, allow_synthetic=allow_synthetic)
        path.parent.mkdir(parents=True, exist_ok=True)
        df[list(PREDICTION_COLUMNS)].to_csv(path, index=False)
        return path

    def load_all_predictions(self, experiment: Optional[str] = None, allow_synthetic: bool = False) -> pd.DataFrame:
        root = Path(self.mode_root) / "runs"
        pattern = f"{experiment}/*/*/seed_*/predictions_*.csv" if experiment else "*/*/*/seed_*/predictions_*.csv"
        files = sorted(root.glob(pattern))
        if not files:
            return pd.DataFrame(columns=list(PREDICTION_COLUMNS))
        df = pd.concat([pd.read_csv(f, dtype={"image_id": str}) for f in files], ignore_index=True)
        validate_predictions(df, allow_synthetic=allow_synthetic)
        return df

    def load_run_infos(self, experiment: Optional[str] = None) -> pd.DataFrame:
        root = Path(self.mode_root) / "runs"
        pattern = f"{experiment}/*/*/seed_*/run_info.json" if experiment else "*/*/*/seed_*/run_info.json"
        rows = []
        for f in sorted(root.glob(pattern)):
            info = load_json(f)
            info["run_path"] = str(f.parent)
            rows.append(info)
        return pd.DataFrame(rows)
