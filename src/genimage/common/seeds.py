"""Gestión de semillas separadas (muestreo, partición, entrenamiento) y determinismo."""
from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class SeedPlan:
    """Semillas independientes. Muestreo y partición son FIJAS para todo el equipo;
    solo ``training`` cambia entre réplicas (42, 123, 2026)."""

    sampling: int
    split: int
    training: List[int]
    tuning: int
    bootstrap: int
    augmentation_offset: int = 1000

    @classmethod
    def from_config(cls, cfg) -> "SeedPlan":
        s = cfg["seeds"]
        return cls(sampling=int(s["sampling"]), split=int(s["split"]),
                   training=[int(x) for x in s["training"]], tuning=int(s["tuning"]),
                   bootstrap=int(s["bootstrap"]), augmentation_offset=int(s.get("augmentation_offset", 1000)))

    def augmentation_seed(self, training_seed: int) -> int:
        return int(training_seed) + self.augmentation_offset


def derived_seed(*parts) -> int:
    """Semilla estable derivada de varias partes (independiente de PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)


def set_global_seed(seed: int, op_determinism: bool = False) -> None:
    """Fija Python, NumPy y (si está instalado) TensorFlow/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras
        keras.utils.set_random_seed(seed)
        if op_determinism:
            import tensorflow as tf
            tf.config.experimental.enable_op_determinism()
    except ImportError:  # módulos sin TF (p. ej. evaluación) siguen funcionando
        pass
