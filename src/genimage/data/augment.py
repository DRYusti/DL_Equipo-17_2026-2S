"""Data augmentation moderada (solo entrenamiento).

Se crea una instancia NUEVA de las capas en cada entrenamiento (adenda §5):
compartir un mismo objeto entre modelos/semillas encadenaba el estado de sus
generadores aleatorios y hacía que el orden de ejecución alterara los resultados.
"""
from __future__ import annotations

from typing import Any, Dict


def build_augmenter(params: Dict[str, Any], seed: int):
    import keras
    L = keras.layers
    return keras.Sequential([
        L.RandomFlip("horizontal", seed=seed),
        L.RandomRotation(params["rotation"], fill_mode="reflect", seed=seed + 1),
        L.RandomZoom(params["zoom"], fill_mode="reflect", seed=seed + 2),
        L.RandomTranslation(params["translation"], params["translation"], fill_mode="reflect", seed=seed + 3),
        L.RandomBrightness(params["brightness"], value_range=(0, 255), seed=seed + 4),
        L.RandomContrast(params["contrast"], value_range=(0, 255), seed=seed + 5),
    ], name=f"augmentation_s{seed}")
