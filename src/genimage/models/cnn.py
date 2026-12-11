"""Módulo 2 — CNN propia entrenada desde cero (Integrante 2).

Implementa ``ArchitectureSpec``. El espacio de búsqueda está en
configs/tuning/cnn.yaml; la justificación se documenta en docs/HIPERPARAMETROS.md.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..common.interfaces import ArchitectureSpec
from .common import declare_hparams


class CNNSpec(ArchitectureSpec):
    name = "CNN"
    pretrained = False

    def define_search_space(self, hp, space):
        return declare_hparams(hp, space)

    def build(self, hparams: Dict[str, Any], input_shape: tuple, weights: Optional[str] = None):
        import keras
        L = keras.layers
        reg = keras.regularizers.l2(float(hparams["l2"])) if hparams.get("l2") else None
        act = hparams["activation"]
        k = int(hparams["kernel_size"])
        inputs = keras.Input(shape=input_shape, name="input_image")
        x = inputs
        for i in range(int(hparams["n_blocks"])):
            f = min(512, int(round(int(hparams["base_filters"]) * float(hparams["filter_growth"]) ** i)))
            n_convs = 1 if i == 0 else 2
            for j in range(n_convs):
                x = L.Conv2D(f, k, padding="same", use_bias=False, kernel_regularizer=reg, name=f"conv{i + 1}{'ab'[j]}")(x)
                x = L.BatchNormalization(name=f"bn{i + 1}{'ab'[j]}")(x)
                x = L.Activation(act, name=f"act{i + 1}{'ab'[j]}")(x)
            pool = L.MaxPooling2D if hparams["pooling"] == "max" else L.AveragePooling2D
            x = pool(2, name=f"pool{i + 1}")(x)
            if i >= 2:
                x = L.SpatialDropout2D(0.1, name=f"sdrop{i + 1}")(x)
        x = L.GlobalAveragePooling2D(name="gap")(x)
        x = L.Dropout(float(hparams["dropout"]), name="dropout1")(x)
        x = L.Dense(int(hparams["dense_units"]), activation=act, kernel_regularizer=reg, name="dense")(x)
        x = L.Dropout(float(hparams["dropout"]), name="dropout2")(x)
        outputs = L.Dense(1, activation="sigmoid", dtype="float32", name="pred")(x)
        return keras.Model(inputs, outputs, name="CNN")

    def preprocess(self, x):
        return x / 255.0

    def preprocessing_description(self) -> str:
        return "x / 255 -> [0, 1]"

    def gradcam_layer(self) -> Optional[str]:
        return None  # detección automática de la última capa convolucional/activación 4D
