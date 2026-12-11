"""Módulo 4 — EfficientNet-B0 preentrenada en ImageNet (Integrante 4).

En Keras, EfficientNet-B0 incluye Rescaling + Normalization internos: recibe
píxeles en [0, 255] y su ``preprocess_input`` es la identidad (no se reescala
fuera, para evitar doble normalización). Bloques MBConv contados desde el final:
[top + block7a], block6d, block6c, ...
"""
from __future__ import annotations

from .transfer import TransferSpec


class EfficientNetB0Spec(TransferSpec):
    name = "EfficientNetB0"
    block_pattern = r"^(block\d+[a-z])_"
    top_prefix = "top_"
    _gradcam_layer = "top_activation"

    def constructor(self):
        import keras
        return keras.applications.EfficientNetB0

    def preprocess(self, x):
        return x  # identidad: el modelo reescala internamente

    def preprocessing_description(self) -> str:
        return "identidad (EfficientNetB0 de Keras incluye Rescaling+Normalization; entrada [0,255])"
