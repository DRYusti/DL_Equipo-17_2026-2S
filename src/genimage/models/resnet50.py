"""Módulo 3 — ResNet50 preentrenada en ImageNet (Integrante 3).

Fase 1: extractor congelado, se entrena la cabeza. Fase 2: descongelamiento
progresivo de los últimos ``unfreeze_blocks`` bloques residuales (conv5_block3,
conv5_block2, ...), con BatchNormalization congeladas. Preprocesamiento estilo
*caffe* (RGB->BGR y resta de la media de ImageNet), que espera [0, 255].
"""
from __future__ import annotations

from .transfer import TransferSpec


class ResNet50Spec(TransferSpec):
    name = "ResNet50"
    block_pattern = r"^(conv\d_block\d+)_"
    top_prefix = None
    _gradcam_layer = "conv5_block3_out"

    def constructor(self):
        import keras
        return keras.applications.ResNet50

    def preprocess(self, x):
        import keras
        return keras.applications.resnet50.preprocess_input(x)

    def preprocessing_description(self) -> str:
        return "keras.applications.resnet50.preprocess_input (caffe: RGB->BGR, resta media ImageNet; entrada [0,255])"
