"""Registro de arquitecturas (interfaz común de construcción de modelos)."""
from __future__ import annotations

from ..common.interfaces import ArchitectureSpec
from .cnn import CNNSpec
from .efficientnet import EfficientNetB0Spec
from .resnet50 import ResNet50Spec

REGISTRY = {"CNN": CNNSpec, "ResNet50": ResNet50Spec, "EfficientNetB0": EfficientNetB0Spec}


def get_spec(name: str) -> ArchitectureSpec:
    if name not in REGISTRY:
        raise KeyError(f"Arquitectura desconocida '{name}'. Opciones: {list(REGISTRY)}")
    return REGISTRY[name]()
