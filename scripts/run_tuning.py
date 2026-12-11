"""Integrantes 2-4: búsqueda de hiperparámetros de UNA arquitectura.

Uso:  python scripts/run_tuning.py --arch CNN --mode fast [--modality individual]
"""
import argparse

import _bootstrap  # noqa: F401
from genimage.common.config import load_config
from genimage.data.manifest import load_manifest
from genimage.experiments.runner import tune_architecture

ap = argparse.ArgumentParser()
ap.add_argument("--arch", required=True, choices=["CNN", "ResNet50", "EfficientNetB0"])
ap.add_argument("--mode", default=None)
ap.add_argument("--modality", default="controlled", choices=["controlled", "individual"])
a = ap.parse_args()
cfg = load_config(mode=a.mode)
for best in tune_architecture(cfg, a.arch, load_manifest(cfg), a.modality):
    print(best)
