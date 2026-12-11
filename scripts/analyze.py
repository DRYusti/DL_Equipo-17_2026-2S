"""Integrante 5: análisis estadístico de todas las predicciones guardadas.

Uso:  python scripts/analyze.py --mode standard [--strict]
"""
import argparse

import _bootstrap  # noqa: F401
from genimage.common.config import load_config
from genimage.experiments.runner import analyze

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default=None)
ap.add_argument("--modality", default="controlled", choices=["controlled", "individual"])
ap.add_argument("--strict", action="store_true", help="falla si faltan condiciones/semillas/generadores")
a = ap.parse_args()
res = analyze(load_config(mode=a.mode), a.modality, strict=a.strict)
print(res["completeness"].to_string(index=False))
