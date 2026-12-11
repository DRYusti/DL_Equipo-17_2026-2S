"""Integrantes 2-4: entrenamientos definitivos (3 semillas × P0/P1/P2 × ADM-only/multigen).

Uso:  python scripts/run_final.py --arch ResNet50 --mode standard [--pipelines P0 P1] [--seeds 42]
"""
import argparse

import _bootstrap  # noqa: F401
from genimage.common.config import load_config
from genimage.data.manifest import load_manifest
from genimage.experiments.runner import run_final_trainings

ap = argparse.ArgumentParser()
ap.add_argument("--arch", required=True, choices=["CNN", "ResNet50", "EfficientNetB0"])
ap.add_argument("--mode", default=None)
ap.add_argument("--experiments", nargs="+", default=["adm_only", "multigen"])
ap.add_argument("--pipelines", nargs="+", default=None)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
ap.add_argument("--modality", default="controlled", choices=["controlled", "individual"])
a = ap.parse_args()
cfg = load_config(mode=a.mode)
print(run_final_trainings(cfg, a.arch, load_manifest(cfg), a.experiments, a.pipelines, a.seeds, a.modality))
