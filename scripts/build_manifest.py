"""Integrante 1: extrae la muestra (opcional) y construye el manifiesto COMÚN del modo.

Uso:  python scripts/build_manifest.py --mode fast [--extract] [--overwrite]
"""
import argparse

import _bootstrap  # noqa: F401
from genimage.common.config import load_config
from genimage.data.archives import extract_sample
from genimage.data.manifest import build_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default=None, choices=["dev", "fast", "standard", "extended"])
ap.add_argument("--extract", action="store_true", help="extraer antes la muestra desde los zip de Drive")
ap.add_argument("--overwrite", action="store_true", help="regenerar un manifiesto existente (acordarlo con el equipo)")
a = ap.parse_args()
cfg = load_config(mode=a.mode)
if a.extract:
    print(extract_sample(cfg).to_string(index=False))
man = build_manifest(cfg, overwrite=a.overwrite)
print(f"Manifiesto {man['manifest_version'].iloc[0]}: {len(man)} imágenes -> {cfg.mode_root / 'manifest'}")
