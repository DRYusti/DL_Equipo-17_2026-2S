"""Dataset de DESARROLLO: subconjunto pequeño extraído de GenImage (zip de Drive) + manifiesto dev.

Uso (Colab):  python scripts/make_dev_dataset.py
"""
import _bootstrap  # noqa: F401
from genimage.common.config import load_config
from genimage.data.manifest import ensure_manifest

cfg = load_config(mode="dev")
man = ensure_manifest(cfg)
print(f"Dataset dev en {cfg.data_root}; manifiesto {man['manifest_version'].iloc[0]} ({len(man)} imágenes).")
