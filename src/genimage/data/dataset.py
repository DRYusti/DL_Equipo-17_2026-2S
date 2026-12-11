"""Construcción de ``tf.data`` común a todas las arquitecturas (interfaz de carga de datos).

Orden: carga + pipeline P0/P1/P2 (uint8) -> caché VERSIONADA -> filtro de fallos
-> [shuffle] -> batch -> float32 -> [augmentation nueva por entrenamiento]
-> preprocesamiento de la arquitectura -> prefetch.

Diferencias con el notebook original (adenda §5):
* Una imagen ilegible NO se sustituye por una imagen negra: se excluye del lote
  y se registra en ``LOAD_FAILURES`` (y en ``run_info.json``).
* Un archivo INEXISTENTE no se excluye: detiene la ejecución con ``MissingImagesError``
  (suele indicar una sesión nueva de Colab sin las imágenes extraídas).
* Cada elemento conserva su índice de fila, de modo que las predicciones quedan
  asociadas a ``image_id`` y etiqueta aunque se excluya alguna imagen.
* La caché se versiona con (manifiesto, pipeline, subconjunto); si la versión no
  coincide, se invalida en lugar de reutilizarse silenciosamente.
"""
from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..common.io import get_logger, load_json, save_json, stable_hash
from .audit import AUDIT_EXCEPTIONS
from .pipelines import Pipeline

logger = get_logger()
LOAD_FAILURES: List[Dict[str, str]] = []
_LOCK = threading.Lock()


def reset_failures() -> None:
    with _LOCK:
        LOAD_FAILURES.clear()


def _cache_dir(cache_root: Path, name: str, df: pd.DataFrame, pipeline: Pipeline, manifest_version: str) -> Path:
    ids_hash = stable_hash(list(df["image_id"]), 10)
    meta = {"manifest_version": manifest_version, "pipeline": pipeline.name, "pipeline_fp": pipeline.fingerprint,
            "ids_hash": ids_hash, "n": len(df), "format_version": 1}
    d = Path(cache_root) / f"{manifest_version}_{pipeline.name}_{pipeline.fingerprint}_{name}_{ids_hash}"
    mf = d / "cache_manifest.json"
    if d.exists():
        ok = mf.exists() and load_json(mf) == meta
        if not ok:
            logger.warning("Caché %s con versión distinta: se invalida y se reconstruye.", d.name)
            shutil.rmtree(d, ignore_errors=True)
        else:
            for lock in d.glob("*.lockfile"):  # iteración interrumpida (p. ej. Colab desconectado)
                lock.unlink(missing_ok=True)
                for f in d.glob("data*"):
                    f.unlink(missing_ok=True)
                for f in d.glob("*.index"):
                    f.unlink(missing_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    save_json(meta, mf)
    return d


def base_dataset(df: pd.DataFrame, pipeline: Pipeline, data_root: Path, name: str, cache_mode: str = "none",
                 cache_root: Optional[Path] = None, manifest_version: str = "nov"):
    """Elementos (imagen uint8, ok, etiqueta float32, índice de fila) en el orden del DataFrame."""
    import tensorflow as tf
    h, w = pipeline.size
    paths = [str(Path(data_root) / p) for p in df["filepath"]]
    absent = [p for p in paths if not os.path.isfile(p)]
    if absent:  # archivo inexistente = problema de sesión/rutas, no imagen corrupta: se detiene
        from .archives import MissingImagesError
        raise MissingImagesError(
            f"Conjunto '{name}': faltan {len(absent)} de {len(paths)} imágenes en disco (p. ej. {absent[0]}). "
            "No se excluyen en silencio. Acción: ejecuta genimage.data.archives.ensure_manifest_images(cfg, manifest) "
            "para extraerlas desde los zip de Drive.")
    ids = [str(i) for i in df["image_id"]]
    labels = df["label"].astype(np.float32).values
    idx = np.arange(len(df), dtype=np.int64)

    def _py_load(path: bytes, image_id: bytes):
        p, iid = path.decode("utf-8"), image_id.decode("utf-8")
        try:
            return pipeline.load(p, iid), np.bool_(True)
        except AUDIT_EXCEPTIONS as err:
            with _LOCK:
                LOAD_FAILURES.append({"image_id": iid, "filepath": p, "error": f"{type(err).__name__}: {err}"})
            logger.error("Fallo al cargar %s (%s): se EXCLUYE (no se sustituye).", iid, err)
            return np.zeros((h, w, 3), np.uint8), np.bool_(False)

    def _load(path, image_id, y, i):
        img, ok = tf.numpy_function(_py_load, [path, image_id], [tf.uint8, tf.bool], stateful=False)
        img.set_shape((h, w, 3))
        ok.set_shape(())
        return img, ok, y, i

    ds = tf.data.Dataset.from_tensor_slices((paths, ids, labels, idx))
    ds = ds.map(tf.autograph.experimental.do_not_convert(_load), num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=True)
    if cache_mode == "memory":
        ds = ds.cache()
    elif cache_mode == "disk":
        d = _cache_dir(cache_root or Path("tf_cache"), name, df, pipeline, manifest_version)
        ds = ds.cache(str(d / "data"))
    return ds.filter(lambda img, ok, y, i: ok)


def make_dataset(df: pd.DataFrame, pipeline: Pipeline, preprocess: Callable, data_root: Path, name: str,
                 batch_size: int = 32, training: bool = False, shuffle_seed: Optional[int] = None,
                 augmenter: Any = None, with_index: bool = False, cache_mode: str = "none",
                 cache_root: Optional[Path] = None, manifest_version: str = "nov"):
    """Dataset final. ``with_index=True`` devuelve (x, y, índice) para inferencia trazable."""
    import tensorflow as tf
    if len(df) == 0:
        raise ValueError(f"El conjunto '{name}' está vacío.")
    if augmenter is not None and not training:
        raise ValueError("La augmentation solo se permite en entrenamiento.")
    ds = base_dataset(df, pipeline, data_root, name, cache_mode, cache_root, manifest_version)
    if training:
        ds = ds.shuffle(min(len(df), 4096), seed=shuffle_seed, reshuffle_each_iteration=True)
    nc = tf.autograph.experimental.do_not_convert
    ds = ds.batch(batch_size).map(nc(lambda img, ok, y, i: (tf.cast(img, tf.float32), y, i)),
                                  num_parallel_calls=tf.data.AUTOTUNE)
    if augmenter is not None:
        ds = ds.map(nc(lambda x, y, i: (tf.clip_by_value(augmenter(x, training=True), 0.0, 255.0), y, i)))
    ds = ds.map(nc(lambda x, y, i: (preprocess(x), y, i)), num_parallel_calls=tf.data.AUTOTUNE)
    if not with_index:
        ds = ds.map(nc(lambda x, y, i: (x, y)))
    return ds.prefetch(tf.data.AUTOTUNE)
