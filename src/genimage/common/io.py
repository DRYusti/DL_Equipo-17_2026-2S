"""Utilidades de E/S compartidas: JSON robusto, hashes de archivos y rutas estándar."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

LOGGER_NAME = "genimage"


def get_logger(log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Logger del proyecto: detalle a archivo, solo advertencias a consola."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not any(isinstance(h, logging.StreamHandler) and getattr(h, "_genimage", False) for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.WARNING)
        sh.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        sh._genimage = True  # type: ignore[attr-defined]
        logger.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
                   for h in logger.handlers):
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            logger.addHandler(fh)
    logger.propagate = False
    return logger


def to_jsonable(obj: Any) -> Any:
    """Convierte numpy, Path, NaN/inf y colecciones a tipos JSON."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def save_json(obj: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)
    tmp.replace(path)  # escritura atómica: evita JSON corruptos si Colab se desconecta
    return path


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stable_hash(payload: Any, n: int = 12) -> str:
    return hashlib.sha256(json.dumps(to_jsonable(payload), sort_keys=True).encode()).hexdigest()[:n]


def run_dir(mode_root: Path, experiment: str, arch: str, pipeline: str, seed: int) -> Path:
    """Ruta estándar de un entrenamiento definitivo (ver docs/CONTRATOS_DE_DATOS.md)."""
    return Path(mode_root) / "runs" / experiment / arch / pipeline / f"seed_{seed}"


def tuning_dir(mode_root: Path, arch: str, pipeline: str) -> Path:
    return Path(mode_root) / "tuning" / arch / pipeline


def manifest_dir(mode_root: Path) -> Path:
    return Path(mode_root) / "manifest"
