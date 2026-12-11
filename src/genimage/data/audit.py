"""Inventario y auditoría de imágenes (Integrante 1).

Cada archivo se lee una sola vez: SHA-256, ``Image.verify()``, decodificación
completa (detecta truncados), dimensiones, modo, formato, calidad JPEG estimada,
submuestreo de croma y pHash. Los archivos inválidos se MARCAN (``is_valid=False``)
y quedan fuera del manifiesto; nunca se sustituyen por imágenes negras ni se
modifican los originales.
"""
from __future__ import annotations

import hashlib
import io
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from ..common.io import get_logger, stable_hash
from .archives import norm_name, required_per_class

logger = get_logger()
AUDIT_EXCEPTIONS = (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError)
AUDIT_COLUMNS = ["filepath", "filename", "generator", "original_split", "class_name", "label", "extension",
                 "file_size_bytes", "width", "height", "aspect_ratio", "mode", "channels", "pil_format",
                 "jpeg_quality_est", "chroma_subsampling", "is_valid", "error_message", "sha256", "phash"]

# Tabla de cuantización de luminancia estándar (IJG, calidad 50), orden natural.
_STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                      14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
                      92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)
_ZIGZAG = np.array([0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,
                    6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45,
                    38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])
_SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


def to_rgb(im: Image.Image) -> Image.Image:
    """Convierte cualquier modo de Pillow a RGB en memoria (sin tocar el archivo)."""
    if im.mode == "RGB":
        return im
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(im, dtype=np.float32)
        arr = arr - arr.min()
        mx = float(arr.max())
        arr = arr / mx * 255.0 if mx > 0 else arr
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    if im.mode == "P":
        im = im.convert("RGBA")
    return im.convert("RGB")


def estimate_jpeg_quality(im: Image.Image) -> float:
    """Calidad JPEG aproximada (escala IJG 1-100) a partir de la tabla de luminancia."""
    q = getattr(im, "quantization", None)
    if not q or 0 not in q:
        return float("nan")
    table = np.asarray(q[0], dtype=float)
    if table.size != 64:
        return float("nan")
    # Pillow >= 8 devuelve la tabla en orden natural; versiones antiguas en zigzag.
    ratio_nat = np.mean(table / _STD_LUMA)
    ratio_zz = np.mean(table / _STD_LUMA[_ZIGZAG])
    scale = 100.0 * min(ratio_nat, ratio_zz)
    if scale <= 0:
        return 100.0
    quality = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return float(np.clip(round(quality, 1), 1, 100))


def chroma_subsampling(im: Image.Image) -> str:
    if im.format != "JPEG":
        return "n/a"
    try:
        from PIL import JpegImagePlugin
        return _SUBSAMPLING.get(JpegImagePlugin.get_sampling(im), "otro")
    except (AttributeError, ImportError, ValueError):
        return "desconocido"


def audit_image(path: Path, min_side: int = 32, compute_phash: bool = True) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"file_size_bytes": None, "width": None, "height": None, "aspect_ratio": None,
                           "mode": None, "channels": None, "pil_format": None, "jpeg_quality_est": float("nan"),
                           "chroma_subsampling": "n/a", "is_valid": False, "error_message": "", "sha256": None,
                           "phash": None}
    try:
        data = Path(path).read_bytes()
    except OSError as err:
        rec["error_message"] = f"no se pudo leer: {err}"
        return rec
    rec["file_size_bytes"] = len(data)
    if not data:
        rec["error_message"] = "archivo vacío (0 bytes)"
        return rec
    rec["sha256"] = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            rec["pil_format"] = im.format
            rec["jpeg_quality_est"] = estimate_jpeg_quality(im)
            rec["chroma_subsampling"] = chroma_subsampling(im)
            im.load()
            w, h = im.size
            rec.update(width=w, height=h, mode=im.mode, channels=len(im.getbands()),
                       aspect_ratio=round(w / h, 4) if h else None)
            if w < min_side or h < min_side:
                rec["error_message"] = f"dimensiones no válidas ({w}x{h} < {min_side})"
                return rec
            if compute_phash:
                import imagehash
                rec["phash"] = str(imagehash.phash(to_rgb(im)))
    except AUDIT_EXCEPTIONS as err:
        rec["error_message"] = f"{type(err).__name__}: {err}"
        return rec
    rec["is_valid"] = True
    return rec


# ------------------------------------------------------------------ estructura
def resolve_dir(parent: Optional[Path], name: str) -> Optional[Path]:
    if parent is None:
        return None
    exact = parent / name
    if exact.is_dir():
        return exact
    if not parent.is_dir():
        return None
    matches = [p for p in parent.iterdir() if p.is_dir() and norm_name(p.name) == norm_name(name)]
    return matches[0] if len(matches) == 1 else None


def list_images(folder: Path, exts: Sequence[str]) -> List[str]:
    with os.scandir(folder) as it:
        return sorted(e.name for e in it if e.is_file() and os.path.splitext(e.name)[1].lower() in exts)


def scan_structure(cfg, data_root: Path) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str], Path]]:
    """Tabla (generador, split, clase, existe, n_imagenes) y mapa de carpetas."""
    ds = cfg["dataset"]
    exts = tuple(ds["valid_extensions"])
    rows, folder_map = [], {}
    for gen, gdir in ds["generator_dirs"].items():
        gpath = resolve_dir(data_root, gdir)
        for split, sdir in ds["split_dirs"].items():
            spath = resolve_dir(gpath, sdir)
            for cls, cdir in ds["class_dirs"].items():
                cpath = resolve_dir(spath, cdir)
                n = len(list_images(cpath, exts)) if cpath else 0
                if cpath:
                    folder_map[(gen, split, cls)] = cpath
                rows.append({"generator": gen, "split": split, "class_name": cls, "exists": cpath is not None,
                             "n_images": n})
    return pd.DataFrame(rows), folder_map


def audit_specs(cfg, structure: pd.DataFrame) -> List[Tuple[str, str, str]]:
    """Carpetas que se auditan: ADM train/val, val externos y train multigenerador."""
    ds, mg = cfg["dataset"], cfg["multigenerator"]
    avail = {(r.generator, r.split, r.class_name) for r in structure.itertuples() if r.exists and r.n_images > 0}
    specs = []
    for gen in [ds["train_generator"]] + list(ds["external_generators"]):
        splits = ["val"]
        if gen == ds["train_generator"] or (mg.get("enabled") and gen in mg["train_generators"]):
            splits = ["train", "val"]
        for split in splits:
            for cls in ds["class_dirs"]:
                if (gen, split, cls) in avail:
                    specs.append((gen, split, cls))
    return specs


def candidate_files(cfg, folder: Path, gen: str, split: str, cls: str) -> List[str]:
    names = list_images(folder, tuple(cfg["dataset"]["valid_extensions"]))
    cap = required_per_class(cfg, gen, split)
    if len(names) > cap:
        rng = random.Random(f"{cfg['seeds']['sampling']}-{gen}-{split}-{cls}")
        names = sorted(rng.sample(names, cap))
    return names


def run_audit(cfg, data_root: Path, folder_map: Dict[Tuple[str, str, str], Path],
              specs: Sequence[Tuple[str, str, str]], cache_dir: Optional[Path] = None,
              rebuild: bool = False) -> pd.DataFrame:
    """Audita (en paralelo) las carpetas indicadas, con caché versionada en CSV."""
    labels = cfg.label_map
    min_side = int(cfg["dataset"]["min_image_side"])
    jobs = []
    for gen, split, cls in specs:
        folder = folder_map[(gen, split, cls)]
        for name in candidate_files(cfg, folder, gen, split, cls):
            jobs.append((gen, split, cls, folder / name))
    key = stable_hash({"root": str(data_root), "jobs": [str(j[3].relative_to(data_root)) for j in jobs],
                       "min_side": min_side, "v": 2})
    cache_file = Path(cache_dir) / f"audit_{key}.csv" if cache_dir else None
    if cache_file and cache_file.exists() and not rebuild:
        df = pd.read_csv(cache_file, dtype={"sha256": "string", "phash": "string", "error_message": "string",
                                            "mode": "string", "pil_format": "string",
                                            "chroma_subsampling": "string"}, keep_default_na=False,
                         na_values=[""])
        df["error_message"] = df["error_message"].fillna("")
        df["is_valid"] = df["is_valid"].astype(str).str.lower().isin(["true", "1"])
        return df

    def _work(job):
        gen, split, cls, path = job
        rec = audit_image(path, min_side=min_side)
        rec.update(filepath=path.relative_to(data_root).as_posix(), filename=path.name, generator=gen,
                   original_split=split, class_name=cls, label=labels[cls], extension=path.suffix.lower())
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=int(cfg["audit"]["num_workers"])) as pool:
        records = list(pool.map(_work, jobs))
    df = pd.DataFrame(records, columns=AUDIT_COLUMNS) if records else pd.DataFrame(columns=AUDIT_COLUMNS)
    logger.info("Auditoría de %d archivos en %.1f s", len(df), time.time() - t0)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_file, index=False)
    return df
