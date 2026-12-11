"""Pipelines de preprocesamiento comparables P0 / P1 / P2 (Integrante 1).

Operan con Pillow sobre la imagen ORIGINAL (en memoria) y devuelven ``uint8``
HxWx3 en [0, 255]. Son deterministas por ``image_id`` (la calidad JPEG de P2
depende de (semilla, image_id)), por lo que su salida puede cachearse con
seguridad. La configuración completa del pipeline se guarda junto a cada modelo
(``preprocessing.json``) y forma parte de la clave de caché.

* P0 — original: letterbox con padding negro (aspecto preservado).
* P1 — recorte cuadrado central + redimensionamiento homogéneo (sin padding).
* P2 — P1 + control de resolución (resolución intermedia común) + recompresión
        JPEG homogénea en ambas clases (mitiga el atajo PNG vs JPEG).
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps

from ..common.io import stable_hash
from ..common.seeds import derived_seed
from .audit import to_rgb

_RESAMPLE = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR,
             "lanczos": Image.Resampling.LANCZOS, "nearest": Image.Resampling.NEAREST}


@dataclass(frozen=True)
class Pipeline:
    name: str
    params: Dict[str, Any]
    size: Tuple[int, int]  # (alto, ancho)

    @property
    def fingerprint(self) -> str:
        return stable_hash({"name": self.name, "params": self.params, "size": list(self.size), "v": 1}, 10)

    def describe(self) -> Dict[str, Any]:
        """Configuración que se guarda junto a cada modelo exportado."""
        return {"pipeline": self.name, "fingerprint": self.fingerprint, "image_size": list(self.size),
                "params": self.params, "output": "uint8 RGB [0,255] antes del preprocesamiento de la arquitectura"}

    # ------------------------------------------------------------------ núcleo
    def apply(self, im: Image.Image, image_id: str = "") -> Image.Image:
        h, w = self.size
        im = to_rgb(im)
        p = self.params
        resample = _RESAMPLE[p.get("resample", "bicubic")]
        geometry = p["geometry"]
        if geometry == "pad":
            color = tuple(p.get("pad_color", (0, 0, 0)))
            return ImageOps.pad(im, (w, h), method=resample, color=color, centering=(0.5, 0.5))
        if geometry != "center_square_crop":
            raise ValueError(f"Geometría desconocida: {geometry}")
        im = center_square_crop(im)
        rc = p.get("resolution_control")
        if rc:
            s = int(rc["intermediate_size"])
            im = im.resize((s, s), _RESAMPLE[rc.get("resample", "lanczos")], reducing_gap=None)
        im = im.resize((w, h), resample)
        rec = p.get("recompress")
        if rec:
            im = jpeg_roundtrip(im, quality_for(image_id, rec), rec.get("subsampling", "4:2:0"))
        return im

    def load(self, path: str, image_id: str = "") -> np.ndarray:
        with Image.open(path) as im:
            im.load()
            out = self.apply(im, image_id)
        arr = np.asarray(out, dtype=np.uint8)
        if arr.shape != (self.size[0], self.size[1], 3):
            raise ValueError(f"Forma inesperada {arr.shape} tras el pipeline {self.name}")
        return arr


def center_square_crop(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s))


def quality_for(image_id: str, rec: Dict[str, Any]) -> int:
    lo, hi = int(rec["quality_min"]), int(rec["quality_max"])
    return lo + derived_seed(rec.get("seed", 0), image_id) % (hi - lo + 1)


def jpeg_roundtrip(im: Image.Image, quality: int, subsampling: str = "4:2:0") -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality), subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as tmp:
        return tmp.convert("RGB")


def get_pipeline(cfg, name: str) -> Pipeline:
    if name not in cfg.pipelines:
        raise KeyError(f"Pipeline '{name}' no definido en configs/pipelines.yaml")
    params = {k: v for k, v in cfg.pipelines[name].items() if k != "description"}
    return Pipeline(name=name, params=params, size=cfg.image_size)
