"""Carga y validación de la configuración común (configs/*.yaml).

La configuración se lee siempre desde los YAML del repositorio y puede
sobrescribirse puntualmente con ``overrides`` (diccionario anidado) o con
variables de entorno ``GENIMAGE_<SECCION>__<CLAVE>`` (útil en pruebas).
Los valores dependientes del modo (dev/fast/standard/extended) se resuelven con
:meth:`Config.by_mode`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

MODES = ("dev", "fast", "standard", "extended")
ARCHITECTURES = ("CNN", "ResNet50", "EfficientNetB0")
PIPELINES = ("P0", "P1", "P2")
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"
TUNING_FILES = {"CNN": "cnn.yaml", "ResNet50": "resnet50.yaml", "EfficientNetB0": "efficientnetb0.yaml"}


def deep_update(base: Dict[str, Any], upd: Mapping[str, Any]) -> Dict[str, Any]:
    """Actualiza recursivamente ``base`` con ``upd`` (devuelve ``base``)."""
    for k, v in upd.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _env_overrides() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in os.environ.items():
        if not key.startswith("GENIMAGE_") or "__" not in key:
            continue
        section, name = key[len("GENIMAGE_"):].lower().split("__", 1)
        out.setdefault(section, {})[name] = yaml.safe_load(value)
    return out


@dataclass
class Config:
    """Configuración resuelta. ``raw`` es el diccionario completo (serializable)."""

    raw: Dict[str, Any]
    pipelines: Dict[str, Dict[str, Any]]
    tuning_common: Dict[str, Any]
    tuning: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # ------------------------------------------------------------------ acceso
    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def mode(self) -> str:
        return self.raw["project"]["mode"]

    @property
    def is_scientific(self) -> bool:
        """Solo standard/extended producen resultados aptos para el informe."""
        return self.mode in ("standard", "extended")

    def by_mode(self, value: Any) -> Any:
        """Si ``value`` es un dict indexado por modo, devuelve el valor del modo actual."""
        if isinstance(value, Mapping) and set(value) & set(MODES):
            if self.mode not in value:
                raise KeyError(f"Falta el valor para el modo '{self.mode}' en {dict(value)}")
            return value[self.mode]
        return value

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                return default
            cur = cur[part]
        return self.by_mode(cur)

    # ------------------------------------------------------------------ rutas
    @property
    def data_root(self) -> Path:
        p = self.raw["paths"]
        if p.get("data_root"):
            return Path(p["data_root"])
        if self.mode == "dev":
            return Path(p["dev_extract_root"])
        if not p.get("extract_from_archives", True):
            raise ValueError("paths.extract_from_archives=false requiere definir paths.data_root "
                             "(carpeta con GENERADOR/train|val/ai|nature ya descomprimida).")
        return Path(p["extract_root"])

    @property
    def output_root(self) -> Path:
        return Path(self.raw["paths"]["output_root"])

    @property
    def mode_root(self) -> Path:
        """Carpeta de artefactos del modo actual (los modos nunca se mezclan)."""
        return self.output_root / self.mode

    @property
    def cache_root(self) -> Path:
        return Path(self.raw["paths"]["cache_root"])

    @property
    def image_size(self) -> tuple:
        h, w = self.raw["image"]["size"]
        return int(h), int(w)

    @property
    def training_seeds(self) -> List[int]:
        return [int(s) for s in self.raw["seeds"]["training"]]

    @property
    def label_map(self) -> Dict[str, int]:
        return dict(self.raw["dataset"]["class_to_label"])

    def sampling_budget(self) -> Dict[str, int]:
        return dict(self.raw["sampling"][self.mode])

    def tuning_budget(self) -> Dict[str, Any]:
        return dict(self.tuning_common["budgets"][self.mode])

    def fingerprint(self, *sections: str) -> str:
        """Hash corto y estable de las secciones indicadas (para versionar artefactos)."""
        payload = {s: self.raw.get(s) for s in sections} if sections else self.raw
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return {"base": self.raw, "pipelines": self.pipelines, "tuning_common": self.tuning_common,
                "tuning": self.tuning}


def load_config(mode: Optional[str] = None, overrides: Optional[Mapping[str, Any]] = None,
                config_dir: Path = CONFIG_DIR) -> Config:
    """Lee configs/*.yaml, aplica overrides (env y argumento) y valida."""
    raw = load_yaml(config_dir / "base.yaml")
    deep_update(raw, _env_overrides())
    if overrides:
        deep_update(raw, overrides)
    if mode is not None:
        raw["project"]["mode"] = mode
    pipelines = load_yaml(config_dir / "pipelines.yaml")
    tuning_common = load_yaml(config_dir / "tuning" / "common.yaml")
    tuning = {arch: load_yaml(config_dir / "tuning" / fname) for arch, fname in TUNING_FILES.items()}
    if overrides and "pipelines" in overrides:
        deep_update(pipelines, overrides["pipelines"])
    if overrides and "tuning_common" in overrides:
        deep_update(tuning_common, overrides["tuning_common"])
    cfg = Config(raw=raw, pipelines=pipelines, tuning_common=tuning_common, tuning=tuning)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    """Valida el protocolo. Lanza ValueError con la causa y la acción sugerida."""
    errors: List[str] = []
    r = cfg.raw
    if cfg.mode not in MODES:
        errors.append(f"project.mode='{cfg.mode}' debe ser uno de {MODES}.")
    ds = r["dataset"]
    if ds["class_to_label"] != {"nature": 0, "ai": 1}:
        errors.append("dataset.class_to_label debe ser exactamente {nature: 0, ai: 1}.")
    if ds["train_generator"] in ds["external_generators"]:
        errors.append("El generador de entrenamiento no puede estar entre los externos (fuga de dominio).")
    unknown = [g for g in ds["external_generators"] + r["multigenerator"]["train_generators"]
               if g not in ds["generator_dirs"]]
    if unknown:
        errors.append(f"Generadores no definidos en generator_dirs: {unknown}")
    if not 0 < ds["validation_fraction"] < 1:
        errors.append("dataset.validation_fraction debe estar en (0, 1).")
    seeds = r["seeds"]
    if len(set(int(s) for s in seeds["training"])) < 3:
        errors.append("Se requieren al menos tres semillas de entrenamiento distintas (adenda §2).")
    if seeds["sampling"] in seeds["training"] or seeds["split"] in seeds["training"] or seeds["sampling"] == seeds["split"]:
        errors.append("Las semillas de muestreo, partición y entrenamiento deben ser distintas (adenda §2).")
    for p in r["experiment"]["pipelines"]:
        if p not in cfg.pipelines:
            errors.append(f"Pipeline '{p}' no definido en configs/pipelines.yaml.")
    if r["experiment"]["tuning_reference_pipeline"] not in r["experiment"]["pipelines"]:
        errors.append("experiment.tuning_reference_pipeline debe ser uno de experiment.pipelines.")
    for a in r["experiment"]["architectures"]:
        if a not in ARCHITECTURES:
            errors.append(f"Arquitectura desconocida: {a}")
    if r["evaluation"]["threshold_strategy"] not in ("f1_macro", "youden"):
        errors.append("evaluation.threshold_strategy debe ser 'f1_macro' o 'youden'.")
    tc = cfg.tuning_common
    if tc["method"] not in ("bayesian", "hyperband", "random"):
        errors.append("tuning.method debe ser bayesian | hyperband | random.")
    b = tc["budgets"]
    ranges = {"fast": (3, 5), "standard": (15, 25), "extended": (40, 50)}
    for m, (lo, hi) in ranges.items():
        if not lo <= int(b[m]["max_trials"]) <= hi:
            errors.append(f"budgets.{m}.max_trials={b[m]['max_trials']} fuera del rango [{lo}, {hi}] (adenda §3.3).")
    if errors:
        raise ValueError("Configuración inválida:\n - " + "\n - ".join(errors) +
                         "\nAcción: corrige configs/*.yaml o los overrides.")
