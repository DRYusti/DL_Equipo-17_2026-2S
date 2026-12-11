"""Manifiesto COMÚN del dataset (Integrante 1; lo consumen todos).

Un único ``manifest.csv`` por modo define, para cada imagen, su identificador,
etiqueta y partición en los dos experimentos (ADM-only y multigenerador).
Nadie más genera particiones: los módulos 2-5 solo leen este archivo.

Diseño (adenda §1, §2, §5, §7):
* Semilla de MUESTREO para elegir imágenes y semilla de PARTICIÓN para
  train/internal_val, ambas distintas de las semillas de entrenamiento.
* El muestreo usa un orden determinista por imagen (hash de semilla + ruta), de
  modo que las selecciones son anidadas: la parte ADM del experimento
  multigenerador es un subconjunto de la selección ADM-only, y la muestra de
  ``fast`` está contenida en la de ``standard``.
* Multigenerador con el MISMO presupuesto total por clase que ADM-only.
* Conjuntos de prueba COMPARTIDOS (idénticos) entre experimentos.
* Versión del manifiesto = hash del contenido; se guarda en cada artefacto.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..common.contracts import MANIFEST_COLUMNS, TEST_SIDE, TRAIN_SIDE, ContractError, validate_manifest
from ..common.io import get_logger, load_json, manifest_dir, save_json, stable_hash
from .audit import audit_specs, run_audit, scan_structure
from .duplicates import (PHashStats, apply_exact_policy, exact_duplicate_groups, limitations_report,
                         near_duplicate_pairs, phash_dedupe_pool, phash_int)

logger = get_logger()


def image_id_for(filepath: str) -> str:
    return "img_" + hashlib.sha1(filepath.encode("utf-8")).hexdigest()[:16]


def deterministic_order(df: pd.DataFrame, seed: int, salt: str) -> pd.DataFrame:
    """Ordena filas por hash(seed, salt, filepath): estable e independiente del tamaño del pool."""
    keys = [hashlib.sha256(f"{seed}|{salt}|{p}".encode()).hexdigest() for p in df["filepath"]]
    return df.assign(_k=keys).sort_values("_k").drop(columns="_k")


def balanced_take(pool: pd.DataFrame, n_per_class: int, seed: int, salt: str, context: str) -> pd.DataFrame:
    """Toma hasta n por clase de forma balanceada (mínimo común entre clases)."""
    counts = {lab: int((pool["label"] == lab).sum()) for lab in (0, 1)}
    n = min(n_per_class, min(counts.values()))
    if n < n_per_class:
        logger.warning("%s: solo hay %s imágenes por clase disponibles (< %d). Se usan %d por clase.",
                       context, counts, n_per_class, n)
    parts = [deterministic_order(pool[pool["label"] == lab], seed, f"{salt}|{lab}").head(n) for lab in (0, 1)]
    return pd.concat(parts)


def stratified_split(df: pd.DataFrame, frac_val: float, seed: int, strat_cols: List[str]) -> Tuple[pd.Index, pd.Index]:
    """Partición estratificada determinista (por hash) => índices (train, internal_val)."""
    tr_idx, va_idx = [], []
    for _, g in df.groupby(strat_cols, sort=True):
        g = deterministic_order(g, seed, "split")
        n_val = int(round(len(g) * frac_val))
        if len(g) >= 2:
            n_val = min(max(n_val, 1), len(g) - 1)
        va_idx += list(g.index[:n_val])
        tr_idx += list(g.index[n_val:])
    return pd.Index(tr_idx), pd.Index(va_idx)


def multigen_quota(total: int, gens: List[str]) -> Dict[str, int]:
    """Reparte el presupuesto total por clase entre generadores (resto a los primeros)."""
    base, rest = divmod(total, len(gens))
    return {g: base + (1 if i < rest else 0) for i, g in enumerate(gens)}


def build_manifest(cfg, data_root: Optional[Path] = None, out_dir: Optional[Path] = None,
                   rebuild_audit: bool = False, overwrite: bool = False) -> pd.DataFrame:
    """Construye, verifica y guarda el manifiesto del modo actual."""
    t0 = time.time()
    data_root = Path(data_root or cfg.data_root)
    out_dir = Path(out_dir or manifest_dir(cfg.mode_root))
    if (out_dir / "manifest.csv").exists() and not overwrite:
        raise FileExistsError(f"Ya existe un manifiesto congelado en {out_dir}. Todo el equipo debe usar el mismo. "
                              "Usa load_manifest(); pasa overwrite=True solo si el equipo acordó regenerarlo.")
    ds, mg, seeds = cfg["dataset"], cfg["multigenerator"], cfg["seeds"]
    budget = cfg.sampling_budget()
    s_seed, p_seed = int(seeds["sampling"]), int(seeds["split"])

    structure, folder_map = scan_structure(cfg, data_root)
    tg = ds["train_generator"]
    for cls in ds["class_dirs"]:
        for split in ("train", "val"):
            if (tg, split, cls) not in folder_map:
                raise FileNotFoundError(f"Falta la carpeta obligatoria {tg}/{split}/{cls} en {data_root}.")
    specs = audit_specs(cfg, structure)
    audit = run_audit(cfg, data_root, folder_map, specs, cache_dir=cfg.output_root / "_audit_cache",
                      rebuild=rebuild_audit)
    audit["exclusion_reason"] = np.where(audit["is_valid"], "", "invalida: " + audit["error_message"].astype(str))

    # ---- Duplicados exactos (registro + política)
    train_mask = audit["original_split"] == "train"
    sha_groups = exact_duplicate_groups(audit)
    audit, leaks = apply_exact_policy(audit, train_mask)

    # ---- pHash: casi-duplicados dentro del pool de entrenamiento (todos los generadores de train)
    stats = PHashStats(int(cfg["audit"]["phash_max_distance"]), int(cfg["audit"]["phash_max_bucket"]))
    clean = audit[audit["is_valid"] & (audit["exclusion_reason"] == "")]
    phash_on = clean["phash"].notna().all() and len(clean) > 0
    train_pool = clean[clean["original_split"] == "train"]
    ph_groups = pd.DataFrame()
    if phash_on:
        excl, ph_groups = phash_dedupe_pool(train_pool, stats.max_distance, stats)
        if len(excl):
            audit.loc[excl["index"].values, "exclusion_reason"] = excl["motivo"].values
            train_pool = train_pool.drop(index=excl["index"].values)
    train_hashes = [phash_int(h) for h in train_pool["phash"]] if phash_on else []

    # ---- ADM-only: selección balanceada + partición estratificada
    adm_pool = train_pool[train_pool["generator"] == tg]
    adm_sel = balanced_take(adm_pool, int(budget["train_per_class"]), s_seed, "train", f"{tg}/train")
    if adm_sel["label"].nunique() < 2:
        raise ValueError("El entrenamiento ADM no contiene ambas clases tras la limpieza.")
    tr_i, va_i = stratified_split(adm_sel, float(ds["validation_fraction"]), p_seed, ["label"])

    # ---- Multigenerador con el MISMO presupuesto total por clase
    mg_rows = pd.DataFrame(columns=adm_sel.columns)
    mg_tr_i, mg_va_i = pd.Index([]), pd.Index([])
    missing_mg: List[str] = []
    if mg.get("enabled"):
        gens = [g for g in mg["train_generators"] if (train_pool["generator"] == g).any()]
        missing_mg = [g for g in mg["train_generators"] if g not in gens]
        quota = multigen_quota(int(budget["train_per_class"]), gens)
        parts = []
        for g in gens:
            # misma clave de orden que ADM-only => la parte ADM es subconjunto de adm_sel
            parts.append(balanced_take(train_pool[train_pool["generator"] == g], quota[g], s_seed, "train",
                                       f"{g}/train (multigen)"))
        mg_rows = pd.concat(parts) if parts else mg_rows
        if len(mg_rows):
            mg_tr_i, mg_va_i = stratified_split(mg_rows, float(ds["validation_fraction"]), p_seed,
                                                ["generator", "label"])

    # ---- Conjuntos de prueba compartidos (val de cada generador), sin casi-duplicados con train
    test_parts, leak_rows = [], [leaks]
    eval_gens = [tg] + list(ds["external_generators"])
    missing_eval: List[str] = []
    for g in eval_gens:
        pool = clean[(clean["generator"] == g) & (clean["original_split"] == "val")]
        pool = pool[audit.loc[pool.index, "exclusion_reason"] == ""]
        if phash_on and len(pool) and train_hashes:
            pairs = near_duplicate_pairs(train_hashes, [phash_int(h) for h in pool["phash"]],
                                         stats.max_distance, stats, stats.max_bucket)
            bad = pool.iloc[sorted({j for _, j, _ in pairs})]
            if len(bad):
                audit.loc[bad.index, "exclusion_reason"] = "casi_duplicado_phash_con_train"
                leak_rows.append(bad[["filepath", "generator", "original_split", "class_name"]]
                                 .assign(motivo="casi_duplicado_phash_con_train", coincide_con=""))
                pool = pool.drop(index=bad.index)
        n = int(budget["adm_test_per_class"] if g == tg else budget["external_test_per_class"])
        sel = balanced_take(pool, n, s_seed, "test", f"{g}/val") if len(pool) else pool
        if sel.empty or sel["label"].nunique() < 2:
            missing_eval.append(g)
            continue
        test_parts.append(sel.assign(_test_split="in_domain_test" if g == tg else "external_test", _eval_set=g))
    tests = pd.concat(test_parts) if test_parts else pd.DataFrame()

    # ---- Ensamblado
    all_idx = adm_sel.index.union(mg_rows.index).union(tests.index if len(tests) else pd.Index([]))
    man = audit.loc[all_idx].copy()
    man["split_adm_only"] = "none"
    man.loc[tr_i, "split_adm_only"] = "train"
    man.loc[va_i, "split_adm_only"] = "internal_val"
    man["split_multigen"] = "none"
    man.loc[mg_tr_i, "split_multigen"] = "train"
    man.loc[mg_va_i, "split_multigen"] = "internal_val"
    man["eval_set"] = ""
    if len(tests):
        for col in ("split_adm_only", "split_multigen"):
            man.loc[tests.index, col] = tests["_test_split"]
        man.loc[tests.index, "eval_set"] = tests["_eval_set"]
    if not mg.get("enabled"):
        man["split_multigen"] = np.where(man["split_adm_only"].isin(TEST_SIDE), man["split_adm_only"], "none")
    # Conflicto de roles: una imagen en internal_val de multigen y en train de ADM-only es válido
    # (experimentos distintos), pero nunca train/val y test a la vez.
    man["image_id"] = man["filepath"].map(image_id_for)
    sha_map = {m: gid for gid, mem in zip(sha_groups.get("group_id", []), sha_groups.get("members", []))
               for m in str(mem).split("|")}
    man["dup_group_sha"] = man["filepath"].map(sha_map).fillna("")
    ph_map = ({m: gid for gid, mem in zip(ph_groups["group_id"], ph_groups["members"]) for m in mem.split("|")}
              if len(ph_groups) else {})
    man["dup_group_phash"] = man["filepath"].map(ph_map).fillna("")
    man["phash"] = man["phash"].fillna("")
    man["jpeg_quality_est"] = man["jpeg_quality_est"].astype(float)
    man["chroma_subsampling"] = man["chroma_subsampling"].fillna("n/a")
    man = man.sort_values(["generator", "original_split", "class_name", "filepath"]).reset_index(drop=True)
    content = man[["image_id", "label", "split_adm_only", "split_multigen", "eval_set", "sha256"]].to_dict("list")
    version = "m" + stable_hash({"content": content, "pipelines": cfg.pipelines, "size": cfg.image_size}, 10)
    man["manifest_version"] = version
    man = man[list(MANIFEST_COLUMNS)]

    validate_manifest(man)
    verify_no_perceptual_leak(man, stats.max_distance)

    # ---- Guardado
    out_dir.mkdir(parents=True, exist_ok=True)
    man.to_csv(out_dir / "manifest.csv", index=False)
    audit.to_csv(out_dir / "audit_metadata.csv", index=False)
    structure.to_csv(out_dir / "structure.csv", index=False)
    audit.loc[audit["exclusion_reason"] != "", ["filepath", "generator", "original_split", "class_name",
                                                 "exclusion_reason"]].to_csv(out_dir / "exclusions.csv", index=False)
    groups = pd.concat([sha_groups, ph_groups], ignore_index=True) if len(ph_groups) else sha_groups
    groups.to_csv(out_dir / "duplicate_groups.csv", index=False)
    pd.concat([x for x in leak_rows if len(x)] or [pd.DataFrame()], ignore_index=True).to_csv(
        out_dir / "leakage_report.csv", index=False)
    save_json(limitations_report(stats, len(audit), bool(phash_on)), out_dir / "dedup_limitations.json")
    info = {
        "manifest_version": version, "mode": cfg.mode, "is_dev_dataset": cfg.mode == "dev",
        "is_scientific": cfg.is_scientific, "data_root": str(data_root), "seeds": dict(seeds),
        "budget_per_class": budget, "multigen_quota_per_class": multigen_quota(int(budget["train_per_class"]),
                                                                                [g for g in mg["train_generators"]
                                                                                 if g not in missing_mg])
        if mg.get("enabled") and len(mg["train_generators"]) > len(missing_mg) else {},
        "missing_eval_generators": missing_eval, "missing_multigen_generators": missing_mg,
        "eval_generators": [g for g in eval_gens if g not in missing_eval],
        "counts": count_table(man).to_dict(orient="records"),
        "config_fingerprint": cfg.fingerprint("dataset", "seeds", "sampling", "multigenerator", "audit"),
        "build_time_s": round(time.time() - t0, 1),
    }
    save_json(info, out_dir / "manifest_info.json")
    if missing_eval:
        logger.warning("Generadores sin conjunto de prueba utilizable: %s", missing_eval)
    return man


def verify_no_perceptual_leak(man: pd.DataFrame, max_dist: int) -> None:
    """Re-verifica (independiente de la construcción) que no haya casi-duplicados train↔test."""
    if (man["phash"] == "").any():
        return
    for col in ("split_adm_only", "split_multigen"):
        tr = man[man[col].isin(TRAIN_SIDE)]
        te = man[man[col].isin(TEST_SIDE)]
        if tr.empty or te.empty:
            continue
        pairs = near_duplicate_pairs([phash_int(h) for h in tr["phash"]], [phash_int(h) for h in te["phash"]],
                                     max_dist)
        if pairs:
            raise ContractError(f"{col}: {len(pairs)} pares casi-duplicados (pHash<= {max_dist}) entre "
                                "entrenamiento y prueba.")


def count_table(man: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ("split_adm_only", "split_multigen"):
        sub = man[man[col] != "none"]
        if sub.empty:
            continue
        g = sub.groupby([col, "generator", "class_name"]).size().reset_index(name="n")
        g.insert(0, "experiment", col.replace("split_", ""))
        rows.append(g.rename(columns={col: "split"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_manifest(cfg, path: Optional[Path] = None) -> pd.DataFrame:
    """Carga y valida el manifiesto congelado del modo actual."""
    path = Path(path or manifest_dir(cfg.mode_root) / "manifest.csv")
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. El Integrante 1 debe construirlo (notebook 01) o, en modo dev, "
                                "ejecuta genimage.data.manifest.ensure_manifest(cfg).")
    man = pd.read_csv(path, dtype={"image_id": str, "phash": str, "sha256": str, "eval_set": str,
                                   "dup_group_sha": str, "dup_group_phash": str, "chroma_subsampling": str},
                      keep_default_na=False, na_values={"jpeg_quality_est": [""]})
    man["label"] = man["label"].astype(int)
    validate_manifest(man)
    return man


def manifest_info(cfg) -> Dict[str, Any]:
    return load_json(manifest_dir(cfg.mode_root) / "manifest_info.json")


def ensure_manifest(cfg, extract_if_missing: bool = True) -> pd.DataFrame:
    """Devuelve el manifiesto del modo; si no existe (típico en dev), extrae la muestra
    desde los zip de GenImage y lo construye. Permite ejecutar cualquier notebook sin
    depender de los de otros integrantes."""
    path = manifest_dir(cfg.mode_root) / "manifest.csv"
    if path.exists():
        return load_manifest(cfg)
    if not cfg.data_root.exists() or not any(cfg.data_root.iterdir()):
        if not (extract_if_missing and cfg["paths"].get("extract_from_archives", True)):
            raise FileNotFoundError(f"No hay datos en {cfg.data_root} ni manifiesto en {path}.")
        from .archives import extract_sample
        extract_sample(cfg)
    return build_manifest(cfg)
