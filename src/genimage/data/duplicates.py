"""Duplicados exactos (SHA-256) y perceptuales (pHash) con registro de grupos (Integrante 1).

Además de aplicar la política de exclusión del notebook original, este módulo
REGISTRA cada grupo de duplicados (``duplicate_groups.csv``) y las LIMITACIONES
de la búsqueda perceptual (``dedup_limitations.json``): distancia máxima,
cubos omitidos, cobertura (solo imágenes auditadas), etc. (adenda §5).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ..common.io import get_logger

logger = get_logger()


@dataclass
class PHashStats:
    max_distance: int
    max_bucket: int
    skipped_buckets: int = 0
    skipped_bucket_sizes: List[int] = field(default_factory=list)
    comparisons: int = 0

    def to_dict(self) -> Dict:
        return {"max_distance": self.max_distance, "max_bucket": self.max_bucket,
                "skipped_buckets": self.skipped_buckets,
                "skipped_bucket_sizes": self.skipped_bucket_sizes[:50], "comparisons": self.comparisons}


def phash_int(h: str) -> int:
    return int(str(h), 16)


def band_specs(max_dist: int) -> List[Tuple[int, int]]:
    """Divide 64 bits en (max_dist + 1) bandas (principio del palomar)."""
    n = max_dist + 1
    sizes = [64 // n + (1 if i < 64 % n else 0) for i in range(n)]
    specs, shift = [], 0
    for s in sizes:
        specs.append((shift, (1 << s) - 1))
        shift += s
    return specs


def near_duplicate_pairs(a: Sequence[int], b: Optional[Sequence[int]] = None, max_dist: int = 4,
                         stats: Optional[PHashStats] = None, max_bucket: int = 3000) -> List[Tuple[int, int, int]]:
    """Pares (i, j, distancia) con Hamming <= max_dist; si b es None, dentro de a."""
    stats = stats or PHashStats(max_dist, max_bucket)
    pairs = set()
    for shift, mask in band_specs(max_dist):
        buckets: Dict[int, List[int]] = defaultdict(list)
        for i, h in enumerate(a):
            buckets[(h >> shift) & mask].append(i)
        if b is None:
            for members in buckets.values():
                if len(members) < 2:
                    continue
                if len(members) > max_bucket:
                    stats.skipped_buckets += 1
                    stats.skipped_bucket_sizes.append(len(members))
                    continue
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        i, j = members[x], members[y]
                        stats.comparisons += 1
                        d = (a[i] ^ a[j]).bit_count()
                        if d <= max_dist:
                            pairs.add((i, j, d))
        else:
            for j, h in enumerate(b):
                members = buckets.get((h >> shift) & mask, [])
                if len(members) > max_bucket:
                    stats.skipped_buckets += 1
                    stats.skipped_bucket_sizes.append(len(members))
                    continue
                for i in members:
                    stats.comparisons += 1
                    d = (a[i] ^ h).bit_count()
                    if d <= max_dist:
                        pairs.add((i, j, d))
    return sorted(pairs)


def union_find_groups(n: int, pairs: Sequence[Tuple[int, int, int]]) -> List[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return [find(i) for i in range(n)]


def exact_duplicate_groups(meta: pd.DataFrame) -> pd.DataFrame:
    """Grupos de SHA-256 repetidos entre imágenes válidas (registro, no exclusión)."""
    v = meta[meta["is_valid"] & meta["sha256"].notna()].copy()
    v["particion"] = v["generator"] + "/" + v["original_split"]
    dup = v[v.duplicated("sha256", keep=False)]
    cols = ["group_id", "hash_type", "hash", "n_members", "particiones", "clases", "n_labels", "tipo", "members"]
    if dup.empty:
        return pd.DataFrame(columns=cols)
    g = dup.groupby("sha256").agg(n_members=("filepath", "size"),
                                  particiones=("particion", lambda s: ",".join(sorted(set(s)))),
                                  clases=("class_name", lambda s: ",".join(sorted(set(s)))),
                                  n_labels=("label", "nunique"),
                                  members=("filepath", lambda s: "|".join(sorted(s)))).reset_index()
    g["tipo"] = ["conflicto_etiqueta" if nl > 1 else ("entre_particiones" if "," in p else "intra_particion")
                 for nl, p in zip(g["n_labels"], g["particiones"])]
    g = g.rename(columns={"sha256": "hash"})
    g["hash_type"] = "sha256"
    g["group_id"] = ["sha_" + h[:12] for h in g["hash"]]
    return g[cols]


def apply_exact_policy(meta: pd.DataFrame, train_mask: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Política del notebook original: conflictos -> excluir todos; duplicados en train -> 1 copia;
    prueba con hash presente en train -> excluir (fuga); duplicados dentro de una misma prueba -> 1 copia."""
    meta = meta.copy()
    ok = meta["is_valid"] & meta["sha256"].notna() & (meta["exclusion_reason"] == "")
    n_labels = meta.loc[ok].groupby("sha256")["label"].nunique()
    conflict = set(n_labels[n_labels > 1].index)
    m = ok & meta["sha256"].isin(conflict)
    meta.loc[m, "exclusion_reason"] = "conflicto_etiqueta_sha256"
    ok &= ~m
    tr = meta.loc[ok & train_mask].sort_values("filepath")
    dup_idx = tr.index[tr.duplicated("sha256", keep="first")]
    meta.loc[dup_idx, "exclusion_reason"] = "duplicado_exacto_en_train"
    ok.loc[dup_idx] = False
    train_hash = meta.loc[ok & train_mask].set_index("sha256")["filepath"].to_dict()
    ev = ok & ~train_mask & meta["sha256"].isin(train_hash.keys())
    leaks = meta.loc[ev, ["filepath", "generator", "original_split", "class_name"]].copy()
    leaks["motivo"] = "fuga_sha256_con_train"
    leaks["coincide_con"] = [train_hash[h] for h in meta.loc[ev, "sha256"]]
    meta.loc[ev, "exclusion_reason"] = "fuga_sha256_con_train"
    ok &= ~ev
    te = meta.loc[ok & ~train_mask].sort_values("filepath")
    dup_te = te.index[te.duplicated(["generator", "original_split", "sha256"], keep="first")]
    meta.loc[dup_te, "exclusion_reason"] = "duplicado_exacto_en_mismo_test"
    return meta, leaks.reset_index(drop=True)


def phash_dedupe_pool(pool: pd.DataFrame, max_dist: int, stats: PHashStats) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Casi-duplicados dentro de un pool (union-find). Devuelve (exclusiones, grupos)."""
    df = pool.sort_values("filepath").reset_index()
    if df.empty:
        return pd.DataFrame(columns=["index", "filepath", "label", "group_id", "motivo"]), pd.DataFrame()
    hashes = [phash_int(h) for h in df["phash"]]
    pairs = near_duplicate_pairs(hashes, None, max_dist, stats, stats.max_bucket)
    df["grp"] = union_find_groups(len(df), pairs)
    sizes = df.groupby("grp")["label"].agg(["size", "nunique"])
    multi = set(sizes[sizes["size"] > 1].index)
    mixed = set(sizes[sizes["nunique"] > 1].index)
    df["group_id"] = ["ph_" + str(df["phash"].iloc[g]) if g in multi else "" for g in df["grp"]]
    df["motivo"] = ""
    df.loc[df["grp"].isin(mixed), "motivo"] = "conflicto_etiqueta_phash"
    dup = df["grp"].duplicated(keep="first") & ~df["grp"].isin(mixed)
    df.loc[dup, "motivo"] = "casi_duplicado_phash_en_train"
    excl = df.loc[df["motivo"] != "", ["index", "filepath", "label", "group_id", "motivo"]]
    groups = (df[df["grp"].isin(multi)].groupby("group_id")
              .agg(n_members=("filepath", "size"), n_labels=("label", "nunique"),
                   members=("filepath", lambda s: "|".join(sorted(s)))).reset_index())
    groups["hash_type"] = "phash"
    groups["tipo"] = ["conflicto_etiqueta" if n > 1 else "intra_particion" for n in groups["n_labels"]]
    return excl, groups


def limitations_report(stats: PHashStats, n_audited: int, phash_enabled: bool) -> Dict:
    """Limitaciones explícitas de la búsqueda de duplicados (se guardan con el manifiesto)."""
    return {
        "phash_enabled": phash_enabled,
        "phash": stats.to_dict(),
        "n_imagenes_auditadas": n_audited,
        "limitaciones": [
            "Solo se buscan duplicados entre las imágenes AUDITADAS (muestra extraída), no en todo GenImage.",
            f"pHash detecta casi-duplicados con distancia de Hamming <= {stats.max_distance} sobre 64 bits; "
            "no detecta recortes fuertes, rotaciones, espejos ni cambios de composición.",
            f"Se omitieron {stats.skipped_buckets} cubos con más de {stats.max_bucket} elementos "
            "(imágenes casi uniformes) para evitar O(n²): pueden quedar casi-duplicados sin detectar en ellos.",
            "La búsqueda perceptual entre pruebas y entrenamiento compara contra TODO el pool limpio de "
            "entrenamiento (no solo lo seleccionado): criterio conservador.",
            "Imágenes 'nature' repetidas entre generadores en pruebas NO se excluyen (evaluaciones independientes); "
            "solo se registran.",
        ],
    }
