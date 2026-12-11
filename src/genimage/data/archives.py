"""Extracción selectiva desde los zip divididos originales de GenImage (Integrante 1).

Conserva la lógica de la Sección 2B del notebook original:
  * 7-Zip lee los zip divididos (.zip + .z01, .z02, ...) sin unirlos.
  * Se lista el índice del zip (con caché) y se detectan rutas internas
    ``.../train|val/ai|nature/archivo``.
  * Se elige una muestra reproducible por split y clase (semilla de MUESTREO)
    y se extraen solo esos archivos a ``GENERADOR/split/clase`` en disco local.
  * Idempotente: no re-extrae lo que ya está en disco; Drive nunca se modifica.
  * Muestras anidadas: el orden aleatorio no depende del modo, así que la muestra
    de ``fast`` está contenida en la de ``standard``.
  * Archivos sueltos con "(1)" en el nombre (p. ej. SD 1.5 "...(1).z26") se
    ignoran y se reportan: 7-Zip solo usa ``<stem>.zNN``.
"""
from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..common.env import IN_COLAB
from ..common.io import get_logger

SEVEN_ZIP_URL = "https://www.7-zip.org/a/7z2409-linux-x64.tar.xz"  # binario oficial (herramienta, no datos)
logger = get_logger()


def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace")


def norm_name(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


def system_7z() -> Optional[str]:
    for cand in ("7zz", "7z", "7za"):
        if shutil.which(cand):
            return shutil.which(cand)
    if IN_COLAB:
        _run(["apt-get", "install", "-y", "-qq", "p7zip-full"])
        return shutil.which("7z")
    return None


def official_7zz(target_dir: Optional[Path] = None) -> str:
    target_dir = target_dir or (Path("/content/7zip_bin") if IN_COLAB else Path("7zip_bin"))
    exe = target_dir / "7zz"
    if not exe.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        tar_path = target_dir / "7z.tar.xz"
        urllib.request.urlretrieve(SEVEN_ZIP_URL, tar_path)
        with tarfile.open(tar_path) as t:
            t.extract("7zz", target_dir)
        exe.chmod(0o755)
    return str(exe)


def choose_7z() -> str:
    if IN_COLAB:
        try:
            return official_7zz()  # el 7zz oficial reciente es el más fiable con zip divididos
        except OSError as err:
            logger.warning("No se pudo descargar 7zz (%s); se usa el 7-Zip del sistema.", err)
    exe = system_7z()
    if not exe:
        raise FileNotFoundError("No hay 7-Zip disponible. Acción: instala p7zip-full o permite descargar 7zz.")
    return exe


def can_list(exe: Optional[str], zip_path: Path) -> bool:
    if not exe:
        return False
    r = _run([exe, "l", "-ba", str(zip_path)])
    return r.returncode == 0 and r.stdout.strip() != ""


def locate_archive(archive_root: Path, folder: str) -> Tuple[Optional[Path], List[str]]:
    """Busca el .zip principal de un generador y revisa sus partes .zNN."""
    notes: List[str] = []
    gdir = archive_root / folder
    if not gdir.is_dir():
        cands = ([p for p in archive_root.iterdir() if p.is_dir() and norm_name(p.name) == norm_name(folder)]
                 if archive_root.is_dir() else [])
        if not cands:
            return None, [f"No existe la carpeta {folder} en {archive_root}."]
        gdir = cands[0]
    zips = sorted(p for p in gdir.glob("*.zip") if "(" not in p.name)
    if not zips:
        return None, [f"No hay ningún .zip en {gdir.name}."]
    if len(zips) > 1:
        notes.append(f"Hay {len(zips)} .zip en {gdir.name}; se usa {zips[0].name}.")
    zip_path = zips[0]
    stem = zip_path.stem
    parts = sorted(gdir.glob(f"{stem}.z[0-9][0-9]*"))
    nums = sorted(int(p.suffix[2:]) for p in parts if p.suffix[2:].isdigit())
    missing = sorted(set(range(1, (max(nums) if nums else 0) + 1)) - set(nums))
    if missing:
        notes.append(f"❗ Faltan partes de {stem}: {['.z%02d' % m for m in missing]}.")
    strays = sorted(p.name for p in gdir.iterdir() if p.is_file() and "(" in p.name)
    if strays:
        notes.append(f"⚠️ Archivos con nombre tipo '(1)' en {gdir.name}: {strays}. 7-Zip los IGNORA; "
                     "si la parte con el nombre correcto falta o está incompleta, renómbrala en Drive.")
    return zip_path, notes


def parse_listing(stdout: str) -> pd.DataFrame:
    """Parsea la salida de ``7z l -slt -ba`` (bloques 'Clave = valor')."""
    rows, cur = [], {}
    for line in stdout.splitlines() + [""]:
        if not line.strip():
            if cur.get("Path") and cur.get("Folder", "-") != "+":
                rows.append({"inner_path": cur["Path"].replace("\\", "/"), "size": int(cur.get("Size") or 0)})
            cur = {}
            continue
        if " = " in line:
            k, v = line.split(" = ", 1)
            cur[k.strip()] = v
    return pd.DataFrame(rows, columns=["inner_path", "size"])


def list_archive(exe: str, zip_path: Path, gen: str, cache_dir: Path) -> pd.DataFrame:
    cache = cache_dir / f"{gen}_{zip_path.name}.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"inner_path": str})
    r = _run([exe, "l", "-slt", "-ba", str(zip_path)])
    if r.returncode != 0:
        raise RuntimeError(f"7-Zip no pudo listar {zip_path}.\n{r.stderr[-1500:]}\n"
                           "Acción: revisa que estén todas las partes .zNN en la misma carpeta.")
    df = parse_listing(r.stdout)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def parse_inner(path: str, split_dirs: Dict[str, str], class_dirs: Dict[str, str],
                valid_ext: Tuple[str, ...]) -> Optional[Tuple[str, str]]:
    """(split, clase) de una ruta interna tipo imagenet_xxx/train/ai/archivo.png."""
    split_alias = {norm_name(v): k for k, v in split_dirs.items()}
    class_alias = {norm_name(v): k for k, v in class_dirs.items()}
    parts = [norm_name(p) for p in PurePosixPath(path).parts]
    if os.path.splitext(path)[1].lower() not in valid_ext:
        return None
    for i in range(len(parts) - 2):
        if parts[i] in split_alias and parts[i + 1] in class_alias:
            return split_alias[parts[i]], class_alias[parts[i + 1]]
    return None


def required_per_class(cfg, gen: str, split: str) -> int:
    """Imágenes a extraer por clase (presupuesto del modo × factor de sobremuestreo)."""
    b = cfg.sampling_budget()
    ds = cfg["dataset"]
    if split == "train":
        base = b["train_per_class"]
        mg_gens = cfg["multigenerator"]["train_generators"]
        if gen != ds["train_generator"] and gen in mg_gens:
            base = int(math.ceil(base / len(mg_gens)))   # cuota multigenerador (mismo presupuesto total)
    else:
        base = b["adm_test_per_class"] if gen == ds["train_generator"] else b["external_test_per_class"]
    return int(math.ceil(base * float(cfg["sampling"]["audit_oversample_factor"])))


def splits_needed(cfg, gen: str) -> List[str]:
    ds = cfg["dataset"]
    mg = cfg["multigenerator"]
    needed = ["val"]
    if gen == ds["train_generator"] or (mg.get("enabled") and gen in mg["train_generators"]):
        needed.insert(0, "train")
    return needed


def sample_order(n: int, seed: int, gen: str, split: str, cls: str) -> List[int]:
    """Orden aleatorio fijo (independiente del modo) => muestras anidadas."""
    rng = random.Random(f"{seed}-{gen}-{split}-{cls}-extract")
    order = list(range(n))
    rng.shuffle(order)
    return order


def extract_generator(cfg, exe: str, gen: str, zip_path: Path, dest_root: Path) -> List[Dict[str, Any]]:
    ds = cfg["dataset"]
    listing = list_archive(exe, zip_path, gen, dest_root / "_listados")
    exts = tuple(ds["valid_extensions"])
    parsed = listing["inner_path"].map(lambda p: parse_inner(p, ds["split_dirs"], ds["class_dirs"], exts))
    listing = listing.assign(split=parsed.str[0], cls=parsed.str[1]).dropna(subset=["split"])
    seed = int(cfg["seeds"]["sampling"])
    report = []
    for split in splits_needed(cfg, gen):
        for cls in ds["class_dirs"]:
            pool = listing[(listing["split"] == split) & (listing["cls"] == cls)].sort_values("inner_path")
            n_need = required_per_class(cfg, gen, split)
            row = {"generador": gen, "split": split, "clase": cls, "en_zip": len(pool), "seleccionadas": 0,
                   "extraidas_ahora": 0, "en_disco": 0}
            if pool.empty:
                logger.warning("%s: no hay imágenes %s/%s dentro de %s.", gen, split, cls, zip_path.name)
                report.append(row)
                continue
            order = sample_order(len(pool), seed, gen, split, cls)
            picked = pool.iloc[sorted(order[:n_need])]
            names = picked["inner_path"].map(lambda p: PurePosixPath(p).name)
            dest = dest_root / ds["generator_dirs"][gen] / ds["split_dirs"][split] / ds["class_dirs"][cls]
            dest.mkdir(parents=True, exist_ok=True)
            todo = picked[~names.isin(set(os.listdir(dest)))]
            if len(todo):
                est_gb = todo["size"].sum() / 1e9
                free_gb = shutil.disk_usage(dest_root).free / 1e9
                if est_gb > 0.9 * free_gb:
                    raise OSError(f"No hay espacio: ~{est_gb:.1f} GB necesarios y {free_gb:.1f} GB libres.")
                list_file = dest_root / "_listados" / f"extraer_{gen}_{split}_{cls}.txt"
                list_file.write_text("\n".join(todo["inner_path"]) + "\n", encoding="utf-8")
                t0 = time.time()
                r = _run([exe, "e", str(zip_path), f"-o{dest}", "-spd", "-aos", "-y", f"@{list_file}"])
                if r.returncode != 0:
                    raise RuntimeError(f"7-Zip falló extrayendo {gen}/{split}/{cls} (código {r.returncode}).\n"
                                       f"{r.stderr[-1500:]}\nAcción: revisa que no falten partes .zNN.")
                logger.info("%s/%s/%s: %d archivos en %.0f s", gen, split, cls, len(todo), time.time() - t0)
            row.update(seleccionadas=len(picked), extraidas_ahora=len(todo), en_disco=len(os.listdir(dest)))
            report.append(row)
    return report


def extract_sample(cfg, dest_root: Optional[Path] = None) -> pd.DataFrame:
    """Extrae la muestra del modo actual de todos los generadores. Devuelve el reporte."""
    from ..common.env import mount_drive_if_needed
    archive_root = Path(cfg["paths"]["archive_root"])
    dest_root = Path(dest_root or cfg.data_root)
    mount_drive_if_needed(archive_root)
    if not archive_root.is_dir():
        raise FileNotFoundError(f"archive_root no existe: {archive_root}. Acción: corrige paths.archive_root.")
    dest_root.mkdir(parents=True, exist_ok=True)
    exe = choose_7z()
    ds = cfg["dataset"]
    gens = [ds["train_generator"]] + list(ds["external_generators"])
    rows: List[Dict[str, Any]] = []
    for gen in gens:
        zip_path, notes = locate_archive(archive_root, ds["generator_dirs"][gen])
        for n in notes:
            print(f"[{gen}] {n}")
        if zip_path is None:
            if gen == ds["train_generator"]:
                raise FileNotFoundError(f"No se encontró el archivo de {gen}: {notes}")
            logger.warning("Se omite %s: %s", gen, notes)
            continue
        if not can_list(exe, zip_path):
            exe = official_7zz()
        print(f"Procesando {gen} ({zip_path.name})...")
        rows += extract_generator(cfg, exe, gen, zip_path, dest_root)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Restauración de las imágenes de un manifiesto YA congelado (notebooks 02-06)
# ---------------------------------------------------------------------------
class MissingImagesError(FileNotFoundError):
    """Faltan imágenes del manifiesto en disco y no se pudieron recuperar desde los zip."""


def missing_manifest_files(manifest: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    """Filas del manifiesto cuyo archivo no está en ``data_root``."""
    root = Path(data_root)
    exists = [(root / p).is_file() for p in manifest["filepath"]]
    return manifest[~pd.Series(exists, index=manifest.index)]


def _restore_generator(exe: str, zip_path: Path, gen: str, rows: pd.DataFrame, data_root: Path,
                       ds: Dict[str, Any], cache_dir: Path) -> List[str]:
    """Extrae de un zip exactamente los archivos de ``rows``. Devuelve los filepath no encontrados en el zip."""
    listing = list_archive(exe, zip_path, gen, cache_dir)
    exts = tuple(ds["valid_extensions"])
    parsed = listing["inner_path"].map(lambda p: parse_inner(p, ds["split_dirs"], ds["class_dirs"], exts))
    listing = listing.assign(split=parsed.str[0], cls=parsed.str[1]).dropna(subset=["split"])
    listing = listing.assign(name=listing["inner_path"].map(lambda p: PurePosixPath(p).name))
    index = {(s, c, n): p for s, c, n, p in
             zip(listing["split"], listing["cls"], listing["name"], listing["inner_path"])}
    not_in_zip: List[str] = []
    # el destino es la carpeta del propio filepath => mismas rutas que en el manifiesto
    rows = rows.assign(_dest=rows["filepath"].map(lambda p: str(PurePosixPath(p).parent)))
    for dest_rel, grp in rows.groupby("_dest", sort=True):
        inner = []
        for fp, split, cls in zip(grp["filepath"], grp["original_split"], grp["class_name"]):
            key = (split, cls, PurePosixPath(fp).name)
            if key in index:
                inner.append(index[key])
            else:
                not_in_zip.append(fp)
        if not inner:
            continue
        dest = Path(data_root) / dest_rel
        dest.mkdir(parents=True, exist_ok=True)
        est_gb = listing.set_index("inner_path").loc[inner, "size"].sum() / 1e9
        free_gb = shutil.disk_usage(dest).free / 1e9
        if est_gb > 0.9 * free_gb:
            raise OSError(f"No hay espacio para restaurar {dest_rel}: ~{est_gb:.1f} GB necesarios, {free_gb:.1f} GB libres.")
        list_file = cache_dir / f"restaurar_{gen}_{dest_rel.replace('/', '_')}.txt"
        list_file.parent.mkdir(parents=True, exist_ok=True)
        list_file.write_text("\n".join(inner) + "\n", encoding="utf-8")
        t0 = time.time()
        r = _run([exe, "e", str(zip_path), f"-o{dest}", "-spd", "-aos", "-y", f"@{list_file}"])
        if r.returncode != 0:
            raise RuntimeError(f"7-Zip falló restaurando {dest_rel} (código {r.returncode}).\n{r.stderr[-1500:]}\n"
                               "Acción: revisa que no falten partes .zNN del zip en Drive.")
        print(f"  {dest_rel}: {len(inner)} archivos restaurados en {time.time() - t0:.0f} s")
    return not_in_zip


def _file_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepared_source(cfg, key: str) -> Optional[Path]:
    """Ruta de una fuente de imágenes ya extraídas (paths.prepared_images_*) si existe; si no, None."""
    value = cfg["paths"].get(key)
    if not value:
        return None
    path = Path(value)
    if str(path).startswith("/content/drive"):
        if not IN_COLAB and not Path("/content/drive/MyDrive").exists():
            return None
        from ..common.env import mount_drive_if_needed
        mount_drive_if_needed(path)
    return path if path.exists() else None


def restore_from_prepared(cfg, missing: pd.DataFrame, data_root: Path) -> int:
    """Copia las imágenes que faltan desde las imágenes YA extraídas en Drive (paths.prepared_images_tar
    o paths.prepared_images_dir), mismas rutas relativas que el manifiesto. Verifica el sha256 de cada
    archivo contra el manifiesto; las que no estén o no coincidan se dejan para la extracción desde los zip.
    Devuelve cuántas se restauraron."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    data_root = Path(data_root)
    want = dict(zip(missing["filepath"], missing["sha256"] if "sha256" in missing else [None] * len(missing)))
    restored = 0

    def _ok(dest: Path, sha: Optional[str]) -> bool:
        return sha is None or (isinstance(sha, str) and _file_sha256(dest) == sha)

    tar_path = _prepared_source(cfg, "prepared_images_tar")
    local_tar: Optional[Path] = None
    if tar_path is not None and want:
        t0 = time.time()
        size = tar_path.stat().st_size
        # Leer el .tar directamente desde el montaje de Drive es lento (muchas lecturas pequeñas):
        # primero se copia entero a disco local con bloques grandes y luego se extrae localmente.
        staging = data_root.parent / f"_{tar_path.name}"
        free = shutil.disk_usage(data_root.parent if data_root.parent.exists() else Path("/")).free
        if free > 2.2 * size:
            data_root.parent.mkdir(parents=True, exist_ok=True)
            if not (staging.exists() and staging.stat().st_size == size):
                print(f"Copiando {tar_path.name} ({size / 1e9:.1f} GB) de Drive a disco local...", flush=True)
                tmp_tar = staging.with_name(staging.name + ".part")
                copied, next_report = 0, 0
                with open(tar_path, "rb") as src, open(tmp_tar, "wb") as out:
                    while True:
                        buf = src.read(64 << 20)
                        if not buf:
                            break
                        out.write(buf)
                        copied += len(buf)
                        if copied >= next_report:
                            el = time.time() - t0
                            print(f"  {copied / 1e9:.1f}/{size / 1e9:.1f} GB ({copied / 1e6 / max(el, 1e-6):.0f} MB/s)", flush=True)
                            next_report += 1 << 30
                if copied != size:
                    tmp_tar.unlink(missing_ok=True)
                    raise OSError(f"Copia incompleta de {tar_path}: {copied} de {size} bytes.")
                os.replace(tmp_tar, staging)
                print(f"  copiado en {time.time() - t0:.0f} s", flush=True)
            local_tar = staging
        src_tar = local_tar or tar_path
        print(f"Extrayendo desde {src_tar} ...", flush=True)
        with tarfile.open(src_tar, "r:*") as tf_:
            for member in tf_:
                if not member.isfile() or member.name not in want:
                    continue
                dest = data_root / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                with tf_.extractfile(member) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                if _ok(tmp, want[member.name]):
                    os.replace(tmp, dest)
                    want.pop(member.name)
                    restored += 1
                else:
                    tmp.unlink(missing_ok=True)
                    logger.warning("sha256 distinto en %s dentro de %s; se intentará otra fuente.", member.name, tar_path.name)
        if local_tar is not None:
            local_tar.unlink(missing_ok=True)   # libera disco: ya no hace falta
        print(f"  {restored} imágenes copiadas desde el .tar en {time.time() - t0:.0f} s")

    dir_path = _prepared_source(cfg, "prepared_images_dir")
    if dir_path is not None and want:
        t0 = time.time()
        print(f"Copiando desde la carpeta {dir_path} ({len(want)} imágenes)...")

        def _copy(item):
            fp, sha = item
            src = dir_path / fp
            if not src.is_file():
                return None
            dest = data_root / fp
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            shutil.copyfile(src, tmp)
            if _ok(tmp, sha):
                os.replace(tmp, dest)
                return fp
            tmp.unlink(missing_ok=True)
            return None

        with ThreadPoolExecutor(16) as ex:   # Drive tiene latencia alta por archivo: copias en paralelo
            done = [fp for fp in ex.map(_copy, list(want.items())) if fp]
        for fp in done:
            want.pop(fp)
        restored += len(done)
        print(f"  {len(done)} imágenes copiadas desde la carpeta en {time.time() - t0:.0f} s")
    return restored


def diagnose_missing(cfg, manifest: pd.DataFrame, missing: pd.DataFrame, data_root: Path) -> str:
    """Explica POR QUÉ faltan imágenes: sesión nueva (disco vacío) o muestra extraída distinta del manifiesto."""
    exts = tuple(e.lower() for e in cfg["dataset"]["valid_extensions"])
    on_disk = 0
    if Path(data_root).is_dir():
        on_disk = sum(1 for p in Path(data_root).rglob("*")
                      if p.suffix.lower() in exts and "_listados" not in p.parts)
    present = len(manifest) - len(missing)
    head = f"Faltan {len(missing)} de {len(manifest)} imágenes del manifiesto en {data_root}."
    if on_disk == 0:
        return (head + "\nDiagnóstico: la carpeta está vacía o no existe => sesión nueva de Colab "
                "(el disco /content se borra al desconectarse o reiniciar el entorno de ejecución).")
    return (head + f"\nDiagnóstico: en disco hay {on_disk} imágenes, pero solo {present} son del manifiesto. "
            "La muestra extraída en esta sesión NO es la del manifiesto: lo habitual es que el notebook 01 se "
            f"ejecutara con otro MODE (el manifiesto cargado es de '{cfg.mode}'; revisa que MODE sea igual en "
            "ambos notebooks) o con otra configuración (paths/semillas/presupuestos).")


def ensure_manifest_images(cfg, manifest: pd.DataFrame, data_root: Optional[Path] = None) -> pd.DataFrame:
    """Garantiza que TODAS las imágenes del manifiesto congelado estén en disco antes de entrenar/evaluar.

    * Si ya están (misma sesión que el notebook 01, o carpeta persistente), no hace nada.
    * Si faltan (sesión nueva de Colab: ``/content`` se borra), extrae desde los zip divididos de Drive
      exactamente los archivos que lista el manifiesto, en las mismas rutas relativas. No regenera ni
      modifica el manifiesto: los ids, la partición y la versión siguen siendo los mismos.
    * Si después de la extracción todavía falta alguna, lanza ``MissingImagesError`` (no se excluyen
      imágenes en silencio).

    Devuelve un resumen por generador.
    """
    data_root = Path(data_root or cfg.data_root)
    ds = cfg["dataset"]
    missing = missing_manifest_files(manifest, data_root)
    total = len(manifest)
    if missing.empty:
        print(f"✅ Las {total} imágenes del manifiesto ya están en {data_root}.")
        return pd.DataFrame([{"generador": "todos", "faltaban": 0, "restauradas": 0, "siguen_faltando": 0}])
    print(diagnose_missing(cfg, manifest, missing, data_root))
    n_prepared = restore_from_prepared(cfg, missing, data_root)
    if n_prepared:
        missing = missing_manifest_files(manifest, data_root)
        if missing.empty:
            print(f"✅ Las {total} imágenes del manifiesto están en {data_root} "
                  f"({n_prepared} copiadas desde las imágenes ya extraídas en Drive).")
            return pd.DataFrame([{"generador": "todos", "faltaban": n_prepared, "restauradas": n_prepared,
                                  "siguen_faltando": 0, "fuente": "imagenes_preparadas"}])
        print(f"Siguen faltando {len(missing)} imágenes después de copiar las ya extraídas.")
    print("Se extraen desde los zip de Drive solo los archivos del manifiesto...")
    if not cfg["paths"].get("extract_from_archives", True) and cfg.mode != "dev":
        raise MissingImagesError(
            f"Faltan {len(missing)} imágenes del manifiesto en {data_root} y paths.extract_from_archives=false. "
            f"Ejemplo: {missing['filepath'].iloc[0]}. Acción: corrige paths.data_root.")

    from ..common.env import mount_drive_if_needed
    archive_root = Path(cfg["paths"]["archive_root"])
    mount_drive_if_needed(archive_root)
    if not archive_root.is_dir():
        raise MissingImagesError(f"Faltan {len(missing)} imágenes y no existe archive_root: {archive_root}. "
                                 "Acción: monta Drive y corrige paths.archive_root (carpeta con los zip de GenImage).")
    cache_dir = data_root / "_listados"
    exe = choose_7z()
    rows: List[Dict[str, Any]] = []
    for gen, grp in missing.groupby("generator", sort=True):
        if gen not in ds["generator_dirs"]:
            raise MissingImagesError(f"Generador {gen} del manifiesto no está en dataset.generator_dirs.")
        zip_path, notes = locate_archive(archive_root, ds["generator_dirs"][gen])
        for n in notes:
            print(f"[{gen}] {n}")
        if zip_path is None:
            raise MissingImagesError(f"No se encontró el zip de {gen} en {archive_root}: {notes}")
        if not can_list(exe, zip_path):
            exe = official_7zz()
        print(f"Restaurando {gen}: {len(grp)} imágenes desde {zip_path.name}...")
        not_in_zip = _restore_generator(exe, zip_path, gen, grp, data_root, ds, cache_dir)
        if not_in_zip:
            logger.error("%s: %d archivos del manifiesto no aparecen en %s (p. ej. %s).",
                         gen, len(not_in_zip), zip_path.name, not_in_zip[0])
        rows.append({"generador": gen, "faltaban": len(grp)})

    still = missing_manifest_files(manifest, data_root)
    report = pd.DataFrame(rows)
    left = still.groupby("generator").size()
    report["siguen_faltando"] = report["generador"].map(left).fillna(0).astype(int)
    report["restauradas"] = report["faltaban"] - report["siguen_faltando"]
    if len(still):
        ejemplos = "\n  ".join(still["filepath"].head(5))
        raise MissingImagesError(
            f"❌ Siguen faltando {len(still)} de {total} imágenes del manifiesto después de extraer desde los zip:\n"
            f"  {ejemplos}\n{report.to_string(index=False)}\n"
            "No se entrena con imágenes de menos. Acción: revisa que el zip del generador esté completo en Drive "
            "(todas las partes .zNN) y que paths.archive_root/generator_dirs sean los mismos que usó el notebook 01.")
    print(f"✅ Las {total} imágenes del manifiesto están en {data_root}.")
    return report
