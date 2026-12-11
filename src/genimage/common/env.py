"""Entorno de ejecución: Colab, Drive, GPU, precisión mixta y versiones."""
from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Dict

IN_COLAB = "google.colab" in sys.modules


def mount_drive_if_needed(path: Path) -> None:
    """Monta Google Drive si ``path`` está bajo /content/drive y aún no está montado."""
    if not str(path).startswith("/content/drive") or Path("/content/drive/MyDrive").exists():
        return
    if not IN_COLAB:
        raise FileNotFoundError(f"{path} requiere Google Drive y no estás en Colab. "
                                "Acción: usa rutas locales en configs/base.yaml (paths.*).")
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive")


def detect_devices() -> Dict[str, Any]:
    info: Dict[str, Any] = {"device": "CPU", "gpu_name": None, "compute_capability": None}
    try:
        import tensorflow as tf
    except ImportError:
        return info
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    if gpus:
        d = tf.config.experimental.get_device_details(gpus[0])
        info.update(device="GPU", gpu_name=d.get("device_name"), compute_capability=d.get("compute_capability"))
    return info


def warn_if_cpu(cfg, devices: Dict[str, Any] = None) -> bool:
    """Avisa (sin detener) si un modo científico (standard/extended) va a entrenar en CPU.

    Devuelve True si hay GPU. En CPU, standard tarda decenas de veces más y suele indicar
    que Colab no asignó GPU o que en el Mac falta ``tensorflow-metal``.
    """
    import warnings
    devices = devices or detect_devices()
    if devices.get("device") == "GPU":
        return True
    if getattr(cfg, "is_scientific", False):
        msg = (f"⚠️ Modo '{cfg.mode}' ejecutándose en CPU: no se detectó GPU. El entrenamiento será muy lento. "
               "Acción: en Colab, Entorno de ejecución > Cambiar tipo > GPU; en Mac Apple Silicon, instala "
               "tensorflow-metal en el entorno del kernel.")
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(msg)
    return False


def configure_precision(setting: Any, devices: Dict[str, Any]) -> str:
    """Activa mixed_float16 solo en GPU con compute capability >= 7.0 (T4, V100, A100, L4)."""
    import keras
    cc = devices.get("compute_capability")
    if setting == "auto":
        on = devices["device"] == "GPU" and cc is not None and tuple(cc) >= (7, 0)
    else:
        on = bool(setting) and devices["device"] == "GPU"
    keras.mixed_precision.set_global_policy("mixed_float16" if on else "float32")
    return keras.mixed_precision.global_policy().name


def library_versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "sklearn", "PIL", "tensorflow", "keras", "keras_tuner", "imagehash"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except ImportError:
            out[mod] = "no instalado"
    return out
