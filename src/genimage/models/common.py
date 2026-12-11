"""Piezas comunes a las tres arquitecturas: declaración de hiperparámetros desde YAML,
optimizadores, cabeza de clasificación y fine-tuning por bloques con BN congeladas."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence


def declare_hparams(hp: Any, space: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Declara en ``hp`` (keras_tuner.HyperParameters) cada entrada del espacio del YAML."""
    values: Dict[str, Any] = {}
    for name, spec in space.items():
        t = spec["type"]
        if t == "int":
            values[name] = hp.Int(name, int(spec["min"]), int(spec["max"]), step=int(spec.get("step", 1)))
        elif t == "float":
            kw = {"sampling": spec["sampling"]} if spec.get("sampling") else {}
            if spec.get("step") and not spec.get("sampling"):
                kw["step"] = float(spec["step"])
            values[name] = hp.Float(name, float(spec["min"]), float(spec["max"]), **kw)
        elif t == "choice":
            values[name] = hp.Choice(name, list(spec["values"]))
        else:
            raise ValueError(f"Tipo de hiperparámetro desconocido '{t}' en {name}")
    return values


def validate_hparams(hparams: Dict[str, Any], space: Dict[str, Dict[str, Any]]) -> None:
    """Comprueba que una configuración congelada pertenece al espacio declarado."""
    missing = [k for k in space if k not in hparams]
    if missing:
        raise ValueError(f"Faltan hiperparámetros: {missing}")
    for k, spec in space.items():
        v = hparams[k]
        if spec["type"] == "choice" and v not in spec["values"]:
            raise ValueError(f"{k}={v} no está en {spec['values']}")
        if spec["type"] in ("int", "float") and not (float(spec["min"]) - 1e-12 <= float(v) <= float(spec["max"]) + 1e-12):
            raise ValueError(f"{k}={v} fuera de [{spec['min']}, {spec['max']}]")


def make_optimizer(name: str, lr: float):
    import keras
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr)
    if name == "adamw":
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=lr)
    raise ValueError(f"Optimizador desconocido: {name}")


def compile_binary(model, optimizer: str, lr: float) -> None:
    import keras
    model.compile(optimizer=make_optimizer(optimizer, lr), loss=keras.losses.BinaryCrossentropy(),
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")])


def classification_head(x, hparams: Dict[str, Any]):
    """GAP ya aplicado -> Dropout -> [Dense(head_units) -> Dropout] x extra -> Dense(1, sigmoid, float32)."""
    import keras
    L = keras.layers
    reg = keras.regularizers.l2(float(hparams.get("l2", 0.0))) if hparams.get("l2") else None
    x = L.Dropout(float(hparams["dropout"]), name="head_dropout0")(x)
    for i in range(int(hparams.get("extra_dense_layers", 0))):
        x = L.Dense(int(hparams["head_units"]), activation="relu", kernel_regularizer=reg, name=f"head_dense{i + 1}")(x)
        x = L.Dropout(float(hparams["dropout"]), name=f"head_dropout{i + 1}")(x)
    return L.Dense(1, activation="sigmoid", dtype="float32", kernel_regularizer=reg, name="pred")(x)


def group_layers(model, base_names: Sequence[str], pattern: str, top_prefix: Optional[str] = None) -> List[List[str]]:
    """Agrupa capas del extractor por bloque (regex con un grupo), del ÚLTIMO al primero.
    Las capas ``top_prefix*`` se unen al último bloque."""
    order: List[str] = []
    groups: Dict[str, List[str]] = {}
    rx = re.compile(pattern)
    for name in base_names:
        m = rx.match(name)
        key = m.group(1) if m else (f"__top__" if top_prefix and name.startswith(top_prefix) else None)
        if key is None:
            continue
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(name)
    blocks = [k for k in order if k != "__top__"]
    out = [list(groups[k]) for k in reversed(blocks)]
    if "__top__" in groups and out:
        out[0] = groups["__top__"] + out[0]
    return out


def freeze_base(model, base_names: Sequence[str]) -> None:
    for n in base_names:
        model.get_layer(n).trainable = False


def unfreeze_blocks(model, groups: List[List[str]], n_blocks: int) -> Dict[str, int]:
    """Descongela los ``n_blocks`` últimos bloques. Las BatchNormalization permanecen
    congeladas (en Keras 3, trainable=False => modo inferencia, conserva las estadísticas
    de ImageNet, lo que evita destruirlas con lotes pequeños)."""
    import keras
    n_layers = n_bn = 0
    for g in groups[:n_blocks]:
        for name in g:
            layer = model.get_layer(name)
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
                n_bn += 1
            else:
                layer.trainable = True
                n_layers += int(len(layer.weights) > 0)
    return {"unfrozen_blocks": min(n_blocks, len(groups)), "unfrozen_layers_with_weights": n_layers,
            "frozen_bn_in_unfrozen_blocks": n_bn}


def progressive_schedule(n_blocks: int, steps: int, total_epochs: int) -> List[Dict[str, int]]:
    """Etapas del descongelamiento progresivo: [{'blocks': k, 'epochs': e}, ...]."""
    if n_blocks <= 0 or total_epochs <= 0:
        return []
    steps = max(1, min(steps, n_blocks, total_epochs))
    sched = []
    base, rest = divmod(total_epochs, steps)
    for s in range(1, steps + 1):
        sched.append({"blocks": int(math.ceil(n_blocks * s / steps)), "epochs": base + (1 if s <= rest else 0)})
    return sched


def count_params(weights) -> int:
    import numpy as np
    return int(sum(np.prod(w.shape) for w in weights))
