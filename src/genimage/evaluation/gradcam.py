"""Grad-CAM con clase objetivo EXPLÍCITA (adenda §5).

Corrección respecto al notebook original: antes el objetivo era "score si
score>=0.5, si no 1-score", es decir, una clase implícita y un umbral fijo de 0.5
distinto del umbral seleccionado. Ahora:

* ``target_class`` es explícita (1 = ai, 0 = nature). Por defecto se usa la clase
  PREDICHA con el umbral seleccionado en internal_val (``threshold``), de modo
  que el mapa explica exactamente la decisión que se reporta.
* El gradiente se calcula sobre el LOGIT (log(s/(1-s))) para evitar la saturación
  de la sigmoide: objetivo = +logit para ai y -logit para nature.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def find_last_conv_layer(model) -> str:
    valid = ("Conv2D", "SeparableConv2D", "DepthwiseConv2D", "ReLU", "Activation")
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
        except (AttributeError, ValueError):
            continue
        if len(shape) == 4 and type(layer).__name__ in valid:
            return layer.name
    raise ValueError("No se encontró ninguna capa convolucional con salida 4D.")


def resolve_layer(model, configured: Optional[str]) -> str:
    names = {l.name for l in model.layers}
    return configured if configured and configured in names else find_last_conv_layer(model)


def gradcam(model, x: np.ndarray, layer_name: str, target_class: Optional[int] = None,
            threshold: float = 0.5) -> Tuple[np.ndarray, float, int]:
    """Devuelve (mapa HxW en [0,1], score_ai, clase explicada) para una imagen preprocesada (1,H,W,3)."""
    import keras
    import tensorflow as tf
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.outputs[0]])
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x, training=False)
        conv = tf.cast(conv, tf.float32)
        s = tf.clip_by_value(tf.cast(pred[:, 0], tf.float32), 1e-7, 1 - 1e-7)
        logit = tf.math.log(s) - tf.math.log1p(-s)
        score = float(s.numpy()[0])
        cls = int(score >= threshold) if target_class is None else int(target_class)
        if cls not in (0, 1):
            raise ValueError("target_class debe ser 0 (nature) o 1 (ai)")
        target = logit if cls == 1 else -logit
    grads = tape.gradient(target, conv)
    if grads is None:
        raise ValueError(f"Gradiente nulo en la capa {layer_name}.")
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * w[0], axis=-1)).numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam, score, cls


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    import matplotlib
    from PIL import Image
    cam_r = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.shape[1::-1], Image.BILINEAR)) / 255.0
    color = matplotlib.colormaps["jet"](cam_r)[..., :3] * 255
    return np.clip((1 - alpha) * img + alpha * color, 0, 255).astype(np.uint8)
