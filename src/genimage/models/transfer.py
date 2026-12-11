"""Base común de transferencia (ResNet50 y EfficientNet-B0)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..common.interfaces import ArchitectureSpec
from .common import classification_head, declare_hparams, group_layers


class TransferSpec(ArchitectureSpec):
    pretrained = True
    block_pattern = ""
    top_prefix: Optional[str] = None
    _gradcam_layer: Optional[str] = None

    def constructor(self):
        raise NotImplementedError

    def define_search_space(self, hp, space):
        values = declare_hparams(hp, space)
        return values

    def build(self, hparams: Dict[str, Any], input_shape: tuple, weights: Optional[str] = "imagenet"):
        import keras
        L = keras.layers
        inputs = keras.Input(shape=input_shape, name="input_image")
        base = self.constructor()(include_top=False, weights=weights, input_tensor=inputs)
        base_names = [l.name for l in base.layers if not isinstance(l, L.InputLayer)]
        x = L.GlobalAveragePooling2D(name="gap")(base.output)
        outputs = classification_head(x, hparams)
        model = keras.Model(inputs, outputs, name=self.name)
        names = {l.name for l in model.layers}
        if any(n not in names for n in base_names[-5:]):
            raise RuntimeError("Las capas del extractor no quedaron aplanadas en el modelo; revisa la versión de Keras.")
        for n in base_names:
            model.get_layer(n).trainable = False   # Fase 1: extractor congelado
        model._genimage_base_names = base_names    # usado por block_groups
        return model

    def base_names(self, model) -> List[str]:
        names = getattr(model, "_genimage_base_names", None)
        if names is None:  # modelo cargado desde disco
            head = {"input_image", "gap", "pred"}
            names = [l.name for l in model.layers if l.name not in head and not l.name.startswith("head_")]
        return names

    def block_groups(self, model) -> List[List[str]]:
        return group_layers(model, self.base_names(model), self.block_pattern, self.top_prefix)

    def gradcam_layer(self) -> Optional[str]:
        return self._gradcam_layer
