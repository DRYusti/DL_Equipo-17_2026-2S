# Espacios de búsqueda y justificación

Los espacios están en `configs/tuning/<arch>.yaml` y se pueden acotar editando `min`/`max`/`values`. Cada
integrante responsable completa la columna "Justificación" con su criterio y, tras la búsqueda, la sección
"Resultados" con números **copiados de** `tuning/<arch>/<pipeline>/best_hyperparameters.json` e
`initial_vs_best` (nunca inventados).

## Presupuesto común (configs/tuning/common.yaml)

| Modo | Configuraciones | Épocas/config (CNN) | Cabeza + fine-tuning (transfer) |
|---|---|---|---|
| fast | 4 | 2 | 1 + 1 |
| standard | 20 | 12 | 4 + 8 |
| extended | 45 | 20 | 6 + 12 |

Las tres arquitecturas reciben el mismo número de configuraciones y el mismo total de épocas por configuración.
`train_fraction` (0.5 en standard) permite buscar con la mitad de train para que quepa en Colab; es igual para
todas.

## CNN propia (Integrante 2)

| Hiperparámetro | Espacio | Justificación (completar) |
|---|---|---|
| n_blocks | 3-5 | con 5 poolings 224 → 7×7, como las redes de referencia |
| base_filters, filter_growth | {16, 32, 48} × {1.5, 2} | capacidad acotada para entrenar desde cero |
| kernel_size | {3, 5} | huellas locales de alta frecuencia |
| activation | relu, gelu, swish | |
| pooling | max, avg | avg preserva mejor la energía de alta frecuencia |
| dense_units, dropout, l2 | 64-256, 0.1-0.5, 1e-6-1e-3 (log) | |
| learning_rate | 1e-4-3e-3 (log) | |
| optimizer | adam, adamw, sgd | |
| batch_size | 16, 32, 64 | |

## ResNet50 (Integrante 3) y EfficientNet-B0 (Integrante 4)

| Hiperparámetro | ResNet50 | EfficientNet-B0 | Justificación (completar) |
|---|---|---|---|
| head_learning_rate | 1e-4-3e-3 | 1e-4-3e-3 | |
| finetune_learning_rate | 1e-6-1e-4 | 1e-6-1e-4 | 10-1000× menor que la cabeza |
| unfreeze_blocks | 0-6 de 16 bloques residuales | 0-8 de 16 bloques MBConv | 0 = sin fine-tuning (se compara) |
| extra_dense_layers, head_units | 0-2, {128, 256, 512} | ídem | `head_units` solo actúa si hay capas extra |
| dropout, l2 | 0.1-0.5, 1e-6-1e-3 | ídem | L2 solo en la cabeza |
| optimizer, batch_size | adam/adamw/sgd, {16, 32} | ídem | batch menor por memoria en T4 |

Fijos por diseño: BatchNormalization congeladas, descongelamiento progresivo en 2 etapas, AdamW con
`weight_decay=1e-4`, SGD con momento 0.9 (Nesterov).

## Resultados (completar tras ejecutar)

Para cada arquitectura: mejor configuración, F1 macro / ROC-AUC de internal_val, mejora frente a la configuración
inicial, ganancia del fine-tuning (fase 2 − fase 1), hiperparámetros más sensibles (`reporting.sensitivity`) y
coste (tiempo, parámetros).
