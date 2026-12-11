# Arquitectura modular

## Principio

Cada integrante trabaja en **su** archivo y se comunica con los demás solo a través de **artefactos en disco con
contrato** (manifiesto, predicciones, `run_info.json`, artefactos de tuning). Ningún módulo importa el notebook de
otro; ningún integrante genera particiones propias.

```
               configs/*.yaml  (protocolo congelado)
                      │
   Integrante 1  ─────┼──► manifest.csv  (+ audit, exclusions, duplicate_groups, dedup_limitations)
   genimage.data      │         │
                      │         ▼
   Integrantes 2-4 ───┼──► tuning/<arch>/<pipeline>/{search_space, tuning_config, tuning_results,
   genimage.models    │         best_hyperparameters, best_tuned_model.keras, tuning_history}
   genimage.training  │         │
                      │         ▼
                      └──► runs/<exp>/<arch>/<pipeline>/seed_<s>/{model.keras, preprocessing.json,
                                 hyperparameters.json, history.csv, run_info.json, predictions_*.csv}
                                │
   Integrante 5  ◄──────────────┘  (solo lee predicciones: no necesita TensorFlow)
   genimage.evaluation ──► analysis/*.csv, *.png
                                │
   06_integracion_final ◄───────┘  verify_completeness(strict=True)
```

## Interfaces comunes (`genimage.common.interfaces`)

| Interfaz | Responsabilidad | Usada por |
|---|---|---|
| `DataBundle.from_manifest(manifest, experiment, data_root)` | particiones de un experimento leídas del manifiesto; `training_view()` elimina las pruebas | 2, 3, 4, tuning |
| `genimage.data.dataset.make_dataset(...)` | carga + pipeline P0/P1/P2 + caché versionada + augmentation + preprocesamiento | trainer |
| `ArchitectureSpec` (`define_search_space`, `build`, `preprocess`, `block_groups`, `gradcam_layer`) | construcción de modelos | 2, 3, 4 |
| `training.trainer.train_model / train_final` | entrenamiento (1 o 2 fases), umbral en internal_val, guardado | 2, 3, 4 |
| `training.trainer.predict_frame` | inferencia trazable con contrato de predicciones | trainer, 5 |
| `training.tuning.run_search / load_best_hyperparameters` | Keras Tuner reutilizable y reproducción sin repetir búsqueda | 2, 3, 4 |
| `ResultStore` | rutas estándar y escritura validada de resultados | todos |

Para añadir una arquitectura basta con implementar `ArchitectureSpec`, registrarla en `genimage/models/__init__.py`
y crear su `configs/tuning/<arch>.yaml`.

## Dependencias entre módulos

- `common` no depende de nadie.
- `data` depende de `common` (TensorFlow solo en `dataset.py` y `augment.py`).
- `evaluation` depende de `common` (TensorFlow solo en `gradcam.py`): el Integrante 5 puede trabajar en una sesión
  sin GPU usando predicciones reales o **simuladas** (`evaluation/synthetic.py`).
- `models` y `training` dependen de `common`, `data` y `evaluation.metrics/thresholds`.
- `experiments.runner` orquesta todo.

## Ejecución independiente

Cada notebook arranca con la misma celda de configuración y:
- lee el manifiesto congelado del modo (`load_manifest`), o en `dev` lo crea desde GenImage (`ensure_manifest`);
- el Integrante 5 usa datos simulados (marcados) si aún no hay predicciones;
- los entrenamientos y la búsqueda son **reanudables** (Keras Tuner con `overwrite=False`; réplicas con
  `run_info.json` se omiten).
