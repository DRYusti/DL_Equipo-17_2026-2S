# Contratos de datos

Definidos en `src/genimage/common/contracts.py` y validados automáticamente al leer/escribir. Si un artefacto no
cumple su contrato se lanza `ContractError` con la acción sugerida.

Convenciones fijas: `nature = 0` (real), `ai = 1` (generada). `score_ai` = salida sigmoide de la clase `ai`.
Rutas siempre **relativas a `DATA_ROOT`** (POSIX), nunca rutas personales.

## 1. Manifiesto común — `<output_root>/<modo>/manifest/manifest.csv`

Una fila por imagen seleccionada. Lo genera **solo** el Integrante 1; está congelado (no se sobrescribe sin
`overwrite=True`).

| Columna | Tipo | Descripción |
|---|---|---|
| `image_id` | str | `img_` + SHA-1(filepath)[:16]; estable entre sesiones |
| `filepath` | str | relativo a DATA_ROOT (`ADM/train/ai/xxx.png`) |
| `generator`, `original_split`, `class_name`, `label` | str/int | origen en GenImage y etiqueta |
| `split_adm_only` | str | `train` · `internal_val` · `in_domain_test` · `external_test` · `none` |
| `split_multigen` | str | ídem para el experimento multigenerador |
| `eval_set` | str | generador del conjunto de prueba (`""` si no es prueba) |
| `sha256`, `phash` | str | hashes de contenido / perceptual |
| `width`, `height`, `aspect_ratio`, `mode`, `pil_format`, `file_size_bytes` | — | metadatos técnicos |
| `jpeg_quality_est`, `chroma_subsampling` | float/str | compresión (NaN / `n/a` si no es JPEG) |
| `dup_group_sha`, `dup_group_phash` | str | grupo de duplicados al que pertenece (registro) |
| `manifest_version` | str | hash del contenido; se copia a cada artefacto derivado |

Reglas verificadas: ids y rutas únicos; etiqueta coherente con la clase; ambas clases en train e internal_val;
ningún `image_id` ni SHA-256 compartido entre entrenamiento y prueba; ningún par pHash ≤ d entre entrenamiento y
prueba; **pruebas idénticas** en ambos experimentos; una única versión.

Archivos acompañantes: `manifest_info.json` (versión, semillas, presupuestos, cuotas multigenerador, generadores
faltantes, conteos), `audit_metadata.csv`, `exclusions.csv`, `duplicate_groups.csv`, `dedup_limitations.json`,
`leakage_report.csv`, `structure.csv`.

## 2. Predicciones — `runs/<exp>/<arch>/<pipeline>/seed_<s>/predictions_<eval_set>.csv`

| Columna | Descripción |
|---|---|
| `image_id` | enlaza con el manifiesto (asociación id ↔ etiqueta ↔ predicción) |
| `experiment`, `architecture`, `pipeline`, `seed` | condición |
| `eval_set` | `internal_val`, `ADM`, `BigGAN`, … |
| `split` | `internal_val`, `in_domain_test`, `external_test` |
| `generator`, `label` | del manifiesto |
| `score_ai` | ∈ [0, 1] |
| `threshold` | único por réplica, elegido **solo** con internal_val |
| `pred` | `score_ai >= threshold` (verificado) |
| `is_synthetic` | `True` solo en datos simulados → rechazados como resultados |
| `manifest_version` | debe coincidir con el manifiesto |

## 3. Réplica — `runs/<exp>/<arch>/<pipeline>/seed_<s>/`

| Archivo | Contenido |
|---|---|
| `model.keras` | mejor estado en internal_val (entre fases en transferencia) |
| `preprocessing.json` | pipeline (P0/P1/P2, parámetros, huella), tamaño, preprocesamiento de la arquitectura, umbral, versión del manifiesto |
| `hyperparameters.json` | configuración congelada usada |
| `history.csv` | por época: fase, pérdidas, `val_f1_macro`, `val_roc_auc`, learning rate |
| `threshold_curve_internal_val.csv` | curva usada para elegir el umbral |
| `run_info.json` | claves de `RUN_INFO_KEYS` + métricas de internal_val, fases de fine-tuning, tiempos, versiones |
| `load_failures.csv` | solo si alguna imagen no pudo leerse (se excluyó, nunca se sustituyó) |

## 4. Tuning — `tuning/<arch>/<pipeline>/` (adenda §3.7)

| Archivo | Contenido |
|---|---|
| `search_space.json` | espacio declarado (del YAML) |
| `tuning_config.json` | método, objetivo, presupuesto, semilla, datos usados, versión del manifiesto, preprocesamiento |
| `tuning_results.csv` | una fila por configuración, **incluidas las fallidas** (`status`, `error`) y la inicial (`is_initial`) |
| `tuning_history.csv` | todas las épocas de todas las configuraciones |
| `best_hyperparameters.json` | mejor configuración (max F1 macro, desempate ROC-AUC) |
| `best_tuned_model.keras` | modelo de la mejor configuración |
| `tuning_ranking.csv` | ranking |
| `kt/` | estado de Keras Tuner (permite reanudar) |

`load_best_hyperparameters()` permite reproducir el mejor entrenamiento sin repetir la búsqueda.

## 5. Análisis — `analysis/`

`per_replica.csv`, `seed_summary.csv` (media ± DE), `gap.csv`, `bootstrap_ci.csv`, `pipeline_comparison.csv`,
`architecture_comparison.csv` (bootstrap pareado), `degenerate.csv`, `completeness.csv`, figuras PNG. Con datos
simulados todos los archivos llevan el prefijo `SIMULADO_` y las figuras una marca de agua.
