# Protocolo experimental

## 1. Datos y particiones

- Fuente única: GenImage. Entrenamiento: `ADM/train`. Prueba en dominio: `ADM/val`. Prueba fuera de dominio:
  `val` de BigGAN, GLIDE, Midjourney, SD 1.4, SD 1.5, VQDM y Wukong, **sin reentrenar ni recalibrar**.
- `train` / `internal_val` = 85 % / 15 % estratificado del subconjunto ADM/train seleccionado.
- **Manifiesto común único** por modo (Integrante 1). Todos los modelos, pipelines y semillas usan exactamente
  las mismas imágenes originales y particiones.

## 2. Semillas separadas (adenda §2)

| Semilla | Valor | Controla |
|---|---|---|
| muestreo | 20240517 | qué imágenes se extraen/auditan/seleccionan |
| partición | 31415 | train vs internal_val |
| entrenamiento | 42, 123, 2026 | inicialización, orden de lotes, dropout |
| augmentation | entrenamiento + 1000 | capas aleatorias (instancia nueva por entrenamiento) |
| tuning | 7 | búsqueda de hiperparámetros |
| bootstrap | 999 | remuestreo de la evaluación |

Cambiar la semilla de entrenamiento **no** cambia los datos: la variabilidad entre réplicas mide solo la
inestabilidad del entrenamiento.

## 3. Pipelines comparables (adenda §1)

| | Geometría | Resolución | Compresión |
|---|---|---|---|
| **P0** | letterbox con padding negro (original) | resize directo a 224 | sin cambios |
| **P1** | recorte cuadrado central, sin padding | resize homogéneo a 224 | sin cambios |
| **P2** | recorte cuadrado central | todas las imágenes pasan por 256×256 (Lanczos) antes de 224 | recompresión JPEG en **ambas** clases, calidad determinista por imagen en [85, 95] |

P2 es determinista por `image_id`, así que su salida se cachea con seguridad. Los parámetros de cada pipeline se
guardan con cada modelo (`preprocessing.json`) y forman parte de la clave de caché.

## 4. Diseño factorial

Arquitectura (CNN, ResNet50, EfficientNet-B0) × pipeline (P0, P1, P2) × semilla (42, 123, 2026) × experimento
(ADM-only, multigenerador) = **54 réplicas**.

**Experimento multigenerador:** entrena con ADM + BigGAN + SD 1.4 con el **mismo presupuesto total por clase** que
ADM-only (repartido 1/3 por generador; la parte de ADM es un subconjunto de la selección ADM-only). Los conjuntos
de prueba son **idénticos** a los de ADM-only. Al interpretar, BigGAN y SD 1.4 son "vistos" en multigenerador; la
comparación justa de generalización es sobre GLIDE, Midjourney, SD 1.5, VQDM y Wukong (SD 1.5 es muy parecido a
SD 1.4: tenerlo en cuenta).

## 5. Optimización de hiperparámetros (adenda §3)

- Keras Tuner, **Bayesian Optimization** por defecto (configurable: `hyperband`, `random`).
- Solo train + internal_val. Objetivo `val_f1_macro` (umbral óptimo en internal_val, coherente con el protocolo
  final; configurable a 0.5); `val_roc_auc` registrado.
- EarlyStopping (sobre `val_f1_macro`) y ReduceLROnPlateau (sobre `val_loss`) en cada configuración.
- Presupuesto idéntico entre arquitecturas (mismas configuraciones y épocas por configuración).
- Se entrena además la **configuración inicial** (equivalente al notebook original) con el mismo presupuesto.
- Todas las configuraciones (incluidas las fallidas) quedan en `tuning_results.csv`.

### Modalidades (adenda §3.5)

1. **Ablación controlada (obligatoria):** una búsqueda por arquitectura en el pipeline de referencia
   (`experiment.tuning_reference_pipeline`, por defecto **P1**, el término medio: ni el atajo de padding de P0 ni la
   recompresión extra de P2, para no favorecer a ningún extremo). Los mismos hiperparámetros se usan en P0, P1 y P2.
2. **Optimización individual (opcional, `per_pipeline_tuning: true`):** una búsqueda por arquitectura y pipeline con
   el mismo presupuesto; sus réplicas se guardan en `<modo>/individual/`.

Tras seleccionar, la configuración se **congela** y se entrenan las 3 semillas.

## 6. Fine-tuning (ResNet50 y EfficientNet-B0)

- **Fase 1:** extractor congelado; se entrena la cabeza (`head_learning_rate`).
- **Fase 2:** se parte del mejor estado de la fase 1 y se descongelan progresivamente los últimos
  `unfreeze_blocks` bloques (en `progressive_steps` etapas), con `finetune_learning_rate`.
- **BatchNormalization siempre congeladas** (modo inferencia en Keras 3): conservan las estadísticas de ImageNet.
- Se conserva el mejor estado de internal_val **entre ambas fases** y se registra `val_f1_macro_phase1`,
  `val_f1_macro_phase2` y la ganancia.

## 7. Evaluación (adenda §4)

- Principales: F1 macro, ROC-AUC, balanced accuracy. Complementarias: precision, recall, especificidad, F1 de `ai`.
- Umbral **solo** con internal_val (`f1_macro` o `youden`); se aplica sin cambios a todas las pruebas.
- IC 95 % bootstrap estratificado por réplica; IC de la media entre semillas (bootstrap pareado entre semillas);
  media ± DE entre semillas; **bootstrap pareado** para comparar pipelines y arquitecturas sobre las mismas imágenes.
- Análisis por generador y brecha de generalización (ADM − externo).
- Detección automática de clasificadores degenerados (≥ 95 % de predicciones en una clase).
- `verify_completeness` exige todas las condiciones, semillas, generadores y ambas clases antes de aceptar resultados.
- **Ningún conjunto de prueba** interviene en la selección de modelos, umbrales, pipelines o hiperparámetros
  (`DataBundle.training_view` y `assert_train_side_only` lo impiden en código).

## 8. Pesos preentrenados en ImageNet

ResNet50 y EfficientNet-B0 parten de pesos ImageNet; la CNN se entrena desde cero. Consecuencias que deben
discutirse en el informe:

- Las imágenes `nature` de GenImage **son imágenes de ImageNet**. Los extractores preentrenados ya "conocen"
  la distribución de la clase real, lo que puede darles ventaja sin que eso implique detectar mejor rasgos de
  generación.
- Las representaciones de ImageNet son mayormente semánticas y de baja frecuencia, mientras que las huellas de
  generación suelen ser de alta frecuencia; el fine-tuning puede ser necesario para captarlas.
- La comparación CNN vs transferencia mezcla arquitectura y preentrenamiento. Para aislarlo, puede ejecutarse una
  variante con `training.transfer_weights: null` (no forma parte del diseño obligatorio).
- Los pesos ImageNet son un recurso externo de modelo, no datos del experimento: no se usa ninguna imagen fuera de
  GenImage.
