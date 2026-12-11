# Real or AI: ¿generaliza un detector de imágenes generadas a generadores que nunca vio?

Proyecto final de Deep Learning, Equipo 17. TensorFlow/Keras sobre el dataset **GenImage**.

## Pregunta

Un detector que distingue fotos reales de imágenes generadas, entrenado solo con imágenes de **ADM**, ¿sigue
funcionando con generadores que nunca vio? Se evalúa en **BigGAN, GLIDE, Midjourney, Stable Diffusion 1.4 y 1.5, VQDM y
Wukong**, y se comparan tres arquitecturas: una **CNN propia** entrenada desde cero, **ResNet50** y **EfficientNet-B0**
(las dos últimas con pesos ImageNet y fine-tuning).

## Diseño experimental

- **Datos.** Solo GenImage (clases `nature` y `ai`). Manifiesto congelado de 32 666 imágenes (versión `mb869cfd0b2`):
  5 000 imágenes por clase para entrenar (85 % entrenamiento y 15 % validación interna), 1 000 por clase para la prueba en ADM y 1 000 por clase para cada generador
  externo. Se auditan corruptos, duplicados perceptuales y fuga entre particiones (`results/standard/manifest/`).
- **Dos experimentos.**
  - `adm_only`: entrena solo con ADM.
  - `multigen`: entrena con ADM, BigGAN y SD 1.4, con el mismo presupuesto total por clase.
  En ambos, los generadores **no vistos** comunes son GLIDE, Midjourney, SD 1.5, VQDM y Wukong.
- **Tres pipelines de preprocesamiento** (`configs/pipelines.yaml`), para controlar atajos de formato:
  - **P0**: letterbox con padding negro a 224×224 (pipeline original).
  - **P1**: recorte cuadrado central a 224×224, sin padding.
  - **P2**: P1 + resolución intermedia común (256) + recompresión JPEG (calidad 85-95) en ambas clases.
- **Búsqueda de hiperparámetros** con Keras Tuner (bayesiana, 20 configuraciones por arquitectura, sobre P1),
  objetivo F1 macro en validación interna. El umbral de decisión también se elige en validación interna.
- **3 semillas** por condición (42, 123, 2026): 3 arquitecturas × 2 experimentos × 3 pipelines × 3 semillas =
  **54 modelos entrenados**.
- **Métricas:** F1 macro, ROC-AUC, exactitud balanceada; IC 95 % y bootstrap pareado para comparar condiciones.

Detalle completo en [`docs/PROTOCOLO_EXPERIMENTAL.md`](docs/PROTOCOLO_EXPERIMENTAL.md) y
[`docs/SESGOS_Y_MITIGACION.md`](docs/SESGOS_Y_MITIGACION.md).

## Modelos

| | CNN propia | ResNet50 | EfficientNet-B0 |
|---|---|---|---|
| Pesos iniciales | aleatorios | ImageNet | ImageNet |
| Parámetros | 0,21 M | 23,9 M | 4,1 M |
| Tamaño del modelo | 2,6 MB | 236 MB | 42 MB |
| Entrenamiento | una fase | cabeza congelada → fine-tuning en 2 etapas (3 y 5 bloques, BN congeladas) | igual que ResNet50 |
| Hiperparámetros elegidos | 4 bloques conv (16 filtros, ×1,5 por bloque, kernel 5), ReLU, max-pooling, densa 128, dropout 0,1, AdamW lr 2,6e-4, batch 32 | cabeza 1 capa extra de 128, dropout 0,5, Adam lr 2,4e-4 (cabeza) / 3,8e-5 (fine-tuning), batch 32 | cabeza 512, dropout 0,3, Adam lr 2,6e-3 (cabeza) / 6,3e-5 (fine-tuning), batch 16 |

Diagramas: [CNN](docs/figuras/arq_cnn.png) · [ResNet50](docs/figuras/arq_resnet.png) ·
[EfficientNet-B0](docs/figuras/arq_effnet.png) · [esquema de fine-tuning](docs/figuras/arquitecturas_finetuning.png).
Espacios de búsqueda y justificación: [`docs/HIPERPARAMETROS.md`](docs/HIPERPARAMETROS.md) y `configs/tuning/`.
Resultados de la búsqueda: `results/standard/tuning/<arquitectura>/`.

## Resultados

F1 macro en los 5 generadores no vistos (media ± DE de 3 semillas). Tabla completa, por generador y con ADM, en
[`notebooks/07_comparativa_arquitecturas.ipynb`](notebooks/07_comparativa_arquitecturas.ipynb).

| Experimento | Arquitectura | P0 | P1 | P2 | F1 en ADM (P1) |
|---|---|---|---|---|---|
| adm_only | CNN | 0,935 ± 0,028 | 0,431 ± 0,117 | 0,426 ± 0,113 | 0,865 |
| adm_only | ResNet50 | 0,880 ± 0,010 | 0,455 ± 0,009 | 0,418 ± 0,031 | 0,953 |
| adm_only | EfficientNet-B0 | 0,913 ± 0,014 | 0,511 ± 0,004 | 0,506 ± 0,007 | 0,857 |
| multigen | CNN | 0,957 ± 0,005 | 0,615 ± 0,022 | 0,599 ± 0,023 | 0,599 |
| multigen | ResNet50 | 0,965 ± 0,005 | 0,760 ± 0,016 | 0,749 ± 0,009 | 0,800 |
| multigen | EfficientNet-B0 | 0,961 ± 0,003 | 0,747 ± 0,013 | 0,738 ± 0,003 | 0,646 |

![F1 en generadores no vistos por condición](results/standard/figuras/f1_no_vistos_por_condicion.png)

![F1 por generador con P1](results/standard/figuras/f1_por_generador_P1.png)

**El atajo de P0.** En P0, la fracción de borde negro por sí sola separa reales de generadas con AUC 0,976
(`results/standard/bias/atajos_tras_pipeline.csv`): las imágenes reales de ImageNet no son cuadradas y reciben
padding, las generadas sí lo son. En P1 y P2 ese atributo baja a 0,51, así que la comparación válida entre
arquitecturas es la de P1/P2.

## Conclusiones

1. **P0 no sirve para comparar arquitecturas.** Sus F1 altos en no vistos (≥ 0,88) miden en buena parte el atajo del
   padding, no la detección de imágenes generadas.
2. **Sin el atajo y entrenando solo con ADM, ninguna arquitectura generaliza.** En `adm_only` con P1/P2 el F1 en no
   vistos queda entre 0,42 y 0,51, cerca del azar. EfficientNet-B0 es la mejor (≈ 0,51) y la única sin réplicas
   degeneradas; CNN y ResNet50 tienen 51 casos réplica×generador que predicen casi todo de una sola clase.
3. **ResNet50 es la que más se sobreajusta a ADM:** mejor F1 en ADM con P1/P2 (≈ 0,95) y la brecha más grande frente a
   los no vistos (0,50-0,54).
4. **Entrenar con varios generadores es lo que más ayuda.** En `multigen` con P1/P2, ResNet50 (≈ 0,75-0,76) y
   EfficientNet-B0 (≈ 0,74-0,75) suben más de 0,2 en no vistos. La CNN propia se queda en ≈ 0,60-0,62.
5. **ResNet50 y EfficientNet-B0 empatan en `multigen`:** la diferencia (≈ 0,01) es del orden de una desviación
   estándar. EfficientNet-B0 es más estable entre semillas y unas 6 veces más pequeña.
6. **P2 (recompresión JPEG) no mejora sobre P1** en ninguna arquitectura.
7. La salida del modelo es una predicción estadística, no una prueba forense, y los scores no están calibrados.

El análisis estadístico (IC 95 %, bootstrap pareado, Grad-CAM) está en
[`notebooks/05_integrante5_evaluacion.ipynb`](notebooks/05_integrante5_evaluacion.ipynb) y la integración final en
[`notebooks/06_integracion_final_y_conclusiones.pdf`](notebooks/06_integracion_final_y_conclusiones.pdf).
El análisis de datos y sesgos está en [`docs/Informe_datos_y_sesgos.pdf`](docs/Informe_datos_y_sesgos.pdf).

## Estructura del repositorio

```
notebooks/
  01_integrante1_datos_y_sesgos.ipynb   auditoría, manifiesto y análisis de sesgos
  02_integrante2_cnn.ipynb              CNN propia: búsqueda de hiperparámetros y 18 entrenamientos
  03_integrante3_resnet50.ipynb         ResNet50: búsqueda, fine-tuning y 18 entrenamientos
  04_integrante4_efficientnetb0.ipynb   EfficientNet-B0: búsqueda, fine-tuning y 18 entrenamientos
  05_integrante5_evaluacion.ipynb       métricas, IC 95 %, bootstrap pareado, Grad-CAM
  06_integracion_final.ipynb (+ .pdf)   verificación de completitud y tablas finales
  07_comparativa_arquitecturas.ipynb    comparación de las 54 réplicas y conclusiones
src/genimage/        código del proyecto
  data/              extracción de los zip, auditoría, duplicados, manifiesto, pipelines P0/P1/P2, tf.data, sesgos
  models/            cnn.py, resnet50.py, efficientnet.py
  training/          entrenamiento en dos fases y búsqueda con Keras Tuner
  evaluation/        métricas, umbrales, bootstrap, estadística, Grad-CAM, reportes
  experiments/       orquestación de búsqueda, réplicas y análisis
  common/            configuración, semillas, contratos de datos
configs/             base.yaml (rutas, semillas, modos), pipelines.yaml, tuning/*.yaml (espacios de búsqueda)
scripts/             build_manifest, make_dev_dataset, run_tuning, run_final, analyze
results/standard/    resultados livianos (abajo)
docs/                protocolo, sesgos, hiperparámetros, arquitectura del código, ejecución, informe de datos, figuras
```

### `results/standard/`

| Ruta | Contenido |
|---|---|
| `manifest/` | manifiesto congelado, exclusiones, grupos de duplicados, reporte de fuga |
| `bias/` | atajos por pipeline, perfil técnico, baseline de metadatos, ejemplos de P0/P1/P2 |
| `tuning/<arquitectura>/` | las 20 configuraciones probadas, ranking, mejor configuración y figuras de la búsqueda |
| `runs/<experimento>/<arquitectura>/<pipeline>/seed_<s>/run_info.json` | cada uno de los 54 modelos: hiperparámetros, preprocesamiento, umbral, métricas en validación, tiempo |
| `runs_summary.csv` | una fila por modelo |
| `figuras/` | figuras de resultados |

## Datos, pesos y predicciones (Google Drive)

Las imágenes, los pesos (`model.keras`) y las predicciones por imagen no están en el repositorio por su tamaño.

| Qué | Enlace |
|---|---|
| Dataset GenImage (zip divididos por generador) | [genimage](https://drive.google.com/drive/folders/1jGt10bwTbhEZuGXLyvrCuxOI0cBqQ1FS) |
| Muestra extraída del modo standard (tar, 6,5 GB) | [GenImage_extracted_standard.tar](https://drive.google.com/file/d/1brmt_HXSYqQr6U_xDG_PnHmDBbZRn6vO) |
| Artefactos completos del modo standard | [standard](https://drive.google.com/drive/folders/1sSHd6k0uY4KBwujfEuUYX81NNkr6Fe-E) |
| Pesos y predicciones de los 54 modelos | [runs/adm_only](https://drive.google.com/drive/folders/1QPsFqQ1xerq-lt94OyimIu7ZSH-e270w) · [runs/multigen](https://drive.google.com/drive/folders/1wpWtVH3S3c7iHPzOg0PYLY-WTqsyfKMi) |
| Presentación | [Presentación proyecto final](https://docs.google.com/presentation/d/1-Kf71OBG1eObZSaQFCRtMSaQFBLTuiZBtyBjCelZbpY/edit) |

Cada carpeta `seed_<s>` de Drive tiene `model.keras`, `predictions_<generador>.csv`, `history.csv` y el mismo
`run_info.json` que está en este repositorio.

## Cómo ejecutar

Los notebooks están pensados para Google Colab con GPU (T4 o superior).

1. Copiar este repositorio a `MyDrive/DEEP_LEARNING_EQUIPO_17_Proyecto/genimage_project` (o ajustar `REPO_DIR` en la
   primera celda de cada notebook) y los zip de GenImage a `MyDrive/DEEP_LEARNING_EQUIPO_17_Proyecto/genimage/`.
2. Abrir el notebook y ejecutar todo. La primera celda monta Drive e instala `requirements.txt`.
3. Orden: 01 (crea el manifiesto) → 02, 03, 04 (en cualquier orden) → 05 → 06. El 07 solo lee resultados.
4. `MODE = "fast"` valida el flujo completo en minutos; `MODE = "standard"` reproduce los resultados del informe.

Para revisar resultados sin entrenar: descargar `model.keras` desde Drive y cargarlo con `keras.models.load_model`;
el `run_info.json` de ese modelo indica el preprocesamiento y el umbral.

Paso a paso, tiempos y reanudación: [`docs/EJECUCION_COLAB.md`](docs/EJECUCION_COLAB.md).

| Modo | Imágenes por clase (train · ADM test · externo) | Configuraciones de búsqueda |
|---|---|---|
| `fast` | 300 · 100 · 100 | 4 |
| `standard` | 5 000 · 1 000 · 1 000 | 20 |
