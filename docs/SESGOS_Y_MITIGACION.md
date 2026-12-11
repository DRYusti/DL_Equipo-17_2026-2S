# Sesgos y *shortcut learning*

En GenImage las dos clases difieren en propiedades técnicas que no tienen que ver con "ser generada por IA":

| Atributo | Riesgo típico en GenImage | Cómo se mide | Mitigación |
|---|---|---|---|
| Formato | `ai` en PNG, `nature` en JPEG (ImageNet) | `pil_format`, AUC univariante | P2 recomprime ambas clases en JPEG |
| Compresión JPEG | solo `nature` tiene artefactos de bloque | `jpeg_quality_est`, `chroma_subsampling`, *blockiness* tras el pipeline | P2 (calidad homogénea 85-95) |
| Resolución | ADM 256×256 vs ImageNet variable | `width`, `height`, `log_pixels`, `bytes_per_pixel` | P2: resolución intermedia común (256) |
| Relación de aspecto / padding | `ai` cuadradas, `nature` rectangulares → padding negro solo en una clase con P0 | `aspect_ratio`, `is_square`, `pad_fraction_p0`, fracción de borde negro tras el pipeline | P1 y P2: recorte cuadrado, sin padding |
| Modo de color | algunas `nature` en L/CMYK | `mode` | conversión a RGB en memoria (todas) |

## Herramientas (`genimage.data.bias`)

1. `class_profile`: perfil técnico por generador y clase.
2. `shortcut_table`: AUC de separabilidad de cada atributo (simétrico: 0.5 = no separa, 1 = separa perfectamente).
   Riesgo: bajo < 0.6 ≤ moderado < 0.75 ≤ alto < 0.9 ≤ muy alto.
3. `metadata_baseline`: regresión logística y árbol de decisión **solo con metadatos técnicos** (sin rutas ni
   nombres de archivo; `FORBIDDEN_COLUMNS` lo garantiza). Entrenamiento en train, umbral en internal_val,
   evaluación en cada prueba con las mismas métricas que las redes.
4. `pipeline_artifact_features` + `artifact_separability`: miden en la imagen **ya procesada** por P0/P1/P2 la
   fracción de borde negro, la energía de alta frecuencia y la *blockiness* JPEG, para comprobar qué atajo
   elimina cada pipeline.

## Cómo interpretar

- Si el baseline de metadatos obtiene un F1 macro alto en ADM, una red que obtenga lo mismo **no** demuestra haber
  aprendido rasgos de generación.
- Si P0 ≫ P1 ≈ P2 en ADM pero no en externos, el padding/compresión explicaba parte del rendimiento en dominio.
- P2 no elimina todo: las imágenes JPEG originales quedan **doblemente** comprimidas y las de menor resolución se
  remuestrean con factores distintos. Son limitaciones a declarar.
- Las conclusiones son asociativas; ni los baselines ni Grad-CAM prueban causalidad.

## Duplicados (limitaciones registradas en `dedup_limitations.json`)

- Solo se buscan entre las imágenes auditadas (la muestra extraída), no en todo GenImage.
- pHash (Hamming ≤ 4) no detecta recortes fuertes, rotaciones o espejos.
- Los cubos del índice por bandas con más de 3000 elementos se omiten (se registra cuántos).
- Se compara cada prueba contra **todo** el pool limpio de entrenamiento (criterio conservador).
