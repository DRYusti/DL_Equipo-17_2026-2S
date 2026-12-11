# Ejecución en Google Colab

## 0. Preparación (una vez por integrante)

1. Copiar la carpeta `genimage_project/` a `MyDrive/DEEP_LEARNING_EQUIPO_17_Proyecto/genimage_project` (o cambiar `REPO_DIR` en la primera celda).
   Para trabajar en paralelo, lo más cómodo es una carpeta compartida de Drive con el repositorio y otra con los
   artefactos (`paths.output_root`, por defecto `MyDrive/DEEP_LEARNING_EQUIPO_17_Proyecto/GenImage_proyecto`).
2. Comprobar que los zip divididos están en `MyDrive/DEEP_LEARNING_EQUIPO_17_Proyecto/genimage/<GENERADOR>/imagenet_*.zip + .zNN`
   (carpetas `ADM`, `BigGAN`, `glide`, `Midjourney`, `stable_diffusion_v_1_4`, `stable_diffusion_v_1_5`, `VQDM`,
   `wukong`). En SD 1.5 existe un archivo suelto `... (1).z26`: se ignora y se avisa; si falta la parte con el nombre
   correcto (`.z26`), hay que renombrarla en Drive.
3. Entorno de ejecución → GPU (T4 o superior). La primera celda monta Drive e instala `keras-tuner` e `imagehash`.

## 1. Orden de trabajo

| Paso | Quién | Notebook | Modo | Depende de |
|---|---|---|---|---|
| 1 | Integrante 1 | 01 | `dev` | zip en Drive → dataset de desarrollo para todos |
| 2 | Todos | su notebook | `dev` | manifiesto dev (cada notebook lo crea si falta) |
| 3 | Integrante 1 | 01 | `fast` y luego `standard` | — (congela el manifiesto) |
| 4 | Integrantes 2-4 | 02 / 03 / 04 | `fast` → `standard` | manifiesto del modo |
| 5 | Integrante 5 | 05 | cualquiera | predicciones (o simuladas mientras no existan) |
| 6 | Uno del equipo | 06 | `standard` | todo lo anterior |

Los pasos 4 y 5 se ejecutan **en paralelo**: cada integrante escribe solo en `tuning/<su arquitectura>/` y
`runs/*/<su arquitectura>/`.

## 2. Extracción

Cada sesión nueva de Colab empieza con el disco local (`/content`) vacío: las imágenes que extrajo el notebook 01
**no** sobreviven a una desconexión ni a "Desconectar y borrar el entorno de ejecución". El manifiesto sí, porque
está en Drive.

- **Notebook 01**: extrae la muestra del modo con `extract_sample(cfg)` y construye (o carga) el manifiesto.
- **Notebooks 02, 03 y 04** (y 01 al recargar un manifiesto congelado): justo después de cargar el manifiesto, la
  celda *"0. Imágenes del manifiesto en esta sesión"* ejecuta

  ```python
  from genimage.data.archives import ensure_manifest_images
  ensure_manifest_images(cfg, manifest)
  ```

  que comprueba que estén **todas** las imágenes del manifiesto en `paths.extract_root`. Si faltan, imprime el
  diagnóstico (carpeta vacía = sesión nueva; carpeta con otra muestra = el notebook 01 se ejecutó con otro `MODE`)
  y extrae desde los zip de Drive **solo los archivos que lista el manifiesto**, en las mismas rutas. No regenera
  ni modifica el manifiesto (mismos `image_id`, partición y versión). Si después de extraer sigue faltando alguna
  imagen, se detiene con `MissingImagesError` y la lista de ejemplos, en lugar de entrenar con menos imágenes.
  Si todas están, tarda segundos. En una sesión nueva en `standard`, 20-60 min (lectura de Drive).

  **Atajo (recomendado):** antes de ir a los zip, copia las imágenes que falten desde las imágenes del manifiesto
  ya extraídas en Drive: `MyDrive/DEEP_LEARNING_EQUIPO_17_Proyecto/GenImage_extracted_standard.tar` (un solo
  archivo de ~6,5 GB con las rutas relativas del manifiesto; ~1-3 min en Colab) o, si no existe, la carpeta
  `GenImage_extracted/` (más lenta: un archivo a la vez). Cada imagen se verifica con el sha256 del manifiesto;
  lo que falte o no coincida se sigue extrayendo de los zip. Rutas: `paths.prepared_images_tar` y
  `paths.prepared_images_dir` en `configs/base.yaml` (si no existen, se ignoran).
- **Notebook 05**: solo el Grad-CAM lee imágenes; restaura únicamente las pocas que usa.
- **Notebook 06**: no lee imágenes (trabaja con predicciones y metadatos del manifiesto).

Además, la carga de `tf.data` ya no excluye en silencio un archivo **inexistente**: detiene la ejecución con
`MissingImagesError`. Solo las imágenes que existen pero están corruptas se excluyen y se registran en
`load_failures.csv` (como antes).

**Importante:** `MODE` debe ser el mismo en todos los notebooks de una sesión (`standard` para el informe). El
manifiesto que se carga es el de `<output_root>/<MODE>/manifest/`.

## 3. Reanudación tras una desconexión

- Búsqueda: volver a ejecutar la celda; Keras Tuner continúa desde `tuning/<arch>/<pipeline>/kt/`.
  Si se **modifica el espacio de búsqueda** después de empezar, hay que borrar (o renombrar) esa carpeta
  `tuning/<arch>/<pipeline>/`: Keras Tuner no mezcla espacios distintos de forma fiable.
- Réplicas: las que tienen `run_info.json` se omiten; solo se entrena lo que falta.
- Caché de `tf.data`: versionada; si cambia el manifiesto o el pipeline se invalida sola.

## 4. Tiempos orientativos (T4, no son promesas)

| Etapa | fast | standard |
|---|---|---|
| Extracción + auditoría | minutos | 20-60 min (lectura de Drive) |
| Tuning CNN (20 configs) | minutos | 2-4 h |
| Tuning ResNet50 / EfficientNet-B0 (20 configs) | minutos | 3-6 h cada una |
| 18 réplicas por arquitectura | < 30 min | 4-10 h por arquitectura |
| Análisis (bootstrap 2000) | segundos | 10-30 min (CPU) |

Con `train_fraction: 0.5` la búsqueda usa la mitad de train (igual para las tres arquitecturas). Si el
presupuesto de Colab no alcanza, se puede dividir por pipelines o semillas
(`run_final_trainings(..., pipelines=["P0"], seeds=[42])`) en varias sesiones.

## 5. Scripts equivalentes (sin notebook)

```bash
python scripts/build_manifest.py --mode standard --extract
python scripts/run_tuning.py --arch ResNet50 --mode standard
python scripts/run_final.py  --arch ResNet50 --mode standard
python scripts/analyze.py    --mode standard --strict
```
