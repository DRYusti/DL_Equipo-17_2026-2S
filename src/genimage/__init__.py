"""genimage: detección de imágenes generadas por IA y generalización entre generadores (GenImage).

Estructura modular para cinco integrantes (ver README.md y docs/ARQUITECTURA.md):
  common/      interfaces, contratos de datos, configuración, semillas
  data/        Integrante 1: extracción 7-Zip, auditoría, duplicados, manifiesto, sesgos, pipelines P0/P1/P2
  models/      Integrantes 2-4: CNN propia, ResNet50, EfficientNet-B0
  training/    entrenamiento común, fine-tuning en dos fases, Keras Tuner
  evaluation/  Integrante 5: métricas, umbrales, bootstrap, estadística, Grad-CAM, reportes
  experiments/ orquestación del diseño experimental
"""
__version__ = "1.0.0"
