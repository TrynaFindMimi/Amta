# Amta

Investigación aplicada sobre detección de 98 puntos faciales (*facial landmarks*) con el conjunto de datos **WFLW**. El repositorio incluye un paquete de Python reutilizable, pruebas automatizadas, siete cuadernos de experimentos ya ejecutados y una bitácora de avance.

## Resultados principales

| Prueba | Experimento | Resultado |
| --- | --- | --- |
| 01 | Línea base MobileNetV3-Small | NME test **29,29 %** · PCK@0,05 **3,58 %** |
| 02 | Destilación ResNet50 → MobileNetV3 | Alumno sin destilar **38,67 %** · destilado 73,22 % |
| 03 | Pseudoetiquetado | Solo etiquetas **57,06 %** · con pseudoetiquetas 111,83 % |
| 04 | Ablación pérdida/resolución | Mejor: **Wing a 112 px**, NME 37,83 % |
| 05 | Robustez | Pose extrema **55,89 %**, el caso más difícil |
| 06 | Eficiencia ONNX/INT8 | FP32 **2,37 ms**, INT8 1,27 MB · NME 46,26 % |
| 07 | Análisis por punto | NME **32,96 %** · peores puntos: nariz y boca |

Los resultados son de una corrida corta en CPU y no son comparables con el estado del arte del paper. El detalle está en [`BITACORA.md`](BITACORA.md).

## Estructura

```text
amta/                  paquete: datos, modelos, pérdidas, métricas, entrenamiento, ONNX, visualización
tests/                 39 pruebas unitarias
scripts/download_data.py   descarga WFLW y construye la caché de recortes
scripts/build_notebooks.py genera los siete cuadernos (solo código)
prueba_01_linea_base.ipynb ... prueba_07_analisis.ipynb
BITACORA.md            resumen del avance, resultados y próximos pasos
```

## Cómo levantar el proyecto

Requiere Python 3.11 o superior y [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/TrynaFindMimi/Amta.git
cd Amta
uv sync
```

### 1. Descargar y preparar los datos

```bash
uv run python scripts/download_data.py
```

El script descarga las anotaciones COCO de OpenMMLab y las imágenes originales de WFLW desde Google Drive, las extrae en `data/wflw_coco/` y construye los recortes en `data/wflw_cache/`.

- 7.500 caras de entrenamiento y 2.500 de prueba.
- 98 puntos por cara.
- Recorte cuadrado con margen 1,25, guardado a 160×160.
- Puntos normalizados a `[0, 1]`; se descartan anotaciones fuera de `[-0,15, 1,15]`.

### 2. Ejecutar las pruebas

```bash
uv run pytest
```

### 3. Abrir los experimentos

```bash
uv run jupyter lab
```

Los cuadernos ya contienen las salidas de la última ejecución. Para reejecutar uno con menos datos y tiempo:

```bash
AMTA_TRAIN_LIMIT=1000 AMTA_EPOCHS=2 AMTA_SIZE=96 \
  uv run jupyter nbconvert --to notebook --execute --inplace prueba_01_linea_base.ipynb
```

Variables disponibles: `AMTA_SEED`, `AMTA_SIZE`, `AMTA_BATCH`, `AMTA_WORKERS`, `AMTA_EPOCHS`, `AMTA_TRAIN_LIMIT`, `AMTA_TEST_LIMIT`, `AMTA_LABELED`, `AMTA_UNLABELED`, `AMTA_DATA` y `AMTA_ARTIFACTS`.

Las métricas, checkpoints y figuras se guardan en `artifacts/pruebaN/`. Esa carpeta y los datos no se versionan.

## Experimentos

| Cuaderno | Qué hace |
| --- | --- |
| `prueba_01_linea_base.ipynb` | MobileNetV3-Small con pérdida Wing; NME, PCK e intervalo bootstrap. |
| `prueba_02_destilacion.ipynb` | Profesor ResNet50 frente a alumno MobileNet con y sin destilación (Wing + RKD). |
| `prueba_03_pseudoetiquetado.ipynb` | Entrenamiento solo con etiquetas frente a etiquetas más predicciones sin etiquetar. |
| `prueba_04_ablacion.ipynb` | Wing frente a Smooth L1 y 96 frente a 112 px. |
| `prueba_05_robustez.ipynb` | Subconjuntos oficiales de WFLW y corrupciones sintéticas. |
| `prueba_06_eficiencia.ipynb` | PyTorch, ONNX FP32 y ONNX INT8: tamaño, latencia y precisión. |
| `prueba_07_analisis.ipynb` | Error por punto, por región, curva PCK e intervalo bootstrap. |

## Métodos

La referencia es **Look at Boundary: A Boundary-Aware Face Alignment Algorithm** (Wu et al., CVPR 2018), que introduce WFLW y propone mapas de bordes faciales para guiar la regresión. En esta etapa se implementó una línea base de regresión directa y las comparaciones de compresión, semi-supervisión y error. La rama de bordes queda como trabajo futuro.

La destilación usa:

```text
L = α·Wing(alumno, GT) + β·Wing(alumno, profesor) + γ·RKD(alumno, profesor)
```

con `α=0,5`, `β=0,4`, `γ=0,1`. El profesor es un ResNet50 con backbone congelado; el alumno es MobileNetV3-Small. `RKD` compara matrices de similitud coseno, por lo que no hace falta que las dimensiones de los embeddings coincidan.

## Hardware y reproducibilidad

La corrida incluida se hizo en CPU de 12 núcleos, sin GPU, con semilla 42. Por eso se usan subconjuntos y pocas épocas: el objetivo es demostrar el flujo experimental y las comparaciones, no alcanzar el estado del arte. Los resultados pueden variar ligeramente por la augmentación y el orden de los lotes.

## Datos y licencia

WFLW se distribuye para investigación. Las imágenes no se incluyen en el repositorio; deben descargarse con el script y respetar la licencia original.
