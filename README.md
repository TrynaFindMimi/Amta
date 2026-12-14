# Amta

Detección de 98 puntos faciales sobre WFLW.

Este repositorio contiene el código y los experimentos de un trabajo de investigación sobre alineación facial. La idea es tener un pipeline reproducible para entrenar modelos, medir el error y comparar técnicas sin depender de Colab.

Los experimentos se hicieron en CPU, con subconjuntos de WFLW y pocas épocas. Los errores son altos y no deben leerse como resultados del estado del arte. Su utilidad está en que todas las comparaciones usan los mismos datos, métricas y divisiones.

## Contenido

- `amta/`: carga de WFLW, recortes, modelos MobileNetV3 y ResNet50, pérdidas, métricas NME y PCK, entrenamiento, exportación ONNX/INT8 y gráficas.
- `tests/`: 39 pruebas unitarias.
- `prueba_01_linea_base.ipynb` a `prueba_07_analisis.ipynb`: siete experimentos ejecutados, con sus resultados guardados.
- `scripts/download_data.py`: descarga WFLW y construye la caché de recortes.
- `scripts/build_notebooks.py`: genera los cuadernos (solo código, sin celdas de texto).
- `BITACORA.md`: decisiones, resultados y próximos pasos.
- `amta/reid/`: destilación ReID DINOv2 → MobileNetV3 con umbral coseno fijo en 0,50.
- `BITACORA_REID_COSENO.md` y `resultados_reid_coseno.json`: bitácora y métricas de esa prueba.

## Resultados

| Prueba | Experimento | Resultado en test |
| --- | --- | --- |
| 01 | Línea base MobileNetV3-Small | NME 29,29 %, PCK@0,05 3,58 % |
| 02 | Destilación ResNet50 a MobileNetV3 | Sin destilar 38,67 %, destilado 73,22 % |
| 03 | Pseudoetiquetado | Solo etiquetas 57,06 %, con pseudoetiquetas 111,83 % |
| 04 | Pérdida y resolución | Mejor: Wing a 112 px, NME 37,83 % |
| 05 | Robustez | Pose extrema 55,89 %, la condición más difícil |
| 06 | ONNX e INT8 | FP32 2,37 ms por imagen, INT8 1,27 MB |
| 07 | Análisis por punto | NME 32,96 %, peores puntos en nariz y boca |

La destilación y el pseudoetiquetado empeoraron la línea base en estas corridas. La explicación está en la bitácora: el profesor era más débil que el alumno y las pseudoetiquetas venían de un modelo todavía inestable.

## Docker

La forma más rápida de levantar todo. La imagen trae PyTorch con ROCm para la GPU AMD y Jupyter.

```bash
git clone https://github.com/TrynaFindMimi/Amta.git
cd Amta
docker compose up --build
```

Después abre <http://127.0.0.1:8888>. Los cuadernos, datos y artefactos quedan montados desde el repositorio.

Para comprobar la GPU y correr las pruebas:

```bash
docker compose run --rm amta python -c "import torch; print(torch.cuda.is_available())"
docker compose run --rm amta pytest
```

La imagen pesa unos 12,5 GB. Si la GPU no aparece, revisa que el host tenga el driver `amdgpu` y `/dev/kfd`. En equipos sin GPU AMD el contenedor funciona igual, pero en CPU.

## Instalación local

Hace falta Python 3.11 o superior y [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Datos

```bash
uv run python scripts/download_data.py
```

El script baja las anotaciones COCO de OpenMMLab y las imágenes originales desde Google Drive. Las extrae en `data/wflw_coco/` y genera los recortes en `data/wflw_cache/`.

WFLW tiene 7.500 caras de entrenamiento y 2.500 de prueba. Cada cara tiene 98 puntos. El recorte es cuadrado, con margen 1,25, y se guarda a 160×160. Los puntos se normalizan a `[0, 1]` y se descartan las anotaciones con coordenadas fuera de `[-0,15, 1,15]`.

## Ejecución

```bash
uv run jupyter lab
```

Los cuadernos ya incluyen las salidas de la última ejecución. Para repetir uno con menos datos:

```bash
AMTA_TRAIN_LIMIT=1000 AMTA_EPOCHS=2 AMTA_SIZE=96 \
  uv run jupyter nbconvert --to notebook --execute --inplace prueba_01_linea_base.ipynb
```

Variables disponibles: `AMTA_SEED`, `AMTA_SIZE`, `AMTA_BATCH`, `AMTA_WORKERS`, `AMTA_EPOCHS`, `AMTA_TRAIN_LIMIT`, `AMTA_TEST_LIMIT`, `AMTA_LABELED`, `AMTA_UNLABELED`, `AMTA_DATA` y `AMTA_ARTIFACTS`.

Las métricas, checkpoints y figuras se guardan en `artifacts/pruebaN/`. Los datos y los artefactos no se suben al repositorio.

## Pruebas

```bash
uv run pytest
```

## Experimentos

| Cuaderno | Qué hace |
| --- | --- |
| `prueba_01_linea_base.ipynb` | MobileNetV3-Small con pérdida Wing. Mide NME, PCK e intervalo bootstrap. |
| `prueba_02_destilacion.ipynb` | Profesor ResNet50 frente a alumno MobileNet, con y sin destilación (Wing + RKD). |
| `prueba_03_pseudoetiquetado.ipynb` | Entrena solo con etiquetas y luego añade predicciones sobre datos sin etiquetar. |
| `prueba_04_ablacion.ipynb` | Compara Wing con Smooth L1 y 96 con 112 píxeles. |
| `prueba_05_robustez.ipynb` | Evalúa los subconjuntos oficiales de WFLW y varias corrupciones sintéticas. |
| `prueba_06_eficiencia.ipynb` | Compara PyTorch, ONNX FP32 y ONNX INT8 en tamaño, latencia y precisión. |
| `prueba_07_analisis.ipynb` | Error por punto, por región, curva PCK e intervalo bootstrap. |

## Destilación ReID

Experimento separado del de landmarks, integrado el 14 de diciembre. Usa 4 videos
del repo `AMTA_prueba1_destilation` (2.708 recortes) y mantiene el umbral de
fiabilidad en **0,50**. El maestro es `facebook/dinov2-small` y el alumno es
MobileNetV3-Small con proyección a 384 dimensiones, exportada a TorchScript
optimizado. Se reportan coseno contra el maestro, separación positivos−negativos,
accuracy a 0,50, IC95 bootstrap y latencia individual y por lote.

```bash
.venv/bin/python -m amta.reid.prueba_coseno_reid \
  --variants baseline mejorado --split in_domain \
  --epochs 20 --ridge --threads 8
```

El split `in_domain` mezcla los 4 videos y mide el techo dentro de la misma
distribución. Para medir generalización a cámara nunca vista, usar
`--split unseen`. Los videos y la caché se leen desde
`../AMTA_prueba1_destilation/v-jepa-2`; los checkpoints y logs van a
`artifacts/reid_coseno/` y no se versionan. El detalle está en
`BITACORA_REID_COSENO.md`.

## Métodos

El trabajo toma como referencia **Look at Boundary: A Boundary-Aware Face Alignment Algorithm** (Wu et al., CVPR 2018), que introduce WFLW y propone usar mapas de bordes faciales para guiar la regresión. Aquí se implementó una regresión directa de landmarks y las comparaciones de compresión, semi-supervisión y análisis de error. La rama de bordes del paper queda pendiente.

La destilación usa tres términos:

```text
L = α·Wing(alumno, GT) + β·Wing(alumno, profesor) + γ·RKD(alumno, profesor)
```

con `α=0,5`, `β=0,4` y `γ=0,1`. El profesor es un ResNet50 con el backbone congelado. El alumno es MobileNetV3-Small. `RKD` compara matrices de similitud coseno, así que no hace falta que los embeddings tengan la misma dimensión.

## Nota sobre los números

La corrida se hizo con semilla 42, pero la augmentación y el orden de los lotes pueden cambiar un poco los resultados entre ejecuciones. Los valores de la tabla corresponden a la última ejecución guardada en los cuadernos.

WFLW se distribuye para investigación. Las imágenes no están en el repositorio. Hay que descargarlas con el script y respetar la licencia original.
