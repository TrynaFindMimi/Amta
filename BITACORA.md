# Bitácora de avance

**Proyecto:** detección de 98 puntos faciales sobre WFLW
**Fecha:** 11 de diciembre de 2026
**Hardware:** CPU de 12 núcleos, sin GPU · semilla 42

## Objetivo

Construir una base reproducible para investigar alineación facial con WFLW, medir una línea base y comparar destilación, semi-supervisión, robustez y eficiencia. El paper de referencia es **Look at Boundary: A Boundary-Aware Face Alignment Algorithm** (Wu et al., CVPR 2018), que introduce WFLW y propone mapas de bordes faciales para guiar la regresión de landmarks.

En esta etapa **no se reprodujo la arquitectura LAB completa**. Se implementó una regresión directa con MobileNetV3/ResNet50 como punto de comparación antes de incorporar la rama de bordes.

## Hitos

| Fecha | Hito |
| --- | --- |
| 11 dic | Descarte de Kaggle/300W por credenciales y enlaces inválidos |
| 11 dic | Descarga de WFLW oficial: anotaciones COCO de OpenMMLab e imágenes de los autores |
| 11 dic | Preprocesamiento: recorte cuadrado, caché 160×160, normalización y filtrado |
| 11 dic | Paquete `amta` con datos, modelos, pérdidas, métricas, entrenamiento y ONNX |
| 11 dic | 39 pruebas automatizadas aprobadas |
| 11 dic | Ejecución completa de las pruebas 01 a 07 y guardado de resultados |

## Decisiones técnicas

- **WFLW oficial** en lugar del dataset aumentado de HuggingFace, que tenía imágenes corruptas.
- **Recorte cuadrado con margen 1,25**, caché a 160×160 y reescalado a 96/112.
- **Landmarks en `[0,1]`**; se descartan 101 anotaciones con coordenadas fuera de `[-0,15, 1,15]`.
- **NME normalizado por distancia interocular** (puntos 96 y 97) y **PCK@0,05**.
- **CPU y subconjuntos pequeños** para que los cuadernos se puedan reejecutar.

## Destilación

```text
L = α·Wing(alumno, GT) + β·Wing(alumno, profesor) + γ·RKD(alumno, profesor)
```

- Profesor: ResNet50 preentrenado, backbone congelado y solo la cabeza entrenable.
- Alumno: MobileNetV3-Small.
- `α=0,5`, `β=0,4`, `γ=0,1`.
- `RKD`: MSE entre matrices de similitud coseno de los embeddings (576 y 2048 dimensiones).
- El profesor se evalúa en `eval()` y sin gradientes; solo el alumno actualiza pesos.

## Resultados

### 01 · Línea base supervisada

MobileNetV3-Small, 96 px, 1.700 train, 4 épocas, 400 test.

| Métrica | Validación | Test |
| --- | ---: | ---: |
| NME | 27,98 % | **29,29 %** |
| PCK@0,05 | 4,09 % | 3,58 % |

IC95 del NME en test: **[27,87 %, 30,73 %]**.

### 02 · Destilación ResNet50 → MobileNetV3

850 train, 2 épocas, 96 px, 300 test.

| Modelo | NME test | PCK test |
| --- | ---: | ---: |
| Profesor ResNet50 | 56,60 % | 1,01 % |
| Alumno sin destilar | **38,67 %** | **2,40 %** |
| Alumno destilado | 73,22 % | 0,65 % |

**Resultado negativo.** El profesor era más débil que el alumno y la destilación provocó transferencia negativa. Solo se entrenó la cabeza sobre un backbone congelado, con pocos datos y dos épocas.

### 03 · Pseudoetiquetado

700 etiquetadas, 1.200 sin etiquetar, 2 épocas, 400 test.

| Modelo | NME test | PCK test |
| --- | ---: | ---: |
| Solo etiquetados | **57,06 %** | **0,89 %** |
| Con pseudoetiquetas | 111,83 % | 0,35 % |

**Resultado negativo.** Las pseudoetiquetas venían de un modelo todavía débil y amplificaron el error.

### 04 · Ablación de pérdida y resolución

1.020 train, 2 épocas, 300 test.

| Pérdida | Tamaño | NME test | PCK test |
| --- | ---: | ---: | ---: |
| Wing | 112 | **37,83 %** | **2,54 %** |
| Wing | 96 | 44,03 % | 2,00 % |
| Smooth L1 | 112 | 47,26 % | 1,54 % |
| Smooth L1 | 96 | 49,83 % | 1,74 % |

**Wing a 112 px** fue la mejor combinación.

### 05 · Robustez

1.530 train, 3 épocas, 96 px.

| Condición | NME | PCK |
| --- | ---: | ---: |
| Global | 31,44 % | 3,73 % |
| Desenfoque | 30,43 % | 4,12 % |
| Oclusión | 30,47 % | 3,99 % |
| Expresión | 35,12 % | 2,63 % |
| Pose extrema | **55,89 %** | 0,91 % |
| Iluminación | 29,70 % | 4,19 % |
| Maquillaje | 32,83 % | 3,29 % |
| Ruido sintético | 31,26 % | 4,04 % |
| Desenfoque sintético | 29,36 % | 4,55 % |
| Oscuridad sintética | 31,88 % | 3,51 % |
| Oclusión sintética | 32,79 % | 3,18 % |

La **pose extrema** es la condición más difícil, muy por encima del resto.

### 06 · Eficiencia ONNX e INT8

1.020 train, 2 épocas, 96 px, 300 test.

| Formato | NME | Tamaño | p50 |
| --- | ---: | ---: | ---: |
| PyTorch | 44,03 % | — | 10,46 ms |
| ONNX FP32 | 44,03 % | 4,18 MB | **2,37 ms** |
| ONNX INT8 | 46,26 % | **1,27 MB** | 3,29 ms |

ONNX FP32 acelera unas 4,4× frente a PyTorch. INT8 reduce el tamaño 3,3× con una pérdida de 2,23 puntos de NME, pero en esta CPU fue más lento que FP32.

### 07 · Análisis por punto

1.275 train, 3 épocas, 96 px, 600 test.

- NME test: **32,96 %** · PCK@0,05: 4,28 %.
- IC95 del NME: **[31,07 %, 34,88 %]**.
- Peores puntos: **54, 53, 79, 90, 91** (nariz y boca).
- NME por región: contorno 28,98 %, cejas 34,32 %, nariz **38,96 %**, ojos 32,28 %, boca 36,22 %, pupilas 32,14 %.

La nariz y la boca concentran los errores más altos.

## Limitaciones

- Entrenamiento corto en CPU: los NME son altos y no comparables con el paper.
- La arquitectura LAB con bordes no está implementada todavía.
- El profesor de destilación no es suficientemente fuerte.
- El pseudoetiquetado se aplicó sin filtrado de confianza ni warm-up.
- Los resultados varían con el subconjunto, la augmentación y la semilla.

## Próximos pasos

1. Entrenar con más datos y épocas, idealmente en GPU.
2. Implementar la rama de mapas de bordes del paper.
3. Repetir la destilación con un profesor fuerte y `β, γ` más bajos.
4. Filtrar pseudoetiquetas por confianza y hacer warm-up supervisado.
5. Probar cuantización dinámica y comparar con INT8 estático.
6. Evaluar sobre los 2.500 test completos.

## Reproducibilidad

```bash
uv sync
uv run python scripts/download_data.py
uv run pytest
uv run jupyter lab
```

Cada cuaderno guarda métricas y figuras en `artifacts/pruebaN/`; las salidas ejecutadas quedan dentro del `.ipynb`.

---

## Anexo — Destilación ReID con coseno fijo en 0,50 (7 nov – 14 dic)

Trabajo paralelo al de WFLW, integrado a este repo el 14 de diciembre. El detalle
completo está en [`BITACORA_REID_COSENO.md`](BITACORA_REID_COSENO.md) y los números
versionados en [`resultados_reid_coseno.json`](resultados_reid_coseno.json).

| Fecha | Hito |
|---|---|
| 7 nov | Inicio del periodo documentado; sin commits versionados en el repo de origen hasta el 12 dic. |
| 13 dic | Primera destilación ReID DINOv2 → MobileNetV3: coseno 0,5568, umbral 0,50, 21 identidades de alumno vs 44 del maestro. |
| 14 dic | Prueba con 4 videos del repo (2.708 recortes), 480 positivos y 800 negativos, 40 épocas + afinado relacional. |
| 14 dic | Integración en `Amta`: inicialización ridge, pérdida por identidad, TorchScript optimizado, latencia por lote y este anexo. |

**Resultado inicial:** el alumno original dio coseno **0,5922**, separación
**0,0000** y accuracy **0,3750** a 0,50. Una sonda de proyección cerrada mostró
que agrandar el backbone no ayuda en el split de cámara nueva: MobileNetV3-Small
0,5233, MobileNetV3-Large 0,4178 y ResNet50 0,1824 en validación. Con el split
`in_domain` (80/20 mezclado), MobileNetV3-Small + ridge ya alcanza **0,7619**
antes de entrenar.

El código quedó en `amta/reid/prueba_coseno_reid.py`. Los videos y la caché se
lean desde `../AMTA_prueba1_destilation/v-jepa-2`; los checkpoints y logs se
guardan en `artifacts/reid_coseno/` y no se versionan.
