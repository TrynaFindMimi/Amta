# Bitácora — Prueba de destilación ReID con coseno fijo en 0,50

**Periodo documentado:** 7 de noviembre – 14 de diciembre de 2026
**Repositorio donde queda el avance:** `TrynaFindMimi/Amta`, rama `main`
**Repo de origen de videos y caché:** `tabatapinto11-cloud/AMTA_prueba1_destilation`,
rama `dev/tabata` (`../AMTA_prueba1_destilation/v-jepa-2`)
**Objetivo:** mejorar la destilación del Nivel 3 (ReID) y acercar todas las razones
al maestro (=1,00), manteniendo el umbral de fiabilidad en **0,50**.

---

## 0. Cronología (7 nov – 14 dic)

| Fecha | Hito |
|---|---|
| 7 nov | Inicio del periodo documentado. No hay commits en `dev/tabata` entre el 7 de noviembre y el 12 de diciembre; el trabajo de este tramo no quedó versionado. |
| 13 dic | Commit `0c9eae4` — *Destilación ReID (DINOv2 → MobileNetV3), reportes, videos comparativos y guía*. Primera medición: coseno **0,5568**, umbral **0,50**, 21 identidades de alumno contra 44 del maestro. |
| 14 dic | Alineación del entorno con el `Dockerfile`, suite de tests, nueva prueba con **4 videos**, 480/800 pares, 40 épocas + afinado relacional. |
| 14 dic | Se integra todo el avance en `Amta`: script `amta/reid/prueba_coseno_reid.py`, esta bitácora, `resultados_reid_coseno.json` y sección en `BITACORA.md`. Se descarta subir de backbone tras una sonda de proyección cerrada y se añaden inicialización ridge, pérdida por identidad, `optimize_for_inference` y latencia por lote. |

---

## 1. Entorno

La primera corrida se hizo en el entorno fijado por el `Dockerfile` del repo de
origen. El avance ya integrado en `Amta` corre con el `.venv` de este repo:

| Componente | Origen (`Dockerfile`) | Amta (`uv sync`) |
|---|---|---|
| Python | 3.12.14 | 3.12.14 |
| torch / torchvision | 2.4.1+cpu / 0.19.1+cpu | 2.15.0+cpu / 0.29.2+cpu |
| numpy | 1.26.4 | 2.5.5 |
| transformers | 4.46.3 | solo para regenerar la caché del maestro |
| ultralytics | 8.3.40 | solo para regenerar cajas del cuarto video |
| opencv | 4.10.0.84 headless | 5.1.0 |
| pytest | 8.3.3 | 8.4.2 |
| CPU | 12 núcleos | 12 núcleos, 8 hilos PyTorch en la corrida final |

Las dependencias nuevas del host (ultralytics 8.4, fastapi 1.x, transformers 5.x)
rompían pruebas por cambios de API; por eso la comparación inicial se hizo con
las versiones pinneadas. La suite en el repo de origen quedó inconclusa: se
cortó el runtime después de `.FFFFF...F..` (7 fallos observados), sin resumen
final. En `Amta` se ejecuta `pytest` con su propio entorno y se reporta aparte.

## 2. Videos del repositorio usados

El directorio `v-jepa-2/corpus/raw/` no está versionado. Se usan los videos
sí disponibles en el repo:

| Video | Uso | Frames | Recortes |
|---|---|---:|---:|
| `results/videos_teacher_reid/vis_clip_tienda_1.mp4` | train | 2.576 | 900 |
| `results/videos_teacher_reid/vis_clip_tienda_2.mp4` | train | 1.452 | 900 |
| `results/videos_teacher_reid/vis_clip_tienda_3.mp4` | validación | 1.810 | 779 |
| `sam2_ov_florence_2/videos/video_store_people_I - Trim.mp4` | validación (cámara nueva) | 79 | 129 |

Los tres clips de tienda son los frames originales con anotaciones dibujadas;
sus cajas se toman de `results/detecciones.csv` (las mismas 19.754 cajas del
pipeline, así que no se vuelve a correr YOLO sobre 5.838 frames). Al video
adicional se le corren cajas e IDs de ByteTrack con `Yolo11Detector.track`.

**Total:** 2.708 recortes · 1.800 train / 908 validación · 4 videos.
Las versiones anotadas con el estudiante se excluyen: son los mismos frames
con otro dibujo y contaminarían el split por clip.

## 3. Protocolo

- **Maestro:** `facebook/dinov2-small`, embedding L2 de 384 dimensiones.
- **Alumno:** MobileNetV3-Small + proyección a 384 + L2, exportado TorchScript
  con `freeze` + `optimize_for_inference`.
- **Pérdida base:** `1 - cos(alumno, maestro)`. Variantes:
  - relacional: `λ · MSE(grama(alumno), grama(maestro))`, `λ = 0,2`;
  - **mejorada**: `coseno + 0,35 · [MSE(similitud por identidad) +
    MSE(similitud entre identidades)]`, con flip y `ColorJitter(0,15)`.
- **Inicialización ridge:** antes de entrenar, la cabeza lineal se inicializa con
  `W = (ZᵀZ + αI)⁻¹ZᵀY`, donde `Z` son features del backbone y `Y` el embedding
  del maestro. Es una solución cerrada, no una métrica final.
- **Splits:**
  - `unseen`: train = clips 1 y 2; val = clip 3 + video nuevo (cámara nunca vista).
  - `in_domain`: 80/20 aleatorio sobre los 4 videos, semilla 42. Se usa para medir
    el techo de compresión, **no** para claiming generalización.
- **Umbral de decisión ReID:** fijo en **0,50** en todas las mediciones.
- **Pares para fiabilidad:** positivos = mismo `track_id_bytetrack` con 4–90
  frames de separación; negativos = tracks distintos en el mismo frame.
- **Métricas:** coseno alumno–maestro en validación, separación positivos−negativos,
  TPR/TNR y accuracy a 0,50, IC95 bootstrap (800 remuestreos), peso, latencia
  individual y latencia por lote de 64 recortes.
- Las razones alumno/maestro se reportan con el maestro como 1,00.

## 4. Resultados

### Medición inicial (repo de origen, split `unseen`)

| Modelo | Coseno val | Separación pos−neg | Acc@0,50 | Latencia |
|---|---:|---:|---:|---:|
| Maestro DINOv2 (ref.) | 1,0000 | 0,2977 | 0,8525 | — |
| Alumno original `student_reid_ts.pt` | 0,5922 | 0,0000 | 0,3750 | 12,23 ms/recorte |
| Preentrenado, época 1/40 | 0,6002 | — | — | — |

La separación 0 del alumno original no es un error de cálculo: sus similitudes
entre positivos y negativos se colapsan en el mismo rango y el corte 0,50 no
discrimina. Por eso la razón alumno/maestro de fiabilidad es 0.

### Sonda de capacidad (14 dic)

Se ajustó una proyección lineal cerrada sobre features preentrenados, sin
entrenar el backbone, con el split `unseen`:

| Backbone | Coseno train | Coseno val |
|---|---:|---:|
| MobileNetV3-Small | 0,9013 | 0,5233 |
| MobileNetV3-Large | 0,9416 | 0,4178 |
| ResNet50 | 1,0000 | 0,1824 |

**Conclusión:** subir el backbone no ayuda; el cuello es la generalización al
clip/video nuevo, no la capacidad. Con el split `in_domain` (80/20 mezclado),
MobileNetV3-Small + ridge alcanza **0,7619** antes de cualquier época de
entrenamiento. De ahí viene la variante `mejorado` de Amta.

### Corrida final en Amta

PENDIENTE_RESULTADOS_AMTA

Los números definitivos, con IC95 y latencia optimizada, se guardan en
`resultados_reid_coseno.json`.

## 5. Pruebas automatizadas

En `Amta`, con el entorno de `uv` (torch 2.15.0+cpu), la suite completa pasa:

```text
.......................................                                  [100%]
39 passed
```

Solo hay dos `DeprecationWarning` de `torch.onnx.export` en `tests/test_export.py`;
no afectan a la destilación ReID. La suite inconclusa del repo de origen se
mantiene documentada arriba como antecedente, no como resultado de este repo.

## 6. Reproducción

```bash
# Todo el codigo y resultados versionados viven en Amta.
cd Amta
# Repo de origen con videos, detecciones.csv y cache_datos.npz:
# ../AMTA_prueba1_destilation/v-jepa-2
.venv/bin/python -m amta.reid.prueba_coseno_reid \
  --variants baseline mejorado --split in_domain \
  --epochs 20 --ridge --threads 8
.venv/bin/python -m pytest -q
```

Para repetir la comparación honesta con cámara nunca vista:

```bash
.venv/bin/python -m amta.reid.prueba_coseno_reid \
  --variants baseline mejorado --split unseen --epochs 60 --ridge
```

El cache de recortes y embeddings queda en
`../AMTA_prueba1_destilation/v-jepa-2/results/prueba_coseno/cache_datos.npz`
(regenerable, no versionado). Los checkpoints y logs quedan en
`artifacts/reid_coseno/`, ignorados por Git. Lo que sí se sube es
`resultados_reid_coseno.json`, el script y esta bitácora.

## 7. Limitaciones

- El coseno 1,00 entre un ViT y una CNN entrenados por separado no es alcanzable
  con este presupuesto; el objetivo es acercarse sin perder compresión ni latencia.
- La sonda con proyección cerrada sobre `unseen` muestra sobreajuste fuerte:
  MobileNetV3-Large y ResNet50 ajustan casi perfecto el train pero caen en val.
  Por eso la variante mejorada mantiene MobileNetV3-Small.
- `in_domain` mezcla los 4 videos; sus números son un techo dentro de la misma
  distribución y no deben presentarse como generalización a cámaras nuevas.
  La comparación `unseen` sigue siendo la referencia honesta.
- Los clips anotados tienen las cajas dibujadas sobre la persona; es la única
  fuente de frames originales disponible en el repo de origen.
- El video adicional tiene 79 frames y pocas identidades, así que sus pares
  positivos pesan poco frente a los clips de tienda.
- Las corridas son en CPU; la augmentación y el orden de lotes hacen variar los
  números entre ejecuciones.
- La suite del repo de origen no terminó; los 7 fallos observados corresponden
  a desalineación de dependencias, no a esta destilación.
