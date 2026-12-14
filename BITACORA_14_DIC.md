# Bitácora — 14 de diciembre de 2026

Hoy me dediqué a cerrar la prueba de destilación ReID y a dejar todo el avance dentro de `Amta`.

## Lo que hice

- Revisé la corrida que había quedado a medias después del reinicio. El cache de datos ya estaba listo (`2708` recortes, embeddings `(2708, 384)` de DINOv2-small) y el baseline ya estaba medido, así que no repetí esa parte.
- Arreglé el script de prueba para que fuera más robusto: separé mejor los pares positivos (mismo track, separados entre 4 y 90 frames), agregué IC95 por bootstrap, guardé el mejor `state.pt` en caliente durante el entrenamiento y añadí `--solo-eval` para no volver a entrenar cuando solo quiero recalcular métricas.
- Probé una sonda rápida con proyección cerrada (ridge) antes de seguir lanzando épocas largas. Esto me sirvió para decidir el camino:
  - split `unseen` (cámara nueva en validación): MobileNetV3-Small 0,5233, MobileNetV3-Large 0,4178, ResNet50 0,1824.
  - split `in_domain` (mezcla 80/20 de los 4 videos): MobileNetV3-Small 0,7619 sin entrenar.
  Con eso confirmé que subir el backbone empeoraba la generalización; el problema no era capacidad, era el cambio de cámara.
- Con esa pista armé una variante mejorada sobre MobileNetV3-Small: inicialización ridge de la cabeza, pérdida coseno + pérdida por identidad (misma/distinta), `ColorJitter`, flip horizontal y exportación TorchScript con validación de recarga.
- Integré el avance en `Amta`: copié y adapté el script a `amta/reid/prueba_coseno_reid.py`, actualicé `README.md`, `BITACORA.md`, dejé la bitácora detallada en `BITACORA_REID_COSENO.md` y generé el espacio para resultados en `resultados_reid_coseno.json`.
- Corrí los tests de `Amta` con el entorno de `uv`: **39 passed**.

## Resultados que saqué hoy

### Referencia inicial

| Modelo | Coseno val | Separación pos−neg | Acc@0,50 | Latencia |
|---|---:|---:|---:|---:|
| Maestro DINOv2-small | 1,0000 | 0,2977 | 0,8525 | — |
| Alumno original | 0,5922 | 0,0000 | 0,3750 | 12,23 ms/recorte |

El alumno original tenía separación 0 porque confundía positivos y negativos casi al mismo nivel.

### Corrida final (split `in_domain`, 4 videos, 2708 recortes, umbral fijo 0,50)

| Modelo | Coseno val | Sep. pos−neg | TPR@0,50 | TNR@0,50 | Acc@0,50 | Latencia |
|---|---:|---:|---:|---:|---:|---:|
| Maestro DINOv2-small | 1,0000 | 0,2618 | 0,8217 | 0,8561 | 0,8294 | — |
| Baseline | 0,5359 | 0,0000 | — | — | 0,7770 | 13,50 ms (12,71 ms/lote) |
| Mejorado (20 épocas) | **0,8164** | **0,3260** | 0,9543 | 0,6061 | **0,8767** | 16,23 ms (15,01 ms/lote) |

La variante mejorada terminó en la época 20 con `val_cos=0,8163` durante entrenamiento y en la evaluación final quedó en `coseno_val=0,8164`. La separación subió a `0,3260` y la accuracy a `0,8767` con umbral fijo en `0,50` (IC95 coseno `[0,8096, 0,8243]`, IC95 accuracy `[0,8480, 0,9037]`). Frente al maestro, la razón de coseno quedó en `0,8164`, la de separación en `1,2452` y la de accuracy en `1,0570`.

## Problemas que encontré

- El entorno del host tenía versiones más nuevas que rompían pruebas del repo de origen; por eso la primera comparación la hice con las versiones del Dockerfile.
- La corrida larga se cortó antes por el reinicio del runtime; lo solucioné dejando guardado el `state.pt` en cada mejora.
- Al exportar el modelo optimizado con torch 2.15, el `.pt` no se pudo recargar (`required keyword attribute 'value' is undefined`). Dejé el estado entrenado y cambié la evaluación para poder reconstruir desde `state_dict` cuando el TorchScript no carga.

## Lo que queda pendiente

- Repetir la variante mejorada con `--split unseen` para medir bien la generalización a cámara nueva.
- Hacer commit/push de los cambios en `Amta` (sin subir `.npz`, `.pt` ni logs).
- Volver a cerrar la tabla de `resultados_reid_coseno.json` con la evaluación completa ya incorporada al script.
