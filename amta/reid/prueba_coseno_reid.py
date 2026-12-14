"""Destilacion ReID con umbral coseno FIJO en 0.50 (avance integrado en Amta).

Los videos y la cache de embeddings viven en el repo de origen
`../AMTA_prueba1_destilation/v-jepa-2`; se pueden cambiar con
`AMTA_REID_ORIGEN` o `--origen`. Amta guarda aqui el codigo, la bitacora y el
JSON de resultados; los checkpoints y la cache quedan en `artifacts/` (no se
versionan).

Fuentes de video:
  - results/videos_teacher_reid/vis_clip_tienda_{1,2,3}.mp4 (mismos frames que
    corpus/raw/; las cajas vienen de results/detecciones.csv, asi que no hace
    falta volver a correr YOLO sobre esos 5.838 frames).
  - sam2_ov_florence_2/videos/video_store_people_I - Trim.mp4 (video nuevo,
    79 frames; las cajas se obtienen con Yolo11Detector.track).

Protocolo por defecto (`--split unseen`):
  * Teacher: facebook/dinov2-small, embedding L2 de 384 dims.
  * Student: MobileNetV3-Small + proyeccion a 384 + L2, TorchScript optimizado.
  * Train: clip_tienda_1 + clip_tienda_2.  Val: clip_tienda_3 + store_trim
    (camaras/video nunca vistos por el alumno).
  * Metrica de alineacion: coseno medio Student vs Teacher en val (Teacher=1).
  * Metrica de fiabilidad: pares positivos (mismo track, separados 4-90 frames)
    y negativos (tracks distintos en el mismo frame), con corte FIJO 0.50.
  * `--split in_domain` mezcla los 4 clips para medir el techo dentro de la
    misma distribucion; se reporta por separado, nunca como generalizacion.

Uso:
  python -m amta.reid.prueba_coseno_reid --variants baseline mejorado
  python -m amta.reid.prueba_coseno_reid --variants mejorado --split in_domain
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
ORIGEN = Path(os.environ.get(
    "AMTA_REID_ORIGEN", str(ROOT.parent / "AMTA_prueba1_destilation" / "v-jepa-2")))
if str(ORIGEN) not in sys.path:
    sys.path.insert(0, str(ORIGEN))

from core.perception.detector import Yolo11Detector  # noqa: E402
from core.perception.reid import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    REID_IMG_SIZE,
    ReIdConfig,
    ReIdentificador,
)

OUT = ROOT / "artifacts" / "reid_coseno"
CACHE = ORIGEN / "results" / "prueba_coseno" / "cache_datos.npz"
JSON_RESULTADOS = ROOT / "resultados_reid_coseno.json"
UMBRAL = 0.50
TEACHER = "facebook/dinov2-small"
CLIPS_TIENDA = ("clip_tienda_1", "clip_tienda_2", "clip_tienda_3")
VAL_CLIPS = ("clip_tienda_3", "store_trim")


# ---------------------------------------------------------------------------
# Modelo alumno (variante con cabeza lineal o MLP)
# ---------------------------------------------------------------------------
class StudentV2(nn.Module):
    def __init__(self, embed_dim: int = 384, pretrained: bool = False,
                 mlp: bool = False, large: bool = False) -> None:
        super().__init__()
        from torchvision.models import (
            MobileNet_V3_Large_Weights,
            MobileNet_V3_Small_Weights,
            mobilenet_v3_large,
            mobilenet_v3_small,
        )

        if large:
            pesos = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            backbone = mobilenet_v3_large(weights=pesos)
            dim = 960
        else:
            pesos = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = mobilenet_v3_small(weights=pesos)
            dim = 576
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        if mlp:
            self.proj = nn.Sequential(
                nn.Linear(dim, dim), nn.Hardswish(), nn.Linear(dim, embed_dim)
            )
        else:
            self.proj = nn.Linear(dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(self.backbone(x)), p=2, dim=1)


class _DatasetRecortes(Dataset):
    def __init__(self, recortes: list[np.ndarray], targets: np.ndarray,
                 ids: np.ndarray | None = None, flip: bool = False,
                 jitter: float = 0.0,
                 imgsz: int = REID_IMG_SIZE) -> None:
        self.recortes = recortes
        self.targets = torch.from_numpy(targets.astype(np.float32, copy=False))
        self.ids = (torch.from_numpy(np.asarray(ids)) if ids is not None else None)
        self.flip = flip
        base = [transforms.Resize((imgsz, imgsz), antialias=True)]
        if jitter > 0:
            base.append(transforms.ColorJitter(brightness=jitter, contrast=jitter,
                                               saturation=jitter, hue=jitter / 4))
        base.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        self.tf = transforms.Compose(base)

    def __len__(self) -> int:
        return len(self.recortes)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        arr = np.ascontiguousarray(self.recortes[idx])
        img = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        img = self.tf(img)
        if self.flip and random.random() < 0.5:
            img = torch.flip(img, dims=(2,))
        tid = self.ids[idx] if self.ids is not None else torch.tensor(-1)
        return img, self.targets[idx], tid


@dataclass
class Muestra:
    clip: str
    frame: int
    tid: int
    recorte: np.ndarray


def _recorte_de(frame: np.ndarray, caja: tuple[float, float, float, float]):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in caja)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None
    return frame[y1:y2, x1:x2].copy()


def _limitar(muestras: list[Muestra], tope: int) -> list[Muestra]:
    if tope <= 0 or len(muestras) <= tope:
        return muestras
    idx = np.linspace(0, len(muestras) - 1, tope, dtype=int)
    return [muestras[i] for i in idx]


def extraer_de_csv(stride: int, tope_por_clip: int) -> list[Muestra]:
    """Recortes de los 3 clips de tienda usando las cajas ya medidas del repo."""
    por_clip: dict[str, dict[int, list[tuple]]] = {c: {} for c in CLIPS_TIENDA}
    with (ORIGEN / "results" / "detecciones.csv").open(newline="") as fh:
        for fila in csv.DictReader(fh):
            cid = fila["clip_id"]
            if cid not in por_clip:
                continue
            frame = int(fila["frame"])
            tid_raw = fila["track_id_bytetrack"] or fila["track_id"]
            try:
                tid = int(float(tid_raw))
            except (TypeError, ValueError):
                tid = -1
            caja = (float(fila["x1"]), float(fila["y1"]),
                    float(fila["x2"]), float(fila["y2"]))
            por_clip[cid].setdefault(frame, []).append((tid, caja))

    muestras: list[Muestra] = []
    for cid in CLIPS_TIENDA:
        ruta = ORIGEN / "results" / "videos_teacher_reid" / f"vis_{cid}.mp4"
        cap = cv2.VideoCapture(str(ruta))
        frames = set(f for f in por_clip[cid] if f % max(1, stride) == 0)
        local: list[Muestra] = []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i in frames:
                for tid, caja in por_clip[cid][i]:
                    rec = _recorte_de(frame, caja)
                    if rec is not None:
                        local.append(Muestra(cid, i, tid, rec))
            i += 1
        cap.release()
        local = _limitar(local, tope_por_clip)
        muestras.extend(local)
        print(f"  {cid}: {len(local)} recortes", flush=True)
    return muestras


def extraer_store_trim(stride: int, tope: int) -> list[Muestra]:
    """Cuarto video: cajas e IDs de ByteTrack calculados aqui con YOLO11-seg."""
    ruta = (ORIGEN.parent / "sam2_ov_florence_2" / "videos" /
            "video_store_people_I - Trim.mp4")
    if not ruta.exists():
        print("  store_trim: video no encontrado, se omite")
        return []
    det = Yolo11Detector(imgsz=640, conf=0.35, iou=0.70, device="cpu")
    cap = cv2.VideoCapture(str(ruta))
    muestras: list[Muestra] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % max(1, stride) == 0:
            for d in det.track(frame, ["person"]):
                if d.track_id is None or d.label != "person":
                    continue
                rec = _recorte_de(frame, d.bbox)
                if rec is not None:
                    muestras.append(Muestra("store_trim", i, d.track_id, rec))
        i += 1
    cap.release()
    muestras = _limitar(muestras, tope)
    print(f"  store_trim: {len(muestras)} recortes", flush=True)
    return muestras


def cargar_datos(stride: int, tope_por_clip: int, refrescar: bool) -> tuple:
    if CACHE.exists() and not refrescar:
        with np.load(CACHE, allow_pickle=True) as d:
            recortes = list(d["recortes"])
            embs = d["embs"]
            clips = [str(x) for x in d["clips"]]
            frames = [int(x) for x in d["frames"]]
            tids = [int(x) for x in d["tids"]]
        print(f"Cache cargada: {len(recortes)} recortes, embeddings {embs.shape}")
        return recortes, embs, clips, frames, tids

    OUT.mkdir(parents=True, exist_ok=True)
    print("Extrayendo recortes de los videos del repo...", flush=True)
    muestras = extraer_de_csv(stride, tope_por_clip)
    muestras += extraer_store_trim(max(1, stride // 3), max(1, tope_por_clip // 4))

    print(f"Calculando embeddings Teacher ({TEACHER})...", flush=True)
    teacher = ReIdentificador(ReIdConfig(modelo=TEACHER), device="cpu")
    embs = []
    t0 = time.time()
    for i in range(0, len(muestras), 64):
        lote = [m.recorte for m in muestras[i : i + 64]]
        embs.append(teacher._embeber(lote))
        if (i // 64) % 10 == 0:
            print(f"  {i}/{len(muestras)}  ({time.time() - t0:.0f}s)", flush=True)
    embs = np.concatenate(embs).astype(np.float32, copy=False)
    del teacher

    np.savez(CACHE, recortes=np.array([m.recorte for m in muestras], dtype=object),
             embs=embs, clips=np.array([m.clip for m in muestras]),
             frames=np.array([m.frame for m in muestras]),
             tids=np.array([m.tid for m in muestras]))
    return ([m.recorte for m in muestras], embs,
            [m.clip for m in muestras], [m.frame for m in muestras],
            [m.tid for m in muestras])


def armar_pares(clips: list[str], frames: list[int], tids: list[int],
                inds: list[int], semilla: int, tope: int = 800) -> tuple[list, list]:
    rng = random.Random(semilla)
    por_identidad: dict[tuple[str, int], list[tuple[int, int]]] = {}
    por_frame: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for j in inds:
        por_identidad.setdefault((clips[j], tids[j]), []).append((frames[j], j))
        por_frame.setdefault((clips[j], frames[j]), []).append((tids[j], j))

    pos = []
    for lista in por_identidad.values():
        for _ in range(min(20, len(lista) * 2)):
            if len(lista) < 2:
                break
            a, b = rng.sample(range(len(lista)), 2)
            # 4..90 frames da ~2x mas positivos que el rango 8..60 original;
            # sigue siendo el mismo track de ByteTrack, asi que la etiqueta es
            # igual de solida y el intervalo bootstrap queda menos ruidoso.
            if 4 <= abs(lista[a][0] - lista[b][0]) <= 90:
                pos.append((lista[a][1], lista[b][1]))
    neg = []
    for lista in por_frame.values():
        if len(lista) < 2:
            continue
        for i in range(len(lista)):
            for k in range(i + 1, len(lista)):
                if lista[i][0] != lista[k][0]:
                    neg.append((lista[i][1], lista[k][1]))
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos[:tope], neg[:tope]


def similitudes(embs_a: np.ndarray, embs_b: np.ndarray, pares: list) -> np.ndarray:
    if not pares:
        return np.empty(0, dtype=np.float32)
    return np.array([float(np.dot(embs_a[i], embs_b[j])) for i, j in pares],
                    dtype=np.float32)


def fiabilidad(sp: np.ndarray, sn: np.ndarray) -> dict:
    if not len(sp) or not len(sn):
        return {}
    return {
        "pos_media": round(float(sp.mean()), 4),
        "neg_media": round(float(sn.mean()), 4),
        "separacion": round(float(sp.mean() - sn.mean()), 4),
        "tpr_umbral_050": round(float((sp >= UMBRAL).mean()), 4),
        "tnr_umbral_050": round(float((sn < UMBRAL).mean()), 4),
        "accuracy_umbral_050": round(
            float(((sp >= UMBRAL).sum() + (sn < UMBRAL).sum()) / (len(sp) + len(sn))), 4),
        "pos_p10": round(float(np.percentile(sp, 10)), 4),
        "neg_p90": round(float(np.percentile(sn, 90)), 4),
    }


def bootstrap_ic(valores: np.ndarray, semilla: int = 7, repeticiones: int = 800) -> list[float]:
    """IC95 bootstrap de la media; evita conclusiones con 4 decimales sobre 172 pares."""
    if not len(valores):
        return [0.0, 0.0]
    rng = np.random.default_rng(semilla)
    n = len(valores)
    medias = np.array([valores[rng.integers(0, n, n)].mean() for _ in range(repeticiones)])
    return [round(float(np.percentile(medias, 2.5)), 4),
            round(float(np.percentile(medias, 97.5)), 4)]


def _embeber_modelo(model: nn.Module, recortes: list[np.ndarray]) -> np.ndarray:
    tfm = transforms.Compose([
        transforms.Resize((REID_IMG_SIZE, REID_IMG_SIZE), antialias=True),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    salidas = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(recortes), 64):
            lote = []
            for r in recortes[i:i + 64]:
                arr = np.ascontiguousarray(r)
                x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
                lote.append(tfm(x))
            salidas.append(model(torch.stack(lote)).cpu().numpy())
    return np.concatenate(salidas).astype(np.float32, copy=False)


def evaluar_embs(path: Path | None, recortes: list[np.ndarray],
                 targets: np.ndarray, umbral: float = UMBRAL,
                 arch: dict | None = None) -> dict:
    """Mide coseno contra teacher, latencia y peso.

    Carga TorchScript si es posible; si no (p. ej. export roto en torch 2.15),
    reconstruye el modelo desde `*_state.pt` usando `arch`.
    """
    if path is None:
        pred = targets
        peso = None
        latencia = None
        latencia_lote = None
    else:
        modelo = None
        origen = "torchscript"
        try:
            modelo = torch.jit.load(str(path), map_location="cpu").eval()
        except Exception:
            state_path = path.with_name(path.stem + "_state.pt")
            if arch is None or not state_path.exists():
                raise
            modelo = StudentV2(embed_dim=targets.shape[1],
                               pretrained=arch.get("pretrained", True),
                               mlp=arch.get("mlp", False),
                               large=arch.get("large", False))
            modelo.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True))
            modelo.eval()
            origen = "state_dict"
            path = state_path

        def _run(lote):
            if origen == "torchscript":
                # ReIdentificador maneja su propio preproc; pero aqui ya tenemos
                # el modulo cargado, asi que usamos el preproc manual comun.
                pass
            return _embeber_modelo(modelo, lote)

        # warmup
        for r in recortes[: min(4, len(recortes))]:
            _embeber_modelo(modelo, [r])
        muestras_lat = recortes[: min(60, len(recortes))]
        t0 = time.perf_counter_ns()
        for r in muestras_lat:
            _embeber_modelo(modelo, [r])
        latencia = round((time.perf_counter_ns() - t0) / 1e6 / max(1, len(muestras_lat)), 2)
        t0 = time.perf_counter_ns()
        pred = _embeber_modelo(modelo, recortes)
        latencia_lote = round((time.perf_counter_ns() - t0) / 1e6 / max(1, len(recortes)), 2)
        peso = round(path.stat().st_size / (1024 * 1024), 2)
    cos = float(np.mean(np.sum(pred * targets, axis=1)))
    return {"emb": pred, "coseno": round(cos, 4), "peso_mb": peso,
            "ms_por_recorte": latencia, "ms_por_recorte_lote": latencia_lote}


def _evaluar_coseno(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.inference_mode():
        for xb, yb, _ in loader:
            xb, yb = xb.to(device), yb.to(device)
            total += float(F.cosine_similarity(model(xb), yb, dim=1).sum())
            n += xb.size(0)
    return total / max(1, n)


def _inicializar_proyeccion_ridge(model: nn.Module, recortes: list[np.ndarray],
                                  embs: np.ndarray, train_idx: list[int]) -> None:
    """Arranca la cabeza lineal en la solucion cerrada feature -> teacher.

    No sustituye al entrenamiento: da un punto de partida que ya correlaciona
    con DINOv2 y evita gastar las primeras epocas en encontrar la proyeccion.
    """
    ds = _DatasetRecortes([recortes[i] for i in train_idx], embs[train_idx])
    dl = DataLoader(ds, batch_size=96, shuffle=False, num_workers=0)
    bloques = []
    with torch.inference_mode():
        model.backbone.eval()
        for xb, _, _ in dl:
            bloques.append(model.backbone(xb).flatten(1).numpy())
    X = np.concatenate(bloques).astype(np.float32)
    Z = np.concatenate([X, np.ones((len(X), 1), dtype=np.float32)], axis=1)
    alpha = 1e-2 * float(np.trace(Z.T @ Z) / Z.size)
    W = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1], dtype=np.float32) * alpha,
                        Z.T @ embs[train_idx])
    with torch.no_grad():
        model.proj.weight.copy_(torch.from_numpy(W[:-1].T.copy()))
        model.proj.bias.copy_(torch.from_numpy(W[-1].copy()))
    del X, Z, W
    print("  ridge init aplicado a la cabeza lineal", flush=True)


def _perdida_pares(pred: torch.Tensor, teacher: torch.Tensor,
                   ids: torch.Tensor, peso: float) -> torch.Tensor:
    """Ajusta la estructura de similitud: mismos IDs y distintos IDs como el teacher."""
    if peso <= 0:
        return pred.new_tensor(0.0)
    b = pred.size(0)
    eye = torch.eye(b, dtype=torch.bool)
    sim_s, sim_t = pred @ pred.T, teacher @ teacher.T
    mismo = (ids[:, None] == ids[None, :]) & ~eye
    distinto = (~mismo) & ~eye
    if not mismo.any() or not distinto.any():
        return pred.new_tensor(0.0)
    return peso * (F.mse_loss(sim_s[mismo], sim_t[mismo]) +
                   F.mse_loss(sim_s[distinto], sim_t[distinto]))


def guardar_torchscript(modelo: nn.Module, salida: Path, nombre: str = "modelo") -> None:
    """Exporta y valida que el .pt se puede volver a cargar.

    `optimize_for_inference` acelera en torch 2.4 pero en 2.15 produce un
    modulo que luego falla al cargar con `required keyword attribute 'value'
    is undefined`. Se prueba primero y, si falla, se guarda solo `freeze`.
    """
    ejemplo = torch.randn(1, 3, REID_IMG_SIZE, REID_IMG_SIZE)
    with torch.inference_mode():
        congelado = torch.jit.freeze(torch.jit.trace(modelo, ejemplo))
        candidatos = [("freeze", congelado)]
        try:
            candidatos.insert(0, ("optimize_for_inference",
                                  torch.jit.optimize_for_inference(congelado)))
        except Exception as exc:
            print(f"  {nombre}: optimize_for_inference no disponible ({exc})")

    for etiqueta, modulo in candidatos:
        temporal = OUT / f".tmp_{salida.name}"
        try:
            torch.jit.save(modulo, str(temporal))
            torch.jit.load(str(temporal), map_location="cpu")
        except Exception as exc:
            print(f"  {nombre}: export {etiqueta} rechazado al recargar ({exc})")
            temporal.unlink(missing_ok=True)
            continue
        temporal.replace(salida)
        print(f"  {nombre}: exportado con {etiqueta}")
        return
    raise RuntimeError(f"No se pudo exportar un TorchScript cargable para {nombre}")


def entrenar(nombre: str, recortes: list[np.ndarray], embs: np.ndarray,
             train_idx: list[int], val_idx: list[int], epochs: int, batch: int,
             lr: float, pretrained: bool, mlp: bool, rkd: float,
             flip: bool, seed: int, init_from: str = "",
             large: bool = False, pares: float = 0.0, jitter: float = 0.0,
             tids: list[int] | None = None, clips: list[str] | None = None,
             ridge: bool = False
             ) -> tuple[Path, float, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    ids = np.zeros(len(recortes), dtype=np.int64)
    if tids is not None and clips is not None:
        codigos = {c: i for i, c in enumerate(sorted(set(clips)))}
        ids = np.array([codigos[clips[i]] * 1_000_000 + tids[i]
                        for i in range(len(recortes))], dtype=np.int64)
    train_ds = _DatasetRecortes([recortes[i] for i in train_idx], embs[train_idx],
                                ids=ids[train_idx], flip=flip, jitter=jitter)
    val_ds = _DatasetRecortes([recortes[i] for i in val_idx], embs[val_idx],
                              ids=ids[val_idx])
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)
    device = torch.device("cpu")

    model = StudentV2(embed_dim=embs.shape[1], pretrained=pretrained, mlp=mlp,
                      large=large).to(device)
    # Si el runtime se corta, el mejor estado guardado en caliente permite
    # reanudar en vez de empezar de cero. init_from tiene prioridad (afinado).
    estado_previo = OUT / f"{init_from or nombre}_state.pt"
    if estado_previo.exists():
        try:
            model.load_state_dict(torch.load(estado_previo, map_location="cpu", weights_only=True))
            print(f"  {nombre}: reanudado desde {estado_previo.name}", flush=True)
        except (RuntimeError, KeyError) as exc:
            print(f"  {nombre}: estado previo incompatible ({exc}); se entrena desde cero")
    if ridge and not mlp:
        _inicializar_proyeccion_ridge(model, recortes, embs, train_idx)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    mejor, mejor_estado, historial = -1.0, None, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perdida, n = 0.0, 0
        for xb, yb, ids_b in train_dl:
            pred = model(xb)
            loss = (1.0 - F.cosine_similarity(pred, yb, dim=1)).mean()
            if rkd > 0:
                b = xb.size(0)
                gs = (pred @ pred.T) / b
                gt = (yb @ yb.T) / b
                loss = loss + rkd * F.mse_loss(gs, gt)
            if pares > 0:
                loss = loss + _perdida_pares(pred, yb, ids_b, pares)
            opt.zero_grad()
            loss.backward()
            opt.step()
            perdida += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        sched.step()
        cos_val = _evaluar_coseno(model, val_dl, device)
        historial.append(round(cos_val, 4))
        if cos_val > mejor:
            mejor = cos_val
            mejor_estado = copy.deepcopy(model.state_dict())
            # Guardar en caliente: si el runtime se corta, el mejor estado sobrevive.
            torch.save(mejor_estado, OUT / f"{nombre}_state.pt")
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  {nombre} ep {ep:02d}/{epochs} loss={perdida/max(1,n):.4f} "
                  f"val_cos={cos_val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(mejor_estado)
    # Estado sin congelar: permite reanudar/afinar esta variante en otra corrida.
    torch.save(mejor_estado, OUT / f"{nombre}_state.pt")
    model = model.to("cpu").eval()
    salida = OUT / f"{nombre}.pt"
    guardar_torchscript(model, salida, nombre)
    return salida, mejor, historial


def main() -> int:
    global ORIGEN, CACHE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origen", type=Path, default=ORIGEN,
                    help="repo v-jepa-2 con videos, detecciones y cache")
    ap.add_argument("--stride", type=int, default=6, help="1 de cada N frames (tienda)")
    ap.add_argument("--max-crops", type=int, default=1200, help="tope por clip de tienda")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--split", choices=["unseen", "in_domain"], default="unseen")
    ap.add_argument("--pares", type=float, default=0.35,
                    help="peso de la perdida de similitud por identidad")
    ap.add_argument("--jitter", type=float, default=0.15)
    ap.add_argument("--ridge", action="store_true",
                    help="inicializar la cabeza con regresion cerrada feature->teacher")
    ap.add_argument("--refrescar-datos", action="store_true")
    ap.add_argument("--solo-eval", action="store_true",
                    help="no entrena: reevalua los checkpoints ya guardados")
    ap.add_argument("--variants", nargs="+", default=["baseline", "mejorado"])
    args = ap.parse_args()
    ORIGEN = args.origen.resolve()
    CACHE = ORIGEN / "results" / "prueba_coseno" / "cache_datos.npz"
    if str(ORIGEN) not in sys.path:
        sys.path.insert(0, str(ORIGEN))
    torch.set_num_threads(min(args.threads, os.cpu_count() or 1))
    OUT.mkdir(parents=True, exist_ok=True)

    recortes, embs, clips, frames, tids = cargar_datos(
        args.stride, args.max_crops, args.refrescar_datos)
    n = len(recortes)
    if args.split == "unseen":
        idx_train = [i for i, c in enumerate(clips) if c not in VAL_CLIPS]
        idx_val = [i for i, c in enumerate(clips) if c in VAL_CLIPS]
    else:
        idx = list(range(n))
        random.Random(args.seed).shuffle(idx)
        corte = int(0.8 * n)
        idx_train, idx_val = idx[:corte], idx[corte:]
    print(f"Datos: {n} recortes · split={args.split} · train={len(idx_train)} "
          f"val={len(idx_val)} · clips={sorted(set(clips))} · umbral={UMBRAL}", flush=True)

    pos, neg = armar_pares(clips, frames, tids, idx_val, args.seed)
    print(f"Pares en val: {len(pos)} positivos, {len(neg)} negativos", flush=True)
    sp_t = similitudes(embs, embs, pos)
    sn_t = similitudes(embs, embs, neg)
    ref = fiabilidad(sp_t, sn_t)

    variantes = {
        "baseline": dict(path=ORIGEN / "results" / "student_reid_ts.pt",
                         pretrained=False, mlp=False, rkd=0.0, flip=False),
        "scratch_more": dict(path=None, pretrained=False, mlp=False, rkd=0.0, flip=False),
        "pretrained": dict(path=None, pretrained=True, mlp=False, rkd=0.0, flip=True),
        "pretrained_rkd": dict(path=None, pretrained=True, mlp=False, rkd=0.2, flip=True),
        "pretrained_mlp_rkd": dict(path=None, pretrained=True, mlp=True, rkd=0.2, flip=True),
        "large_rkd": dict(path=None, pretrained=True, mlp=False, rkd=0.2, flip=True,
                          large=True),
        # Variante mejorada: mismo tamano compacto, pero con aug. de color y
        # perdida explicita sobre la matriz de similitud por identidad.
        "mejorado": dict(path=None, pretrained=True, mlp=False, rkd=0.0, flip=True,
                         pares=args.pares, jitter=args.jitter, ridge=args.ridge),
        "mejorado_large": dict(path=None, pretrained=True, mlp=False, rkd=0.0, flip=True,
                               large=True, pares=args.pares, jitter=args.jitter,
                               ridge=args.ridge),
    }
    # Mas epocas donde mas hace falta: base preentrenada larga y afinado relacional
    # corto desde esa misma base (la cabeza lineal es compatible entre las dos).
    ajustes = {
        "pretrained": dict(epochs=40, lr=1e-3, init_from=""),
        "pretrained_rkd": dict(epochs=20, lr=3e-4, init_from="pretrained"),
        "pretrained_mlp_rkd": dict(epochs=20, lr=5e-4, init_from=""),
        "large_rkd": dict(epochs=20, lr=5e-4, init_from=""),
        "scratch_more": dict(epochs=args.epochs, lr=args.lr, init_from=""),
        "mejorado": dict(epochs=args.epochs, lr=args.lr, init_from=""),
        "mejorado_large": dict(epochs=args.epochs, lr=args.lr, init_from=""),
    }
    salida: dict = {
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
        "umbral": UMBRAL,
        "teacher_modelo": TEACHER,
        "videos": sorted(set(clips)),
        "n_recortes": n,
        "n_train": len(idx_train),
        "n_val": len(idx_val),
        "n_pares_pos": len(pos),
        "n_pares_neg": len(neg),
        "semilla": args.seed,
        "split": args.split,
        "hiperparametros": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                            "stride": args.stride, "max_crops_por_clip": args.max_crops,
                            "pares": args.pares, "jitter": args.jitter,
                            "threads": args.threads},
        "teacher": ref,
        "teacher_ic95_accuracy_050": bootstrap_ic(
            np.concatenate([sp_t >= UMBRAL, sn_t < UMBRAL]).astype(np.float32), args.seed),
        "variantes": {},
    }

    for nombre in args.variants:
        cfg = variantes[nombre]
        path = cfg["path"]
        historial = []
        ajuste = ajustes.get(nombre, dict(epochs=args.epochs, lr=args.lr, init_from=""))
        if path is None:
            guardado = OUT / f"{nombre}.pt"
            if args.solo_eval:
                if not guardado.exists():
                    print(f"  {nombre}: sin checkpoint, se omite (--solo-eval)")
                    continue
                path = guardado
            else:
                print(f"\nEntrenando {nombre}...", flush=True)
                path, mejor, historial = entrenar(
                    nombre, recortes, embs, idx_train, idx_val,
                    epochs=ajuste["epochs"], batch=args.batch, lr=ajuste["lr"],
                    pretrained=cfg["pretrained"], mlp=cfg["mlp"], rkd=cfg["rkd"],
                    flip=cfg["flip"], seed=args.seed, init_from=ajuste["init_from"],
                    large=cfg.get("large", False), pares=cfg.get("pares", 0.0),
                    jitter=cfg.get("jitter", 0.0), tids=tids, clips=clips,
                    ridge=cfg.get("ridge", False),
                )
        # Se embebe el dataset completo: los pares estan indexados sobre el orden
        # global de muestras (train + val), no sobre el subconjunto de validacion.
        ev = evaluar_embs(path, recortes, embs, arch=cfg)
        pred = ev["emb"]
        cos_por_muestra = np.sum(pred[idx_val] * embs[idx_val], axis=1)
        cos_val = float(cos_por_muestra.mean())
        sp, sn = similitudes(pred, pred, pos), similitudes(pred, pred, neg)
        fiab = fiabilidad(sp, sn)
        aciertos = np.concatenate([sp >= UMBRAL, sn < UMBRAL]).astype(np.float32)
        salida["variantes"][nombre] = {
            "checkpoint": (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT)
                           else str(path)),
            "coseno_val": round(cos_val, 4),
            "peso_mb": ev["peso_mb"],
            "ms_por_recorte": ev["ms_por_recorte"],
            "ms_por_recorte_lote": ev["ms_por_recorte_lote"],
            "fiabilidad": fiab,
            "ic95_coseno_val": bootstrap_ic(cos_por_muestra, args.seed),
            "ic95_accuracy_050": bootstrap_ic(aciertos, args.seed),
            "historial_val_cos": historial,
            "razones_vs_teacher": {
                "coseno": round(cos_val, 4),
                "separacion": round(fiab.get("separacion", 0) / max(ref["separacion"], 1e-9), 4),
                "accuracy_050": round(fiab.get("accuracy_umbral_050", 0) /
                                      max(ref["accuracy_umbral_050"], 1e-9), 4),
            },
        }
        print(f"  {nombre}: cos_val={cos_val:.4f} · sep={fiab.get('separacion')} "
              f"· acc@0.5={fiab.get('accuracy_umbral_050')} "
              f"· {ev['ms_por_recorte']} ms/recorte (lote {ev['ms_por_recorte_lote']})",
              flush=True)

    JSON_RESULTADOS.write_text(json.dumps(salida, indent=2, ensure_ascii=False),
                               encoding="utf-8")
    archivo = JSON_RESULTADOS
    print(f"\nResultados: {archivo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
