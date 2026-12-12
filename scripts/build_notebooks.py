import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def notebook(cells):
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in source.strip("\n").split("\n")],
            }
            for source in cells
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP = """
%matplotlib inline
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import Image as NotebookImage
from IPython.display import display

from amta.config import ARTIFACTS, configure_threads, device, env_int, seed_everything
from amta.data import LandmarksDataset, load_wflw, make_loader, train_val_split
from amta.metrics import bootstrap_ci, nme_pck, pck_curve, per_landmark_nme, per_sample_nme, region_nme
from amta.models import LandmarkModel
from amta.train import count_parameters, evaluate, fit, initialize_head, load_checkpoint, predict, save_checkpoint
from amta.viz import plot_history, plot_predictions, plot_values

SEED = env_int("AMTA_SEED", 42)
SIZE = env_int("AMTA_SIZE", 96)
BATCH = env_int("AMTA_BATCH", 64)
WORKERS = env_int("AMTA_WORKERS", 2)
seed_everything(SEED)
configure_threads()
DEVICE = device()
print("dispositivo", DEVICE, "tamano", SIZE, "hilos", torch.get_num_threads())
"""


def load_cell(name, train_limit, test_limit):
    return f"""
OUT = ARTIFACTS / "{name}"
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_LIMIT = env_int("AMTA_TRAIN_LIMIT", {train_limit})
TEST_LIMIT = env_int("AMTA_TEST_LIMIT", {test_limit})
frame = load_wflw("train", limit=TRAIN_LIMIT)
train, val = train_val_split(frame, val_fraction=0.15, seed=SEED)
test = load_wflw("test", limit=TEST_LIMIT)
train_loader = make_loader(LandmarksDataset(train, SIZE, augment=True), BATCH, shuffle=True, num_workers=WORKERS)
val_loader = make_loader(LandmarksDataset(val, SIZE), BATCH, num_workers=WORKERS)
test_loader = make_loader(LandmarksDataset(test, SIZE), BATCH, num_workers=WORKERS)
print("train", len(train), "val", len(val), "test", len(test))
"""


def save_results(name, results, history=None):
    history_cell = ""
    if history is not None:
        history_cell = f'{history}.to_csv(OUT / "history.csv", index=False)\n'
    return f"""
{history_cell}(OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
display(pd.DataFrame([results]))
"""


NOTEBOOKS = {}

NOTEBOOKS["prueba_01_linea_base.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba1", 2000, 400),
        """
EPOCHS = env_int("AMTA_EPOCHS", 4)
model = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(model, train)
print("parametros", count_parameters(model))
print("nme inicial", evaluate(model, val_loader, SIZE, DEVICE))
history = fit(model, train_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=5)
val_metrics = evaluate(model, val_loader, SIZE, DEVICE)
test_metrics = evaluate(model, test_loader, SIZE, DEVICE)
predictions, targets = predict(model, test_loader, DEVICE)
errors = per_sample_nme(predictions, targets, SIZE)
low, high = bootstrap_ci(errors)
results = {
    "experimento": "linea base supervisada",
    "modelo": "mobilenet_v3_small",
    "size": SIZE,
    "epochs": EPOCHS,
    "train": len(train),
    "test": len(test),
    "val_nme": val_metrics["nme"],
    "val_pck": val_metrics["pck"],
    "test_nme": test_metrics["nme"],
    "test_pck": test_metrics["pck"],
    "nme_ic95": [low, high],
}
print(results)
save_checkpoint(OUT / "model.pt", model, {"size": SIZE, "backbone": "mobilenet_v3_small", "results": results})
plot_history(history, "Prueba 1: linea base supervisada", OUT / "history.png")
plot_predictions(model, test, SIZE, DEVICE, OUT / "predicciones.png", n=8)
""",
        save_results("prueba1", "results", "history"),
    ]
)

NOTEBOOKS["prueba_02_destilacion.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba2", 1000, 300),
        """
EPOCHS = env_int("AMTA_EPOCHS", 2)
teacher = LandmarkModel("resnet50", pretrained=True).to(DEVICE)
for parameter in teacher.features.parameters():
    parameter.requires_grad = False
initialize_head(teacher, train)
print("parametros entrenables del profesor", count_parameters(teacher))
teacher_history = fit(teacher, train_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
teacher_metrics = evaluate(teacher, test_loader, SIZE, DEVICE)
print("profesor", teacher_metrics)
""",
        """
scratch = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(scratch, train)
scratch_history = fit(scratch, train_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
scratch_metrics = evaluate(scratch, test_loader, SIZE, DEVICE)
print("alumno sin destilar", scratch_metrics)
""",
        """
student = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(student, train)
student_history = fit(
    student,
    train_loader,
    val_loader,
    EPOCHS,
    SIZE,
    DEVICE,
    lr=2e-3,
    patience=4,
    teacher=teacher,
    alpha=0.5,
    beta=0.4,
    gamma=0.1,
)
student_metrics = evaluate(student, test_loader, SIZE, DEVICE)
print("alumno destilado", student_metrics)
""",
        """
results = {
    "experimento": "destilacion resnet50 a mobilenet",
    "size": SIZE,
    "epochs": EPOCHS,
    "train": len(train),
    "test": len(test),
    "profesor_parametros": count_parameters(teacher),
    "alumno_parametros": count_parameters(student),
    "profesor_test_nme": teacher_metrics["nme"],
    "profesor_test_pck": teacher_metrics["pck"],
    "scratch_test_nme": scratch_metrics["nme"],
    "scratch_test_pck": scratch_metrics["pck"],
    "destilado_test_nme": student_metrics["nme"],
    "destilado_test_pck": student_metrics["pck"],
}
print(results)
history = teacher_history.rename(columns={"val_nme": "profesor_val_nme"})
history["scratch_val_nme"] = scratch_history["val_nme"]
history["destilado_val_nme"] = student_history["val_nme"]
save_checkpoint(OUT / "student.pt", student, {"size": SIZE, "backbone": "mobilenet_v3_small", "results": results})
plot_history(teacher_history, "Prueba 2: profesor resnet50", OUT / "profesor.png")
plot_history(student_history, "Prueba 2: alumno destilado", OUT / "alumno.png")
plot_predictions(student, test, SIZE, DEVICE, OUT / "predicciones.png", n=8)
""",
        save_results("prueba2", "results", "history"),
    ]
)

NOTEBOOKS["prueba_03_pseudoetiquetado.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba3", 2400, 400),
        """
LABELED = env_int("AMTA_LABELED", 700)
UNLABELED = env_int("AMTA_UNLABELED", 1200)
EPOCHS = env_int("AMTA_EPOCHS", 2)
labeled = train.iloc[:LABELED].reset_index(drop=True)
unlabeled = train.iloc[LABELED:LABELED + UNLABELED].reset_index(drop=True)
labeled_loader = make_loader(LandmarksDataset(labeled, SIZE, augment=True), BATCH, shuffle=True, num_workers=WORKERS)
unlabeled_loader = make_loader(LandmarksDataset(unlabeled, SIZE), BATCH, num_workers=WORKERS)
base = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(base, labeled)
base_history = fit(base, labeled_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
base_metrics = evaluate(base, test_loader, SIZE, DEVICE)
print("solo etiquetados", base_metrics)
""",
        """
pseudo_predictions, _ = predict(base, unlabeled_loader, DEVICE)
pseudo = unlabeled.copy()
pseudo["landmarks"] = list(((pseudo_predictions.numpy().reshape(-1, 98, 2) + 1.0) / 2.0).astype(np.float32))
combined = pd.concat([labeled, pseudo], ignore_index=True)
combined_loader = make_loader(LandmarksDataset(combined, SIZE, augment=True), BATCH, shuffle=True, num_workers=WORKERS)
semi = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(semi, labeled)
semi_history = fit(semi, combined_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
semi_metrics = evaluate(semi, test_loader, SIZE, DEVICE)
print("pseudoetiquetado", semi_metrics)
""",
        """
results = {
    "experimento": "pseudoetiquetado semisupervisado",
    "size": SIZE,
    "epochs": EPOCHS,
    "etiquetados": len(labeled),
    "sin_etiquetar": len(unlabeled),
    "test": len(test),
    "supervisado_test_nme": base_metrics["nme"],
    "supervisado_test_pck": base_metrics["pck"],
    "semisupervisado_test_nme": semi_metrics["nme"],
    "semisupervisado_test_pck": semi_metrics["pck"],
    "mejora_nme": base_metrics["nme"] - semi_metrics["nme"],
}
print(results)
history = base_history.rename(columns={"val_nme": "supervisado_val_nme"})
history["semisupervisado_val_nme"] = semi_history["val_nme"]
save_checkpoint(OUT / "semi.pt", semi, {"size": SIZE, "backbone": "mobilenet_v3_small", "results": results})
plot_history(base_history, "Prueba 3: solo etiquetados", OUT / "supervisado.png")
plot_history(semi_history, "Prueba 3: pseudoetiquetado", OUT / "semi.png")
plot_predictions(semi, test, SIZE, DEVICE, OUT / "predicciones.png", n=8)
""",
        save_results("prueba3", "results", "history"),
    ]
)

NOTEBOOKS["prueba_04_ablacion.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba4", 1200, 300),
        """
EPOCHS = env_int("AMTA_EPOCHS", 2)
LOSSES = ("wing", "smooth_l1")
SIZES = (96, 112)
rows = []
for loss_name in LOSSES:
    for size in SIZES:
        loaders = {}
        for split, frame_split, shuffle in (("train", train, True), ("val", val, False), ("test", test, False)):
            dataset = LandmarksDataset(frame_split, size, augment=shuffle)
            loaders[split] = make_loader(dataset, BATCH, shuffle=shuffle, num_workers=WORKERS)
        model = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
        initialize_head(model, train)
        history = fit(model, loaders["train"], loaders["val"], EPOCHS, size, DEVICE, lr=2e-3, patience=4, loss_name=loss_name)
        metrics = evaluate(model, loaders["test"], size, DEVICE)
        row = {
            "perdida": loss_name,
            "size": size,
            "test_nme": metrics["nme"],
            "test_pck": metrics["pck"],
            "epochs": EPOCHS,
        }
        rows.append(row)
        print(row)
        history.to_csv(OUT / f"history_{loss_name}_{size}.csv", index=False)
""",
        """
results = {"experimento": "ablacion de perdida y resolucion", "epochs": EPOCHS, "train": len(train), "test": len(test)}
results["resultados"] = rows
print(results)
figure, axis = plt.subplots(figsize=(7, 4))
labels = [f'{row["perdida"]}-{row["size"]}' for row in rows]
axis.bar(labels, [row["test_nme"] for row in rows], color=["tab:blue", "tab:green", "tab:red", "tab:purple"])
axis.set(title="Prueba 4: NME en test", ylabel="NME (%)")
axis.grid(alpha=0.25, axis="y")
figure.savefig(OUT / "comparacion.png", dpi=180, bbox_inches="tight")
plt.close(figure)
""",
        save_results("prueba4", "results"),
    ]
)

NOTEBOOKS["prueba_05_robustez.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba5", 1800, 2500),
        """
EPOCHS = env_int("AMTA_EPOCHS", 3)
model = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(model, train)
history = fit(model, train_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
overall = evaluate(model, test_loader, SIZE, DEVICE)
print("global", overall)
attributes = ("blur", "occlusion", "expression", "largepose", "illumination", "makeup")
rows = [{"condicion": "global", "n": len(test), "nme": overall["nme"], "pck": overall["pck"]}]
for attribute in attributes:
    subset = test[test[attribute]].reset_index(drop=True)
    loader = make_loader(LandmarksDataset(subset, SIZE), BATCH, num_workers=WORKERS)
    metrics = evaluate(model, loader, SIZE, DEVICE)
    rows.append({"condicion": attribute, "n": len(subset), "nme": metrics["nme"], "pck": metrics["pck"]})
    print(attribute, metrics)
""",
        """
class CorruptedDataset(torch.utils.data.Dataset):
    def __init__(self, base, kind):
        self.base = base
        self.kind = kind

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, points = self.base[index]
        if self.kind == "ruido":
            image = image + torch.randn_like(image) * 0.15
        elif self.kind == "desenfoque":
            image = torch.nn.functional.avg_pool2d(image.unsqueeze(0), 5, 1, 2).squeeze(0)
        elif self.kind == "oscuridad":
            image = image * 0.35
        elif self.kind == "oclusion":
            image = image.clone()
            image[:, 24:56, 24:56] = 0.0
        return image, points

base_dataset = LandmarksDataset(test.iloc[:200].reset_index(drop=True), SIZE)
corruption_rows = []
for kind in ("ruido", "desenfoque", "oscuridad", "oclusion"):
    loader = make_loader(CorruptedDataset(base_dataset, kind), BATCH, num_workers=0)
    metrics = evaluate(model, loader, SIZE, DEVICE)
    corruption_rows.append({"condicion": kind, "n": len(base_dataset), "nme": metrics["nme"], "pck": metrics["pck"]})
    print(kind, metrics)
rows.extend(corruption_rows)
results = {"experimento": "robustez por subconjunto y corrupcion", "size": SIZE, "epochs": EPOCHS, "train": len(train), "filas": rows}
print(results)
""",
        """
table = pd.DataFrame(rows)
display(table)
figure, axis = plt.subplots(figsize=(10, 4))
axis.bar(table["condicion"], table["nme"], color="tab:blue")
axis.set(title="Prueba 5: NME por condicion", ylabel="NME (%)")
axis.tick_params(axis="x", rotation=35)
axis.grid(alpha=0.25, axis="y")
figure.savefig(OUT / "robustez.png", dpi=180, bbox_inches="tight")
plt.close(figure)
save_checkpoint(OUT / "model.pt", model, {"size": SIZE, "backbone": "mobilenet_v3_small", "results": results})
plot_history(history, "Prueba 5: robustez", OUT / "history.png")
""",
        save_results("prueba5", "results", "history"),
    ]
)

NOTEBOOKS["prueba_06_eficiencia.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba6", 1200, 300),
        """
EPOCHS = env_int("AMTA_EPOCHS", 2)
model = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(model, train)
history = fit(model, train_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
torch_metrics = evaluate(model, test_loader, SIZE, DEVICE)
print("pytorch", torch_metrics)
""",
        """
import onnxruntime as ort
from amta.export import benchmark, benchmark_torch, export_onnx, quantize_int8

fp32_path = export_onnx(model, OUT / "model_fp32.onnx", SIZE, DEVICE)
calibration_loader = make_loader(LandmarksDataset(train.iloc[:100].reset_index(drop=True), SIZE), 1, num_workers=0)
int8_path = quantize_int8(fp32_path, OUT / "model_int8.onnx", calibration_loader)
print(fp32_path.stat().st_size, int8_path.stat().st_size)
""",
        """
def onnx_evaluate(path, loader):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    predictions = []
    targets = []
    for image, target in loader:
        predictions.append(torch.from_numpy(session.run(None, {name: image.numpy()})[0]))
        targets.append(target)
    return nme_pck(torch.cat(predictions), torch.cat(targets), SIZE)

fp32_metrics = onnx_evaluate(fp32_path, test_loader)
int8_metrics = onnx_evaluate(int8_path, test_loader)
torch_latency = benchmark_torch(model, SIZE, DEVICE, runs=30, warmup=5)
fp32_latency = benchmark(fp32_path, SIZE, runs=30, warmup=5)
int8_latency = benchmark(int8_path, SIZE, runs=30, warmup=5)
results = {
    "experimento": "eficiencia onnx e int8",
    "size": SIZE,
    "epochs": EPOCHS,
    "pytorch_nme": torch_metrics["nme"],
    "fp32_nme": fp32_metrics[0],
    "int8_nme": int8_metrics[0],
    "pytorch_pck": torch_metrics["pck"],
    "fp32_pck": fp32_metrics[1],
    "int8_pck": int8_metrics[1],
    "fp32_mb": fp32_latency["size_mb"],
    "int8_mb": int8_latency["size_mb"],
    "pytorch_p50_ms": torch_latency["p50_ms"],
    "fp32_p50_ms": fp32_latency["p50_ms"],
    "int8_p50_ms": int8_latency["p50_ms"],
    "pytorch_fps": torch_latency["fps"],
    "fp32_fps": fp32_latency["fps"],
    "int8_fps": int8_latency["fps"],
}
print(results)
""",
        """
figure, axis = plt.subplots(figsize=(7, 4))
names = ["pytorch", "onnx fp32", "onnx int8"]
values = [results["pytorch_p50_ms"], results["fp32_p50_ms"], results["int8_p50_ms"]]
axis.bar(names, values, color=["tab:blue", "tab:green", "tab:red"])
axis.set(title="Prueba 6: latencia mediana", ylabel="ms por imagen")
axis.grid(alpha=0.25, axis="y")
figure.savefig(OUT / "latencia.png", dpi=180, bbox_inches="tight")
plt.close(figure)
history.to_csv(OUT / "history.csv", index=False)
plot_history(history, "Prueba 6: eficiencia", OUT / "history.png")
save_checkpoint(OUT / "model.pt", model, {"size": SIZE, "backbone": "mobilenet_v3_small", "results": results})
""",
        save_results("prueba6", "results", "history"),
    ]
)

NOTEBOOKS["prueba_07_analisis.ipynb"] = notebook(
    [
        SETUP,
        load_cell("prueba7", 1500, 600),
        """
EPOCHS = env_int("AMTA_EPOCHS", 3)
model = LandmarkModel("mobilenet_v3_small", pretrained=True).to(DEVICE)
initialize_head(model, train)
history = fit(model, train_loader, val_loader, EPOCHS, SIZE, DEVICE, lr=2e-3, patience=4)
metrics = evaluate(model, test_loader, SIZE, DEVICE)
predictions, targets = predict(model, test_loader, DEVICE)
per_point = per_landmark_nme(predictions, targets, SIZE)
regions = region_nme(per_point)
per_sample = per_sample_nme(predictions, targets, SIZE)
low, high = bootstrap_ci(per_sample)
worst = np.argsort(per_point)[-10:][::-1]
results = {
    "experimento": "analisis por punto",
    "size": SIZE,
    "epochs": EPOCHS,
    "test_nme": metrics["nme"],
    "test_pck": metrics["pck"],
    "nme_ic95": [low, high],
    "peores_puntos": worst.tolist(),
    "peores_errores": per_point[worst].round(3).tolist(),
    "regiones": {key: round(value, 3) for key, value in regions.items()},
}
print(results)
""",
        """
plot_values(per_point, "Prueba 7: NME por punto", "NME (%)", OUT / "por_punto.png")
figure, axis = plt.subplots(figsize=(8, 4))
axis.bar(list(regions.keys()), list(regions.values()), color="tab:blue")
axis.set(title="Prueba 7: NME por region", ylabel="NME (%)")
axis.grid(alpha=0.25, axis="y")
figure.savefig(OUT / "regiones.png", dpi=180, bbox_inches="tight")
plt.close(figure)
thresholds, curve = pck_curve(predictions, targets, SIZE)
figure, axis = plt.subplots(figsize=(7, 4))
axis.plot(thresholds, curve)
axis.set(title="Prueba 7: curva PCK", xlabel="umbral", ylabel="PCK (%)")
axis.grid(alpha=0.25)
figure.savefig(OUT / "pck.png", dpi=180, bbox_inches="tight")
plt.close(figure)
display(pd.DataFrame({"punto": np.arange(98), "nme": per_point}).sort_values("nme", ascending=False).head(10))
""",
        save_results("prueba7", "results", "history"),
    ]
)


DISPLAYS = {
    "prueba_01_linea_base.ipynb": ("history.png", "predicciones.png"),
    "prueba_02_destilacion.ipynb": ("profesor.png", "alumno.png", "predicciones.png"),
    "prueba_03_pseudoetiquetado.ipynb": ("supervisado.png", "semi.png", "predicciones.png"),
    "prueba_04_ablacion.ipynb": ("comparacion.png",),
    "prueba_05_robustez.ipynb": ("robustez.png", "history.png"),
    "prueba_06_eficiencia.ipynb": ("latencia.png", "history.png"),
    "prueba_07_analisis.ipynb": ("por_punto.png", "regiones.png", "pck.png"),
}

for name, files in DISPLAYS.items():
    lines = [
        f'display(NotebookImage(filename=str(OUT / "{file}")))' for file in files
    ]
    NOTEBOOKS[name]["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in lines],
        }
    )


for name, payload in NOTEBOOKS.items():
    destination = ROOT / name
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("escrito", destination.name, len(payload["cells"]), "celdas")
