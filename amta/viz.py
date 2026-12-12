from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from amta.data import MEAN, STD
from amta.spec import WFLW, LandmarkSpec


def plot_history(history: pd.DataFrame, title: str, out: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    axes[0].plot(history["epoch"], history["train_nme"], label="train")
    axes[0].plot(history["epoch"], history["val_nme"], label="validación")
    axes[0].set(title="NME (%)", xlabel="época", ylabel="%")
    axes[1].plot(history["epoch"], history["train_pck"], label="train")
    axes[1].plot(history["epoch"], history["val_pck"], label="validación")
    axes[1].set(title="PCK@0.05 (%)", xlabel="época", ylabel="%")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle(title)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(figure)


def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu() * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def plot_predictions(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    size: int,
    device: torch.device,
    out: Path,
    n: int = 8,
    spec: LandmarkSpec = WFLW,
) -> None:
    model.eval()
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    count = min(n, len(frame))
    columns = 4
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.0 * columns, 3.0 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for index in range(count):
        row = frame.iloc[index]
        image = Image.open(row["image"]).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        tensor = transform(image).unsqueeze(0).to(device)
        prediction, _ = model(tensor)
        points = prediction[0].detach().cpu().reshape(spec.points, 2).numpy()
        truth = np.asarray(row["landmarks"], dtype=np.float32)
        axes[index].imshow(image)
        axes[index].scatter(truth[:, 0] * size, truth[:, 1] * size, s=6, c="lime", label="real")
        axes[index].scatter(
            (points[:, 0] + 1) * size / 2,
            (points[:, 1] + 1) * size / 2,
            s=6,
            c="red",
            marker="x",
            label="pred",
        )
        axes[index].axis("off")
        if index == 0:
            axes[index].legend(loc="lower right", fontsize=6)
    for index in range(count, len(axes)):
        axes[index].axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_values(values: np.ndarray, title: str, ylabel: str, out: Path) -> None:
    figure, axis = plt.subplots(figsize=(12, 3.6))
    axis.bar(np.arange(len(values)), values, width=1.0)
    axis.set(title=title, xlabel="índice del punto", ylabel=ylabel)
    axis.grid(alpha=0.25, axis="y")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(figure)
