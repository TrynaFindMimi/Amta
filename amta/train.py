import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from amta.losses import build_loss, distillation_loss
from amta.metrics import nme_pck
from amta.spec import WFLW, LandmarkSpec


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@torch.no_grad()
def initialize_head(model: nn.Module, frame: pd.DataFrame, scale: float = 0.01) -> None:
    points = np.stack(frame["landmarks"].values).astype(np.float32)
    mean = torch.as_tensor((points.mean(axis=0) * 2.0 - 1.0).reshape(-1), dtype=torch.float32)
    model.head.bias.copy_(mean.to(model.head.bias.device))
    model.head.weight.mul_(scale)


def _forward_loss(
    model: nn.Module,
    image: torch.Tensor,
    target: torch.Tensor,
    size: int,
    loss_name: str,
    teacher: nn.Module | None,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prediction, embedding = model(image)
    if teacher is None:
        loss = build_loss(loss_name)(prediction, target, size)
        return loss, prediction, embedding

    with torch.no_grad():
        teacher_prediction, teacher_embedding = teacher(image)
    loss = distillation_loss(
        prediction,
        target,
        teacher_prediction,
        embedding,
        teacher_embedding,
        size,
        alpha,
        beta,
        gamma,
    )
    return loss, prediction, embedding


def run_epoch(
    model: nn.Module,
    loader,
    size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    teacher: nn.Module | None = None,
    loss_name: str = "wing",
    alpha: float = 0.5,
    beta: float = 0.4,
    gamma: float = 0.1,
    spec: LandmarkSpec = WFLW,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if teacher is not None:
        teacher.eval()

    total = 0
    sums = {"loss": 0.0, "nme": 0.0, "pck": 0.0}
    for image, target in loader:
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, prediction, _ = _forward_loss(
                model, image, target, size, loss_name, teacher, alpha, beta, gamma
            )
        if training:
            loss.backward()
            optimizer.step()
        nme, pck = nme_pck(prediction.detach(), target, size, spec=spec)
        batch = image.shape[0]
        sums["loss"] += loss.item() * batch
        sums["nme"] += nme * batch
        sums["pck"] += pck * batch
        total += batch
    return {key: value / max(1, total) for key, value in sums.items()}


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int,
    size: int,
    device: torch.device,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    teacher: nn.Module | None = None,
    loss_name: str = "wing",
    alpha: float = 0.5,
    beta: float = 0.4,
    gamma: float = 0.1,
    patience: int = 8,
    verbose: bool = True,
    spec: LandmarkSpec = WFLW,
) -> pd.DataFrame:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, patience // 3)
    )
    best_nme = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    wait = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train = run_epoch(
            model,
            train_loader,
            size,
            device,
            optimizer=optimizer,
            teacher=teacher,
            loss_name=loss_name,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            spec=spec,
        )
        val = run_epoch(
            model,
            val_loader,
            size,
            device,
            teacher=teacher,
            loss_name=loss_name,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            spec=spec,
        )
        scheduler.step(val["nme"])
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train["loss"],
            "val_loss": val["loss"],
            "train_nme": train["nme"],
            "val_nme": val["nme"],
            "train_pck": train["pck"],
            "val_pck": val["pck"],
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        if verbose:
            print(
                f"{epoch:03d} loss {row['train_loss']:.4f}/{row['val_loss']:.4f} "
                f"NME {row['train_nme']:.2f}/{row['val_nme']:.2f} "
                f"PCK {row['train_pck']:.1f}/{row['val_pck']:.1f} "
                f"{row['seconds']:.1f}s"
            )
        if val["nme"] < best_nme - 1e-4:
            best_nme = val["nme"]
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"Parada temprana en época {epoch}")
                break

    model.load_state_dict(best_state)
    return pd.DataFrame(history)


@torch.no_grad()
def predict(model: nn.Module, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for image, target in loader:
        image = image.to(device, non_blocking=True)
        prediction, _ = model(image)
        predictions.append(prediction.cpu())
        targets.append(target.cpu())
    return torch.cat(predictions), torch.cat(targets)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    size: int,
    device: torch.device,
    spec: LandmarkSpec = WFLW,
) -> dict[str, float]:
    predictions, targets = predict(model, loader, device)
    nme, pck = nme_pck(predictions, targets, size, spec=spec)
    return {"nme": nme, "pck": pck}


def save_checkpoint(path, model: nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, model: nn.Module, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return checkpoint.get("meta", {})
