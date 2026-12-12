import math

import torch
from torch.nn import functional as F


def wing_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    size: int,
    w: float = 10.0,
    epsilon: float = 2.0,
) -> torch.Tensor:
    pred_px = (prediction + 1.0) * (size / 2.0)
    target_px = (target + 1.0) * (size / 2.0)
    error = torch.abs(pred_px - target_px)
    constant = w - w * math.log1p(w / epsilon)
    return torch.where(
        error < w,
        w * torch.log1p(error / epsilon),
        error - constant,
    ).mean()


def l1_loss(prediction: torch.Tensor, target: torch.Tensor, size: int) -> torch.Tensor:
    return F.l1_loss((prediction + 1.0) * (size / 2.0), (target + 1.0) * (size / 2.0))


def smooth_l1_loss(prediction: torch.Tensor, target: torch.Tensor, size: int) -> torch.Tensor:
    return F.smooth_l1_loss(
        (prediction + 1.0) * (size / 2.0), (target + 1.0) * (size / 2.0), beta=2.0
    )


def build_loss(name: str):
    if name == "wing":
        return lambda prediction, target, size: wing_loss(prediction, target, size)
    if name == "l1":
        return l1_loss
    if name == "smooth_l1":
        return smooth_l1_loss
    raise ValueError(f"Pérdida desconocida: {name}")


def distillation_loss(
    student: torch.Tensor,
    target: torch.Tensor,
    teacher: torch.Tensor,
    student_embedding: torch.Tensor,
    teacher_embedding: torch.Tensor,
    size: int,
    alpha: float = 0.5,
    beta: float = 0.4,
    gamma: float = 0.1,
) -> torch.Tensor:
    real = wing_loss(student, target, size)
    kd = wing_loss(student, teacher, size)
    student_sim = F.normalize(student_embedding, dim=1) @ F.normalize(student_embedding, dim=1).T
    teacher_sim = F.normalize(teacher_embedding, dim=1) @ F.normalize(teacher_embedding, dim=1).T
    relation = F.mse_loss(student_sim, teacher_sim)
    return alpha * real + beta * kd + gamma * relation
