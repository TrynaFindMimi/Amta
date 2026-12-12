import numpy as np
import torch

from amta.spec import WFLW, LandmarkSpec


def to_pixels(coords: torch.Tensor, size: int) -> torch.Tensor:
    return (coords + 1.0) * (size / 2.0)


def interocular(target_px: torch.Tensor, spec: LandmarkSpec = WFLW) -> torch.Tensor:
    distance = torch.linalg.vector_norm(
        target_px[..., spec.pupil_left, :] - target_px[..., spec.pupil_right, :], dim=-1
    )
    return distance.clamp_min(1.0)


def nme_pck(
    prediction: torch.Tensor,
    target: torch.Tensor,
    size: int,
    threshold: float = 0.05,
    spec: LandmarkSpec = WFLW,
) -> tuple[float, float]:
    pred = prediction.reshape(-1, spec.points, 2)
    truth = target.reshape(-1, spec.points, 2)
    pred_px = to_pixels(pred, size)
    truth_px = to_pixels(truth, size)
    errors = torch.linalg.vector_norm(pred_px - truth_px, dim=-1)
    scale = interocular(truth_px, spec)
    normalized = errors / scale[:, None]
    nme = normalized.mean(dim=1).mean().item() * 100.0
    pck = (normalized <= threshold).float().mean().item() * 100.0
    return nme, pck


def per_sample_nme(
    prediction: torch.Tensor,
    target: torch.Tensor,
    size: int,
    spec: LandmarkSpec = WFLW,
) -> np.ndarray:
    pred = prediction.reshape(-1, spec.points, 2)
    truth = target.reshape(-1, spec.points, 2)
    errors = torch.linalg.vector_norm(to_pixels(pred, size) - to_pixels(truth, size), dim=-1)
    scale = interocular(to_pixels(truth, size), spec)
    return (errors.mean(dim=1) / scale).detach().cpu().numpy() * 100.0


def per_landmark_nme(
    prediction: torch.Tensor,
    target: torch.Tensor,
    size: int,
    spec: LandmarkSpec = WFLW,
) -> np.ndarray:
    pred = prediction.reshape(-1, spec.points, 2)
    truth = target.reshape(-1, spec.points, 2)
    errors = torch.linalg.vector_norm(to_pixels(pred, size) - to_pixels(truth, size), dim=-1)
    scale = interocular(to_pixels(truth, size), spec)
    return (errors / scale[:, None]).mean(dim=0).detach().cpu().numpy() * 100.0


def region_nme(per_point: np.ndarray, spec: LandmarkSpec = WFLW) -> dict[str, float]:
    return {name: float(per_point[start:stop].mean()) for name, (start, stop) in spec.regions.items()}


def pck_curve(
    prediction: torch.Tensor,
    target: torch.Tensor,
    size: int,
    thresholds: np.ndarray | None = None,
    spec: LandmarkSpec = WFLW,
) -> tuple[np.ndarray, np.ndarray]:
    if thresholds is None:
        thresholds = np.linspace(0.0, 0.2, 41)
    pred = prediction.reshape(-1, spec.points, 2)
    truth = target.reshape(-1, spec.points, 2)
    errors = torch.linalg.vector_norm(to_pixels(pred, size) - to_pixels(truth, size), dim=-1)
    scale = interocular(to_pixels(truth, size), spec)
    normalized = (errors / scale[:, None]).detach().cpu().numpy()
    values = [(normalized <= t).mean() * 100.0 for t in thresholds]
    return thresholds, np.asarray(values)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        means[index] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
