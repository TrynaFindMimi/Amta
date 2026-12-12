import numpy as np
import torch

from amta.metrics import (
    bootstrap_ci,
    nme_pck,
    pck_curve,
    per_landmark_nme,
    per_sample_nme,
    region_nme,
)


def make_targets(batch: int = 4, seed: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    targets = torch.rand(batch, 98, 2, generator=generator) * 1.6 - 0.8
    targets[:, 96, 0] = -0.3
    targets[:, 96, 1] = 0.0
    targets[:, 97, 0] = 0.3
    targets[:, 97, 1] = 0.0
    return targets.reshape(batch, 196)


def test_perfect_prediction_scores_zero_nme_and_full_pck():
    target = make_targets()
    nme, pck = nme_pck(target, target, 112)
    assert nme == 0.0
    assert pck == 100.0


def test_shifted_prediction_increases_error_proportionally():
    target = make_targets()
    shifted = target.clone()
    shifted[:, 0::2] += 0.1
    nme, pck = nme_pck(shifted, target, 112)
    assert 10.0 < nme < 25.0
    assert 0.0 <= pck < 100.0


def test_per_landmark_error_isolates_the_moved_point():
    target = make_targets()
    shifted = target.clone()
    shifted[:, 10] += 0.2
    per_point = per_landmark_nme(shifted, target, 112)
    assert per_point.shape == (98,)
    assert int(np.argmax(per_point)) == 5
    assert per_point[5] > per_point[6]


def test_regions_cover_every_landmark():
    per_point = np.ones(98)
    regions = region_nme(per_point)
    assert sum(region for region in regions.values()) == len(regions)
    assert set(regions) == {"contorno", "cejas", "nariz", "ojos", "boca", "pupilas"}


def test_pck_curve_is_monotonic_and_bounded():
    target = make_targets()
    shifted = target.clone()
    shifted[:, 0::2] += 0.05
    _thresholds, values = pck_curve(shifted, target, 112)
    assert np.all(np.diff(values) >= -1e-6)
    assert values.min() >= 0.0
    assert values.max() <= 100.0


def test_bootstrap_interval_contains_sample_mean():
    values = np.linspace(5.0, 25.0, 200)
    low, high = bootstrap_ci(values, n_boot=300)
    assert low < values.mean() < high


def test_per_sample_error_shape():
    target = make_targets()
    values = per_sample_nme(target, target, 112)
    assert values.shape == (4,)
    assert np.allclose(values, 0.0)
