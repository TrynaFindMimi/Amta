
import numpy as np
import torch

from amta.config import env_float, env_int, seed_everything


def test_env_int_uses_default(monkeypatch):
    monkeypatch.delenv("AMTA_TEST_INT", raising=False)
    assert env_int("AMTA_TEST_INT", 7) == 7


def test_env_int_reads_environment(monkeypatch):
    monkeypatch.setenv("AMTA_TEST_INT", "21")
    assert env_int("AMTA_TEST_INT", 7) == 21


def test_env_float_reads_environment(monkeypatch):
    monkeypatch.setenv("AMTA_TEST_FLOAT", "0.25")
    assert env_float("AMTA_TEST_FLOAT", 1.0) == 0.25


def test_seed_everything_is_deterministic():
    seed_everything(123)
    first = np.random.rand(4)
    seed_everything(123)
    second = np.random.rand(4)
    assert np.allclose(first, second)


def test_seed_everything_controls_torch():
    seed_everything(99)
    first = torch.rand(4)
    seed_everything(99)
    second = torch.rand(4)
    assert torch.equal(first, second)
