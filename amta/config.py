import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("AMTA_DATA", ROOT / "data"))
ARTIFACTS = Path(os.environ.get("AMTA_ARTIFACTS", ROOT / "artifacts"))
WFLW_DIR = DATA / "wflw"
WFLW_TRAIN_DIR = WFLW_DIR / "train_data"
WFLW_TEST_DIR = WFLW_DIR / "test_data"


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_threads() -> None:
    if torch.cuda.is_available():
        return
    total = os.cpu_count() or 4
    torch.set_num_threads(total)
    torch.set_num_interop_threads(max(1, total // 2))
