import csv

import numpy as np
import pytest
from PIL import Image

import amta.data as data_module

COORDS = [f"p{index}" for index in range(196)]


def write_cache(root, rows: int = 8, spread: float = 0.85):
    for split in ("train", "test"):
        folder = root / split
        images = folder / "imgs"
        images.mkdir(parents=True, exist_ok=True)
        with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "image_id", "face_scale", *data_module.ATTRS, *COORDS])
            for index in range(rows):
                name = f"{index:06d}.jpg"
                Image.new("RGB", (80, 80), (index * 12 % 255, 70, 120)).save(images / name)
                points = np.linspace(0.15, spread, 196, dtype=np.float32)
                attrs = [index % 2, 0, 0, 0, 1, 0]
                writer.writerow([name, index, 0.2, *attrs, *points])
    return root


@pytest.fixture()
def cache_root(tmp_path, monkeypatch):
    root = write_cache(tmp_path / "cache")
    monkeypatch.setattr(data_module, "WFLW_CACHE_DIR", root)
    return root


@pytest.fixture()
def cache_frame(cache_root):
    return data_module.load_wflw("train")
