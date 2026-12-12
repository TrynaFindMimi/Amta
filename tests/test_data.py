import json

import numpy as np
from conftest import write_cache
from PIL import Image

import amta.data as data_module
from amta.data import (
    LandmarksDataset,
    load_wflw,
    make_loader,
    prepare_wflw_cache,
    square_crop,
    train_val_split,
    valid_landmarks,
)


def test_load_wflw_reads_landmarks_and_attributes(cache_frame):
    assert len(cache_frame) == 8
    assert cache_frame.iloc[0]["landmarks"].shape == (98, 2)
    assert bool(cache_frame.iloc[0]["blur"]) is False
    assert bool(cache_frame.iloc[1]["blur"]) is True
    assert bool(cache_frame.iloc[0]["illumination"]) is True


def test_load_wflw_respects_limit(cache_root):
    frame = load_wflw("train", limit=3)
    assert len(frame) == 3


def test_load_wflw_drops_invalid_coordinates(tmp_path, monkeypatch):
    root = write_cache(tmp_path / "cache", rows=4, spread=5.0)
    monkeypatch.setattr(data_module, "WFLW_CACHE_DIR", root)
    frame = load_wflw("train")
    assert len(frame) == 0


def test_valid_landmarks_mask():
    points = np.full((3, 98, 2), 0.5, dtype=np.float32)
    points[1, 0] = 2.0
    points[2, 0] = -1.0
    assert valid_landmarks(points).tolist() == [True, False, False]


def test_train_val_split_is_disjoint_and_complete(cache_frame):
    train, val = train_val_split(cache_frame, val_fraction=0.25, seed=1)
    assert len(train) + len(val) == len(cache_frame)
    assert len(val) == 2
    assert set(train["image"]).isdisjoint(set(val["image"]))


def test_dataset_returns_normalized_tensor_and_points(cache_frame):
    dataset = LandmarksDataset(cache_frame, size=64)
    image, points = dataset[0]
    assert image.shape == (3, 64, 64)
    assert points.shape == (196,)
    assert points.min() >= -1.0
    assert points.max() <= 1.0


def test_loader_batches_are_consistent(cache_frame):
    loader = make_loader(LandmarksDataset(cache_frame, size=64), batch_size=5)
    image, points = next(iter(loader))
    assert image.shape == (5, 3, 64, 64)
    assert points.shape == (5, 196)


def test_square_crop_normalizes_points_and_keeps_square():
    image = Image.new("RGB", (200, 160), (10, 20, 30))
    points = np.asarray([[60.0, 50.0], [120.0, 90.0]], dtype=np.float32)
    crop, local = square_crop(image, points, np.asarray([50, 40, 100, 100]), 64, 1.0)
    assert crop.size == (64, 64)
    assert local.shape == (2, 2)
    assert local.min() >= 0.0
    assert local.max() <= 1.0


def test_square_crop_pads_outside_image():
    image = Image.new("RGB", (40, 40), (5, 5, 5))
    points = np.asarray([[20.0, 20.0]], dtype=np.float32)
    crop, local = square_crop(image, points, np.asarray([0, 0, 100, 100]), 32, 1.0)
    assert crop.size == (32, 32)
    assert np.allclose(local, 0.2)


def test_prepare_cache_from_coco_annotations(tmp_path, monkeypatch):
    root = tmp_path / "coco"
    annotations = root / "annotations"
    images = root / "WFLW_images"
    annotations.mkdir(parents=True)
    images.mkdir(parents=True)
    Image.new("RGB", (200, 200), (90, 60, 40)).save(images / "face.png")
    grid = np.stack(
        [np.linspace(0.2, 0.8, 98), np.linspace(0.3, 0.7, 98)], axis=1
    ).astype(np.float32)
    keypoints = np.concatenate([grid, np.ones((98, 1), dtype=np.float32)], axis=1).reshape(-1)
    for split in ("train", "test"):
        payload = {
            "images": [{"id": 0, "file_name": "face.png"}],
            "annotations": [
                {
                    "id": 0,
                    "image_id": 0,
                    "keypoints": keypoints.tolist(),
                    "bbox": [50.0, 40.0, 100.0, 110.0],
                }
            ],
        }
        (annotations / f"face_landmarks_wflw_{split}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    cache = tmp_path / "cache"
    monkeypatch.setattr(data_module, "WFLW_ROOT", root)
    monkeypatch.setattr(data_module, "WFLW_CACHE_DIR", cache)
    monkeypatch.setattr(data_module, "SUBSETS", {})
    prepare_wflw_cache(side=64, force=True)
    table = __import__("pandas").read_csv(cache / "train" / "labels.csv")
    assert len(table) == 1
    assert (cache / "train" / "imgs" / "000000.jpg").is_file()
    coords = table[[f"p{i}" for i in range(196)]].to_numpy()
    assert coords.min() >= -0.5
    assert coords.max() <= 1.5


def test_prepare_cache_is_idempotent(cache_root, monkeypatch):
    monkeypatch.setattr(data_module, "WFLW_ROOT", cache_root / "missing")
    prepare_wflw_cache()
    assert (cache_root / "train" / "labels.csv").is_file()
