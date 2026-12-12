import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from amta.config import DATA

ATTRS = ("blur", "occlusion", "expression", "largepose", "illumination", "makeup")
SUBSETS = {
    "blur": "face_landmarks_wflw_test_blur.json",
    "occlusion": "face_landmarks_wflw_test_occlusion.json",
    "expression": "face_landmarks_wflw_test_expression.json",
    "largepose": "face_landmarks_wflw_test_largepose.json",
    "illumination": "face_landmarks_wflw_test_illumination.json",
    "makeup": "face_landmarks_wflw_test_makeup.json",
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WFLW_ROOT = DATA / "wflw_coco"
WFLW_CACHE_DIR = DATA / "wflw_cache"
CACHE_SIDE = 160
CROP_MARGIN = 1.25
COORD_COLUMNS = [f"p{index}" for index in range(196)]


def square_crop(
    image: Image.Image,
    points: np.ndarray,
    bbox: np.ndarray,
    side: int,
    margin: float = CROP_MARGIN,
) -> tuple[Image.Image, np.ndarray]:
    x, y, width, height = bbox
    extent = max(1, math.ceil(max(width, height) * margin))
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    left = math.floor(center_x - extent / 2.0)
    top = math.floor(center_y - extent / 2.0)
    canvas = Image.new("RGB", (extent, extent), (0, 0, 0))
    source_left = max(0, left)
    source_top = max(0, top)
    source_right = min(image.width, left + extent)
    source_bottom = min(image.height, top + extent)
    if source_right <= source_left or source_bottom <= source_top:
        raise ValueError("La caja facial queda fuera de la imagen")
    patch = image.crop((source_left, source_top, source_right, source_bottom))
    canvas.paste(patch, (source_left - left, source_top - top))
    local = (points - np.asarray([left, top], dtype=np.float32)) / float(extent)
    return canvas.resize((side, side), Image.Resampling.BILINEAR), local.astype(np.float32)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _subset_names() -> dict[str, set[str]]:
    names: dict[str, set[str]] = {}
    for flag, filename in SUBSETS.items():
        data = _read_json(WFLW_ROOT / "annotations" / filename)
        names[flag] = {image["file_name"] for image in data["images"]}
    return names


def prepare_wflw_cache(
    side: int = CACHE_SIDE,
    margin: float = CROP_MARGIN,
    force: bool = False,
) -> None:
    if (WFLW_CACHE_DIR / "train" / "labels.csv").is_file() and not force:
        return

    WFLW_ROOT.joinpath("WFLW_images").mkdir(parents=True, exist_ok=True)
    subsets = _subset_names()
    for split in ("train", "test"):
        annotations = _read_json(WFLW_ROOT / "annotations" / f"face_landmarks_wflw_{split}.json")
        by_id = {image["id"]: image for image in annotations["images"]}
        folder = WFLW_CACHE_DIR / split
        images_dir = folder / "imgs"
        images_dir.mkdir(parents=True, exist_ok=True)
        rows: list[list] = []
        total = len(annotations["annotations"])
        for index, annotation in enumerate(annotations["annotations"]):
            image_meta = by_id[annotation["image_id"]]
            source = WFLW_ROOT / "WFLW_images" / image_meta["file_name"]
            if not source.is_file():
                continue
            points = (
                np.asarray(annotation["keypoints"], dtype=np.float32).reshape(98, 3)[:, :2]
            )
            bbox = np.asarray(annotation["bbox"], dtype=np.float32)
            image = Image.open(source).convert("RGB")
            crop, local = square_crop(image, points, bbox, side, margin)
            name = f"{annotation['id']:06d}.jpg"
            crop.save(images_dir / name, quality=92)
            flags = [
                int(image_meta["file_name"] in subsets.get(flag, set())) for flag in ATTRS
            ]
            face_scale = float(max(bbox[2], bbox[3]) / max(image.width, image.height))
            rows.append(
                [
                    name,
                    annotation["image_id"],
                    face_scale,
                    *flags,
                    *local.reshape(-1).tolist(),
                ]
            )
            if (index + 1) % 500 == 0 or index + 1 == total:
                print(f"\rCaché {split}: {index + 1}/{total}", end="")
        print()
        with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", "image_id", "face_scale", *ATTRS, *COORD_COLUMNS])
            writer.writerows(rows)


def valid_landmarks(points: np.ndarray, low: float = -0.15, high: float = 1.15) -> np.ndarray:
    return (points.min(axis=(1, 2)) >= low) & (points.max(axis=(1, 2)) <= high)


def load_wflw(split: str = "train", limit: int | None = None) -> pd.DataFrame:
    prepare_wflw_cache()
    folder = WFLW_CACHE_DIR / split
    table = pd.read_csv(folder / "labels.csv")
    points = table[COORD_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, 98, 2)
    keep = valid_landmarks(points)
    table = table.loc[keep].reset_index(drop=True)
    points = points[keep]
    frame = pd.DataFrame(
        {
            "image": [str(folder / "imgs" / name) for name in table["image"]],
            "image_id": table["image_id"].to_numpy(),
            "face_scale": table["face_scale"].to_numpy(dtype=np.float32),
            "landmarks": list(points),
        }
    )
    for flag in ATTRS:
        frame[flag] = table[flag].to_numpy(dtype=bool)
    if limit is not None:
        frame = frame.iloc[:limit].reset_index(drop=True)
    return frame


def train_val_split(
    frame: pd.DataFrame, val_fraction: float = 0.15, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    n_val = max(1, int(len(frame) * val_fraction))
    val = frame.iloc[order[:n_val]].reset_index(drop=True)
    train = frame.iloc[order[n_val:]].reset_index(drop=True)
    return train, val


class LandmarksDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        size: int = 112,
        augment: bool = False,
        normalize: bool = True,
        image_transform=None,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.size = size
        self.augment = augment
        self.normalize = normalize
        self.image_transform = image_transform
        self.color = transforms.ColorJitter(0.15, 0.15, 0.1, 0.03) if augment else None
        self.to_tensor = transforms.ToTensor()
        self.normalize_image = transforms.Normalize(MEAN, STD)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        image = Image.open(row["image"]).convert("RGB")
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        if self.color is not None:
            image = self.color(image)
        if self.image_transform is not None:
            image = self.image_transform(image)
        tensor = self.to_tensor(image)
        if self.normalize:
            tensor = self.normalize_image(tensor)
        points = torch.as_tensor(row["landmarks"], dtype=torch.float32)
        points = points * 2.0 - 1.0
        return tensor, points.reshape(-1)


def make_loader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
