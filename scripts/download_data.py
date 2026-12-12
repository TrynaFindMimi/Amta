import argparse
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gdown

from amta.data import WFLW_CACHE_DIR, WFLW_ROOT, prepare_wflw_cache

ANNOTATIONS_URL = "https://download.openmmlab.com/mmpose/datasets/wflw_annotations.tar"
IMAGES_ID = "1hzBd48JIdWTJSsATBEB_eFVvPL1bx6UC"


def download(url: str, destination: Path) -> Path:
    if destination.is_file():
        print(f"Ya existe {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(url, str(destination), quiet=False, fuzzy=True)
    return destination


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as handle:
        handle.extractall(destination)
    print(f"Extraído {archive} en {destination}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=WFLW_ROOT)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()

    root = args.data
    root.mkdir(parents=True, exist_ok=True)
    annotations = download(ANNOTATIONS_URL, root / "wflw_annotations.tar")
    images = download(
        f"https://drive.google.com/uc?id={IMAGES_ID}",
        root / "WFLW_images.tar.gz",
    )
    extract(annotations, root)
    extract(images, root)
    if not args.keep_archives:
        annotations.unlink(missing_ok=True)
        images.unlink(missing_ok=True)
    prepare_wflw_cache(force=args.force_cache)
    print(f"Datos listos en {root} y caché en {WFLW_CACHE_DIR}")


if __name__ == "__main__":
    main()
