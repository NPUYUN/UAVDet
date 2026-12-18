"""Add a separate YOLO-format synthetic training set to a real-data experiment."""

import argparse
from pathlib import Path

import yaml
from ultralytics.data.utils import check_det_dataset


def combine(real_yaml: Path, synthetic_images: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    real = check_det_dataset(str(real_yaml.resolve(strict=True)), autodownload=False)
    if len(real["names"]) != 1 or not real.get("test"):
        raise ValueError("Expected a single-class real dataset with a held-out test split.")
    synthetic = synthetic_images.resolve(strict=True)
    if not synthetic.is_dir() or synthetic.name != "images" or not (synthetic.parent / "labels").is_dir():
        raise ValueError("Supply a separate synthetic images/ directory with a sibling labels/ directory.")
    if synthetic == Path(real["path"]) or Path(real["path"]) in synthetic.parents:
        raise ValueError("Synthetic images must be outside the real dataset directory.")
    real_train = real["train"]
    mixed = {
        "path": str(Path(real["path"]).resolve()),
        "train": [*([real_train] if isinstance(real_train, str) else real_train), str(synthetic)],
        "val": real["val"], "test": real["test"], "names": real["names"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        yaml.safe_dump(mixed, file, allow_unicode=True, sort_keys=False)
    print(f"Mixed training data: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-data", required=True, type=Path)
    parser.add_argument("--synthetic-images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    combine(args.real_data, args.synthetic_images, args.output)


if __name__ == "__main__":
    main()
