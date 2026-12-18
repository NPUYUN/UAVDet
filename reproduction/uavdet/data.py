"""Convert DUT Anti-UAV and Det-Fly detection archives from VOC XML to YOLO."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import yaml


SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_IMAGES = {"dut": 10_000, "detfly": 13_271}
REPRODUCTION_ROOT = Path(__file__).resolve().parents[1]
PREPARED_ROOT = REPRODUCTION_ROOT / "datasets"
LOCAL_SOURCES = {
    "dut": REPRODUCTION_ROOT.parent / "dataset" / "DUT-Anti-UAV",
    "detfly": REPRODUCTION_ROOT.parent / "dataset" / "Det-Fly" / "data",
}


@dataclass(frozen=True)
class Sample:
    relative_image: Path
    image: Path
    annotation: Path


def _index(root: Path, suffixes: set[str]) -> dict[Path, Path]:
    if not root.is_dir():
        raise ValueError(f"Required directory is missing: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            key = path.relative_to(root).with_suffix("")
            if key in files:
                raise ValueError(f"Two files share the same stem: {files[key]} and {path}")
            files[key] = path
    if not files:
        raise ValueError(f"No matching files in {root}")
    return files


def _collect(image_root: Path, annotation_root: Path) -> list[Sample]:
    images = _index(image_root, IMAGE_SUFFIXES)
    labels = _index(annotation_root, {".xml"})
    missing = sorted(images.keys() - labels.keys())
    extras = sorted(labels.keys() - images.keys())
    if missing or extras:
        raise ValueError(
            f"Image/annotation mismatch in {image_root}: "
            f"{len(missing)} images without XML {missing[:3]}, "
            f"{len(extras)} XML files without images {extras[:3]}"
        )
    return [Sample(path.relative_to(image_root), path, labels[key]) for key, path in images.items()]


def _lookup(samples: list[Sample]) -> dict[str, Sample]:
    lookup = {}
    for sample in samples:
        path = sample.relative_image
        lookup[path.as_posix()] = sample
        lookup[path.with_suffix("").as_posix()] = sample
    return lookup


def _find_sample(lookup: dict[str, Sample], name: str, location: Path) -> Sample:
    key = name.strip().replace("\\", "/").removeprefix("./").removeprefix("JPEGImages/")
    if key not in lookup:
        raise ValueError(f"Unknown image {name!r} in {location}. Use a path relative to JPEGImages.")
    return lookup[key]


def _read_split_lists(samples: list[Sample], split_dir: Path) -> dict[str, list[Sample]]:
    lookup = _lookup(samples)
    seen = {}
    result = {}
    for split in SPLITS:
        path = split_dir / f"{split}.txt"
        result[split] = []
        for name in path.read_text(encoding="utf-8-sig").splitlines():
            if not name.strip() or name.lstrip().startswith("#"):
                continue
            sample = _find_sample(lookup, name, path)
            if sample.relative_image in seen:
                raise ValueError(
                    f"Duplicate split-list entry {sample.relative_image} in {path}. "
                    f"Already assigned to {seen[sample.relative_image]}."
                )
            seen[sample.relative_image] = split
            result[split].append(sample)
    if len(seen) != len(samples):
        raise ValueError(f"{len(samples) - len(seen)} images are absent from the split lists in {split_dir}")
    return result


def _partition_groups(
    samples: list[Sample], csv_path: Path, seed: int
) -> tuple[dict[str, list[Sample]], dict[Path, str]]:
    lookup = _lookup(samples)
    groups = defaultdict(list)
    membership = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"image", "group"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected image,group columns in {csv_path}")
        for row in reader:
            name = row["image"] or ""
            group = (row["group"] or "").strip()
            sample = _find_sample(lookup, name, csv_path)
            if not group:
                raise ValueError(f"Missing sequence group for {name!r} in {csv_path}")
            if sample.relative_image in membership:
                raise ValueError(f"Duplicate group entry {name!r} in {csv_path}")
            groups[group].append(sample)
            membership[sample.relative_image] = group
    if len(membership) != len(samples):
        raise ValueError(f"{len(samples) - len(membership)} images are absent from {csv_path}")
    if len(groups) < len(SPLITS):
        raise ValueError("Need at least three independent sequences to create train/val/test splits")

    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda group: len(groups[group]), reverse=True)
    result = {name: [] for name in SPLITS}
    target = dict(zip(SPLITS, (0.7, 0.2, 0.1)))
    for index, group in enumerate(ordered):
        empty = [name for name in SPLITS if not result[name]]
        candidates = empty if len(ordered) - index == len(empty) else SPLITS
        best = max(candidates, key=lambda name: target[name] * len(samples) - len(result[name]))
        result[best].extend(groups[group])
    return result, membership


def _partition_frames(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    """Allocate 70/20/10 without distributing neighbouring frames one by one."""
    by_folder = defaultdict(list)
    for sample in samples:
        by_folder[sample.relative_image.parent].append(sample)

    result = {split: [] for split in SPLITS}
    randomizer = random.Random(seed)
    for folder in sorted(by_folder):
        ordered = sorted(by_folder[folder], key=lambda sample: sample.relative_image)
        train_count = round(len(ordered) * 0.7)
        val_count = round(len(ordered) * 0.2)
        sizes = dict(zip(SPLITS, (train_count, val_count, len(ordered) - train_count - val_count)))
        # Keep each split contiguous within each published folder. Folder names
        # alone are not verified video IDs, so recording-level separation cannot be assumed.
        split_order = list(SPLITS)
        randomizer.shuffle(split_order)
        offset = 0
        for split in split_order:
            result[split].extend(ordered[offset:offset + sizes[split]])
            offset += sizes[split]
    return result


def _stage_dut_archives(source: Path, extracted: Path) -> None:
    for split in SPLITS:
        archive = source / f"{split}.zip"
        with zipfile.ZipFile(archive) as package:
            seen = set()
            for member in package.infolist():
                if member.is_dir():
                    continue
                path = Path(member.filename)
                expected_dir = "xml" if path.suffix.lower() == ".xml" else "img"
                if (
                    len(path.parts) != 3 or path.parts[:2] != (split, expected_dir)
                    or path.name in {".", ".."} or ":" in path.name or "\\" in member.filename
                    or path.suffix.lower() not in IMAGE_SUFFIXES | {".xml"}
                ):
                    raise ValueError(f"Unexpected archive member in {archive}: {member.filename!r}")
                destination = extracted / path
                if destination in seen:
                    raise ValueError(f"Duplicate archive member in {archive}: {member.filename!r}")
                seen.add(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with package.open(member) as incoming, destination.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)


def _stage_image(source: Path, destination: Path, link_images: bool) -> str:
    if link_images:
        # Ultralytics may repair malformed JPEGs in place. Keep those independent of the source.
        if source.suffix.lower() in {".jpg", ".jpeg"}:
            with source.open("rb") as image:
                image.seek(-2, 2)
                link_images = image.read(2) == b"\xff\xd9"
        if link_images:
            try:
                destination.hardlink_to(source)
                return "hardlinks"
            except OSError:
                pass
    shutil.copyfile(source, destination)
    return "copies"


def _read_yolo_labels(sample: Sample) -> tuple[list[str], int]:
    with Image.open(sample.image) as image:
        width, height = image.size
    root = ET.parse(sample.annotation).getroot()
    if root.tag != "annotation":
        raise ValueError(f"Expected a VOC annotation, got {root.tag!r}")
    xml_size = (root.findtext("size/width"), root.findtext("size/height"))
    if xml_size != (None, None) and tuple(map(int, xml_size)) != (width, height):
        raise ValueError(f"XML size {xml_size} differs from image size {(width, height)}")

    labels = []
    clipped = 0
    for item in root.findall("object"):
        category = (item.findtext("name") or "").strip().casefold()
        if category not in {"uav", "drone"}:
            raise ValueError(f"Unexpected category {category!r}")
        raw = tuple(float(item.findtext(f"bndbox/{name}")) for name in ("xmin", "ymin", "xmax", "ymax"))
        if not all(map(math.isfinite, raw)):
            raise ValueError(f"Non-finite box coordinates {raw}")
        # VOC corners are 1-based inclusive. Convert to 0-based interval edges.
        xmin, ymin, xmax, ymax = raw
        edges = (xmin - 1, ymin - 1, xmax, ymax)
        bounds = (width, height, width, height)
        box = tuple(min(bound, max(0, value)) for value, bound in zip(edges, bounds))
        clipped += box != edges
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate box {raw} for image size {(width, height)}")
        cx = (x1 + x2) / (2 * width)
        cy = (y1 + y2) / (2 * height)
        w = (x2 - x1) / width
        h = (y2 - y1) / height
        labels.append(f"0 {cx:.9f} {cy:.9f} {w:.9f} {h:.9f}\n")
    return labels, clipped


def prepare_dataset(
    dataset: str,
    source: Path,
    output: Path,
    *,
    split_dir: Path | None = None,
    groups: Path | None = None,
    seed: int = 42,
    link_images: bool = False,
) -> Path:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if split_dir is not None and groups is not None:
        raise ValueError("Choose either --split-dir or --groups")
    options = {"split_dir": split_dir, "groups": groups, "seed": seed, "link_images": link_images}
    if dataset == "dut" and not all((source / s / "img").is_dir() for s in SPLITS):
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".dut-source-", dir=output.parent) as temp:
            extracted = Path(temp)
            _stage_dut_archives(source, extracted)
            return _convert_dataset(dataset, extracted, output, original_source=source, **options)
    return _convert_dataset(dataset, source, output, original_source=source, **options)


def _convert_dataset(
    dataset: str,
    source: Path,
    output: Path,
    *,
    original_source: Path,
    split_dir: Path | None,
    groups: Path | None,
    seed: int,
    link_images: bool,
) -> Path:
    membership = {}
    if dataset == "dut":
        if split_dir is not None or groups is not None:
            raise ValueError("DUT uses its published train/val/test splits")
        partitions = {s: _collect(source / s / "img", source / s / "xml") for s in SPLITS}
        split_method = "dut-published"
    elif dataset == "detfly":
        samples = _collect(source / "JPEGImages", source / "Annotations")
        if split_dir is not None:
            partitions = _read_split_lists(samples, split_dir)
            split_method = "supplied-lists"
        elif groups is not None:
            partitions, membership = _partition_groups(samples, groups, seed)
            split_method = "sequence-groups-70-20-10"
        else:
            partitions = _partition_frames(samples, seed)
            split_method = "contiguous-per-folder-70-20-10"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    for split, samples in partitions.items():
        if not samples:
            raise ValueError(f"Empty {split} split")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".convert-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        statistics = {}
        storage = {"hardlinks": 0, "copies": 0}
        with (staged / "split_members.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(("split", "image", "source_image", "sequence"))
            for split, samples in partitions.items():
                counts = dict(images=len(samples), boxes=0, empty_labels=0, clipped_boxes=0)
                for sample in sorted(samples, key=lambda item: item.relative_image):
                    image_path = Path("images", split, sample.relative_image)
                    label_path = Path("labels", split, sample.relative_image.with_suffix(".txt"))
                    try:
                        labels, clipped = _read_yolo_labels(sample)
                    except (OSError, ValueError, TypeError, ET.ParseError) as error:
                        raise ValueError(f"{sample.annotation}: {error}") from error
                    (staged / image_path).parent.mkdir(parents=True, exist_ok=True)
                    (staged / label_path).parent.mkdir(parents=True, exist_ok=True)
                    storage[_stage_image(sample.image, staged / image_path, link_images)] += 1
                    (staged / label_path).write_text("".join(labels), encoding="utf-8")
                    writer.writerow((
                        split,
                        image_path.as_posix(),
                        sample.image.relative_to(source).as_posix(),
                        membership.get(sample.relative_image, ""),
                    ))
                    counts["boxes"] += len(labels)
                    counts["empty_labels"] += not labels
                    counts["clipped_boxes"] += clipped
                statistics[split] = counts
        yaml_text = yaml.safe_dump(
            {"path": output.as_posix(), **{s: f"images/{s}" for s in SPLITS}, "names": {0: "uav"}},
            sort_keys=False,
            allow_unicode=True,
        )
        (staged / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
        metadata = {
            "dataset": dataset,
            "split_method": split_method,
            "seed": seed if dataset == "detfly" and split_dir is None else None,
            "source": str(original_source),
            "storage": storage,
            "box_conversion": "VOC one-based inclusive corners to zero-based clipped edges",
            "paper_image_count": EXPECTED_IMAGES[dataset],
            "splits": statistics,
        }
        (staged / "conversion.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        staged.rename(output)
    return output / "dataset.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("dut", "detfly"))
    parser.add_argument("--source", type=Path, help="DUT archives or extracted data. Defaults to the local project dataset.")
    parser.add_argument("--output", type=Path, help="New directory. Defaults to reproduction/datasets/<dataset>.")
    parser.add_argument("--copy-images", action="store_true", help="Copy image files instead of using hard links where possible.")
    split_mode = parser.add_mutually_exclusive_group()
    split_mode.add_argument("--split-dir", type=Path, help="Det-Fly train.txt, val.txt and test.txt directory")
    split_mode.add_argument("--groups", type=Path, help="Det-Fly CSV of JPEGImages-relative paths and sequence IDs")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the Det-Fly split")
    args = parser.parse_args()
    try:
        path = prepare_dataset(
            args.dataset, args.source or LOCAL_SOURCES[args.dataset], args.output or PREPARED_ROOT / args.dataset,
            split_dir=args.split_dir, groups=args.groups, seed=args.seed, link_images=not args.copy_images,
        )
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Dataset conversion failed: {error}\n")
    metadata = json.loads(path.with_name("conversion.json").read_text(encoding="utf-8"))
    print(path)
    print(json.dumps(metadata["splits"], ensure_ascii=False))
    count = sum(record["images"] for record in metadata["splits"].values())
    if count != metadata["paper_image_count"]:
        print(f"Source has {count} images; the reference paper reports {metadata['paper_image_count']}.")


if __name__ == "__main__":
    main()
