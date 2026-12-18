"""Validate uploaded data and rewrite only the destination dataset roots."""
import argparse
import json
from pathlib import Path

import yaml

EXPECTED = {"dut": {"train": 5200, "val": 2600, "test": 2200},
            "detfly": {"train": 9290, "val": 2655, "test": 1326}}


def prepare(root, write=True):
    report = {}
    for name, counts in EXPECTED.items():
        folder = root / "datasets" / name
        config = folder / "dataset.yaml"
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        report[name] = {}
        for split, expected in counts.items():
            images = {p.relative_to(folder / "images" / split).with_suffix("")
                      for p in (folder / "images" / split).rglob("*")
                      if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
            labels = {p.relative_to(folder / "labels" / split).with_suffix("")
                      for p in (folder / "labels" / split).rglob("*.txt")}
            if len(images) != expected or images != labels:
                raise RuntimeError(f"{name}/{split}: images={len(images)}, labels={len(labels)}, expected={expected}; check missing/mismatched files")
            report[name][split] = len(images)
        if write:
            data["path"] = folder.resolve().as_posix()
            config.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check-only", action="store_true", help="Validate without rewriting dataset configs.")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, write=not args.check_only), indent=2))
