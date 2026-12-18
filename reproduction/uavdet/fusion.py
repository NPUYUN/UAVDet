"""Compare individual detectors, WBF, and majority-vote SBF on the same images.

WBF: Solovyev et al., doi:10.1016/j.imavis.2021.104117.
SBF: Han et al., doi:10.1038/s41598-025-96406-8.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import TQDM
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.patches import imread

from .final_weights import load_detector


def _iou(box, boxes):
    size = np.maximum(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0)
    intersection = size.prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection
    return intersection / union


def _wbf(boxes, iou, model_count):
    """Default average-confidence WBF from Solovyev et al. with equal model weights."""
    coordinates = np.empty((len(boxes), 4))
    score_sums = np.zeros(len(boxes))
    counts = np.zeros(len(boxes), dtype=int)
    cluster_count = 0
    for box in boxes:
        best = cluster_count
        if cluster_count:
            overlaps = _iou(box[:4], coordinates[:cluster_count])
            candidate = int(overlaps.argmax())
            if overlaps[candidate] > iou:
                best = candidate
        if best == cluster_count:
            coordinates[best] = box[:4]
            cluster_count += 1
        else:
            coordinates[best] = np.average(
                [coordinates[best], box[:4]], axis=0, weights=[score_sums[best], box[4]]
            )
        score_sums[best] += box[4]
        counts[best] += 1

    counts = counts[:cluster_count]
    scores = score_sums[:cluster_count] / counts * np.minimum(counts, model_count) / model_count
    return np.column_stack((coordinates[:cluster_count], scores, np.full(cluster_count, boxes[0, 5])))


def _sbf(boxes, model_ids, iou, model_count):
    """Cluster around confident seeds per Han et al. and count one vote per model."""
    fused = []
    while len(boxes):
        matched = _iou(boxes[0, :4], boxes[:, :4]) > iou
        matched[0] = True
        cluster = boxes[matched]
        # Descending score order makes the first box for each model its vote.
        first = np.unique(model_ids[matched], return_index=True)[1]
        if len(first) > model_count / 2:
            votes = cluster[first]
            weights = votes[:, 4]
            coordinates = np.average(votes[:, :4], axis=0, weights=weights)
            fused.append([*coordinates, weights.sum() / model_count, votes[0, 5]])
        boxes, model_ids = boxes[~matched], model_ids[~matched]
    return np.asarray(fused, dtype=float).reshape(-1, 6)


def fuse_boxes(predictions, method, *, iou=0.55):
    """Fuse a sequence of normalized N×6 arrays [x1, y1, x2, y2, score, class].

    Models have equal weights. Empty arrays participate in confidence scaling and
    in the SBF denominator. Inputs and outputs use the same normalized XYXY space.
    The thesis does not give a matching threshold. The default is the WBF
    reference implementation's 0.55 and is configurable.
    """
    if method not in ("wbf", "sbf") or not 0 <= iou <= 1 or not len(predictions):
        raise ValueError("Specify wbf/sbf, IoU in [0, 1], and at least one prediction array")

    model_count = len(predictions)
    boxes = np.concatenate(predictions).astype(float)
    model_ids = np.repeat(np.arange(model_count), [len(pred) for pred in predictions])
    finite = np.isfinite(boxes).all(axis=1)
    boxes[:, :4] = boxes[:, :4].clip(0, 1)
    valid = finite & (boxes[:, 4] > 0) & (boxes[:, 2:4] > boxes[:, :2]).all(axis=1)
    boxes, model_ids = boxes[valid], model_ids[valid]
    if not len(boxes):
        return boxes
    order = np.argsort(-boxes[:, 4], kind="stable")
    boxes, model_ids = boxes[order], model_ids[order]
    fused = []
    for category in np.unique(boxes[:, 5]):
        selected = boxes[:, 5] == category
        if method == "wbf":
            fused.append(_wbf(boxes[selected], iou, model_count))
        else:
            fused.append(_sbf(boxes[selected], model_ids[selected], iou, model_count))
    results = np.concatenate(fused)
    return results[np.argsort(-results[:, 4], kind="stable")]


def load_detectors(weights, names=None):
    """Load local Ultralytics detection checkpoints in the requested order."""
    paths = [Path(weight).resolve(strict=True) for weight in weights]
    if len(set(paths)) != len(paths):
        raise ValueError("Each model weight file must be supplied only once")
    detectors = []
    for path in paths:
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise ValueError(f"Expected a local .pt checkpoint: {path}")
        detector = load_detector(path)
        if detector.task != "detect":
            raise ValueError(f"Expected a detection checkpoint: {path}")
        if names is None:
            names = detector.names
        expected_names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else dict(names)
        # The supplied checkpoints call DUT's only class "drone". The local YAML uses "uav".
        aliases = ({0: "drone"}, {0: "uav"})
        if detector.names != expected_names and not (detector.names in aliases and expected_names in aliases):
            raise ValueError(f"Checkpoint classes {detector.names} do not match {expected_names}: {path}")
        detectors.append(detector)
    return detectors


def predict_boxes(model, image, *, imgsz=640, device=None, conf=0.001, iou=0.7, max_det=300):
    """Run one BGR image and return normalized detections and elapsed milliseconds."""
    started = perf_counter()
    result = model.predict(
        source=image, imgsz=imgsz, device=device, conf=conf, iou=iou, max_det=max_det, verbose=False,
    )[0]
    coordinates = result.boxes.xyxyn.cpu().numpy()
    boxes = np.column_stack((coordinates, result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()))
    return boxes, (perf_counter() - started) * 1000


class _Evaluation:
    def __init__(self):
        self.stats = defaultdict(list)
        self.times = []

    def add(self, validator, prediction, true_class, true_box, image_shape, elapsed):
        height, width = image_shape[:2]
        scale = torch.tensor([width, height, width, height])
        coordinates = torch.as_tensor(prediction[:, :4], dtype=torch.float32) * scale
        pred_class = torch.as_tensor(prediction[:, 5])
        matched = validator.match_predictions(pred_class, true_class, box_iou(true_box * scale, coordinates))
        self.stats["tp"].append(matched.numpy())
        self.stats["conf"].append(prediction[:, 4])
        self.stats["pred_cls"].append(prediction[:, 5])
        self.stats["target_cls"].append(true_class.numpy())
        self.times.append(elapsed)

    def results(self, names):
        statistics = {key: np.concatenate(values) for key, values in self.stats.items()}
        if not len(statistics["target_cls"]):
            raise ValueError("The evaluated split contains no labeled objects")
        _, _, precision, recall, f1, ap, *_ = ap_per_class(**statistics, names=names)
        mean_ms = float(np.mean(self.times))
        return {
            "precision": float(precision.mean()), "recall": float(recall.mean()), "f1": float(f1.mean()),
            "map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
            "mean_ms": mean_ms, "p95_ms": float(np.percentile(self.times, 95)), "fps": 1000 / mean_ms,
        }


def _read_image(path):
    image = imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def benchmark(args):
    data = check_det_dataset(str(args.data.resolve(strict=True)), autodownload=False)
    source = data.get(args.split)
    if not source:
        raise ValueError(f"The dataset YAML does not define a '{args.split}' split")
    dataset = YOLODataset(img_path=source, data=data, augment=False, imgsz=args.imgsz, task="detect")
    if not dataset.labels:
        raise ValueError(f"No valid images in the '{args.split}' split")
    detectors = load_detectors(args.weights, names=data["names"])
    prediction_options = {
        "imgsz": args.imgsz, "device": args.device, "conf": args.conf,
        "iou": args.nms_iou, "max_det": args.max_det,
    }
    methods = ("wbf", "sbf")
    results = [_Evaluation() for _ in range(len(detectors) + len(methods))]
    validator = DetectionValidator(save_dir=args.output.resolve().parent, args={"plots": False})

    # Exclude model initialization and first forward from measured latency.
    example = _read_image(dataset.labels[0]["im_file"])
    for detector in detectors:
        predict_boxes(detector, example, **prediction_options)
    for label in TQDM(dataset.labels, desc=f"Fusion evaluation ({args.split})"):
        image = _read_image(label["im_file"])
        true_class = torch.as_tensor(label["cls"].reshape(-1))
        true_box = xywh2xyxy(torch.as_tensor(label["bboxes"]))
        predictions, times = zip(*(predict_boxes(model, image, **prediction_options) for model in detectors))
        outputs = list(zip(predictions, times))
        for method in methods:
            started = perf_counter()
            fused = fuse_boxes(predictions, method, iou=args.fusion_iou)[:args.max_det]
            outputs.append((fused, sum(times) + (perf_counter() - started) * 1000))
        for evaluation, (prediction, elapsed) in zip(results, outputs):
            evaluation.add(validator, prediction, true_class, true_box, image.shape, elapsed)

    identifiers = [str(weight.resolve()) for weight in args.weights] + list(methods)
    settings = {
        "data": str(args.data.resolve()), "split": args.split, "images": len(dataset.labels),
        "imgsz": args.imgsz, "device": str(detectors[0].device), "candidate_conf": args.conf,
        "nms_iou": args.nms_iou, "fusion_iou": args.fusion_iou, "max_det": args.max_det,
    }
    return [
        {"method": identifier, **settings, **evaluation.results(data["names"])}
        for identifier, evaluation in zip(identifiers, results)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path, help="Local YOLO dataset YAML")
    parser.add_argument("--weights", required=True, nargs="+", type=Path, help="Two or more local .pt checkpoints")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default=None, help="CPU or CUDA index, e.g. cpu or 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--conf", type=float, default=0.001, help="Model confidence floor before fusion and AP")
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--fusion-iou", type=float, default=0.55)
    parser.add_argument("--output", type=Path, default=Path("runs/fusion.csv"))
    args = parser.parse_args()
    if len(args.weights) < 2:
        parser.error("--weights requires at least two checkpoints")
    if not all(0 <= threshold <= 1 for threshold in (args.conf, args.nms_iou, args.fusion_iou)):
        parser.error("confidence and IoU thresholds must be in [0, 1]")
    if args.imgsz < 32 or args.max_det < 1:
        parser.error("--imgsz must be at least 32 and --max-det must be positive")

    rows = benchmark(args)
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['method']}: mAP50={row['map50']:.4f}, mAP50-95={row['map50_95']:.4f}, "
              f"P={row['precision']:.4f}, R={row['recall']:.4f}, {row['mean_ms']:.2f} ms/image")
    print(f"Saved metrics to {args.output.resolve()}")


if __name__ == "__main__":
    main()
