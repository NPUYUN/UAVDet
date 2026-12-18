"""Archive single-model and fused predictions on local images or a saved video."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .fusion import fuse_boxes, load_detectors, predict_boxes


def video_frames(capture):
    try:
        with ThreadPoolExecutor(max_workers=1) as reader:
            next_frame = reader.submit(capture.read)
            while True:
                ok, frame = next_frame.result()
                if not ok:
                    break
                next_frame = reader.submit(capture.read)
                yield frame
    finally:
        capture.release()


def annotate(image, detections, names):
    result = image.copy()
    height, width = image.shape[:2]
    for x1, y1, x2, y2, confidence, category in detections:
        left, top, right, bottom = np.rint([x1 * width, y1 * height, x2 * width, y2 * height]).astype(int)
        cv2.rectangle(result, (left, top), (right, bottom), (80, 230, 60), 2)
        cv2.putText(
            result, f"{names[int(category)]} {confidence:.2f}", (left, max(top - 5, 13)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 230, 60), 1, cv2.LINE_AA,
        )
    return result


def detect_frame(args, models, image):
    predictions, milliseconds = [], []
    for model in models:
        boxes, elapsed = predict_boxes(
            model, image, imgsz=args.imgsz, device=args.device, conf=args.candidate_conf,
        )
        predictions.append(boxes)
        milliseconds.append(elapsed)
    fusion_ms = 0.0
    result = predictions[0]
    if args.method != "single":
        started = perf_counter()
        result = fuse_boxes(predictions, args.method, iou=args.fusion_iou)
        fusion_ms = (perf_counter() - started) * 1000
    result = result[result[:, 4] >= args.display_conf]
    return annotate(image, result, models[0].names), {
        "model_ms": milliseconds,
        "fusion_ms": fusion_ms,
        "single_model_boxes": [boxes.tolist() for boxes in predictions],
        "output_boxes": result.tolist(),
        "count": len(result),
        "mean_confidence": float(result[:, 4].mean()) if len(result) else None,
    }


def run(args):
    source = args.source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("Provide one local image or video file.")
    checkpoints = [str(path.resolve(strict=True)) for path in args.weights]
    if args.method == "single" and len(checkpoints) != 1:
        raise ValueError("Use exactly one checkpoint with --method single.")
    if args.method != "single" and len(set(checkpoints)) < 2:
        raise ValueError("Fusion requires at least two distinct checkpoints.")
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("Do not list the same checkpoint more than once.")
    models = load_detectors(checkpoints)
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "results.jsonl").open("x", encoding="utf-8") as history:
        history.write(json.dumps({
            "source": str(source), "weights": checkpoints, "method": args.method,
            "imgsz": args.imgsz, "candidate_conf": args.candidate_conf,
            "display_conf": args.display_conf, "fusion_iou": args.fusion_iou,
            "columns": ["x1", "y1", "x2", "y2", "confidence", "class"],
            "coordinates": "normalized",
        }, ensure_ascii=False) + "\n")
        if source.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}:
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read image {source}")
            annotated, record = detect_frame(args, models, image)
            ok, payload = cv2.imencode(".jpg", annotated)
            if not ok:
                raise RuntimeError("Could not encode annotated image.")
            (directory / "annotated.jpg").write_bytes(payload.tobytes())
            history.write(json.dumps({"frame": 0, **record}) + "\n")
        else:
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                capture.release()
                raise ValueError(f"Could not open video {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            writer = None
            frames = video_frames(capture)
            try:
                for index, image in enumerate(frames):
                    if writer is None:
                        height, width = image.shape[:2]
                        writer = cv2.VideoWriter(
                            str(directory / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps if fps > 0 else 30, (width, height),
                        )
                        if not writer.isOpened():
                            raise OSError("Could not create annotated.mp4.")
                    annotated, record = detect_frame(args, models, image)
                    writer.write(annotated)
                    history.write(json.dumps({"frame": index, **record}) + "\n")
                if writer is None:
                    raise ValueError("The input video had no readable frames.")
            finally:
                frames.close()
                if writer is not None:
                    writer.release()
    print(f"Results: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--weights", required=True, nargs="+", type=Path)
    parser.add_argument("--method", choices=("single", "wbf", "sbf"), default="single")
    parser.add_argument("--output", required=True, type=Path, help="New directory for archived results.")
    parser.add_argument("--device")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fusion-iou", type=float, default=0.55)
    parser.add_argument("--candidate-conf", type=float, default=0.001)
    parser.add_argument("--display-conf", type=float, default=0.25)
    args = parser.parse_args()
    if not (0 <= args.candidate_conf <= args.display_conf <= 1 and 0 < args.fusion_iou <= 1):
        parser.error("Require 0 <= candidate confidence <= display confidence <= 1 and 0 < IoU <= 1.")
    run(args)


if __name__ == "__main__":
    main()
