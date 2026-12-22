"""Train, resume, and evaluate the detection models on prepared datasets."""

import argparse
import json
import os
import shutil
import tempfile
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy, deepcopy
from itertools import islice
from pathlib import Path

import torch
import yaml
from ultralytics.data.utils import check_det_dataset, img2label_paths
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.autobackend import AutoBackend

from .data import PREPARED_ROOT
from .final_weights import load_detector, read_original
from .models import CHECKPOINT_RECIPE, FINAL_VARIANTS, REP_VIT_P4_VARIANTS, VARIANTS, build_model


DEFAULT_PATIENCE = 20
STOCK_MODELS = {
    "baseline": "yolo11n.yaml",
    "yolo11n-no-p5": str(Path(__file__).with_name("yolo11n-no-p5.yaml")),
}


def shutdown_data_loader(loader):
    """Stop pin-memory threads before workers (Ultralytics 8.3.99 terminates workers first)."""
    iterator = getattr(loader, "iterator", None)
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        shutdown()


class UAVDetTrainer(DetectionTrainer):
    """Build thesis variants while retaining the default Ultralytics loop."""

    variant = "baseline"

    def setup_model(self):
        if self.variant in FINAL_VARIANTS and not self.resume and str(self.model).endswith(".pt"):
            model = read_original(self.model)
            if model.yaml["uavdet_variant"] != self.variant or model.yaml["nc"] != self.data["nc"]:
                raise ValueError("Original --init model must match the selected variant and class count")
            self.model = model.train()
            return None
        return super().setup_model()

    def check_resume(self, overrides):
        super().check_resume(overrides)
        # Ultralytics 8.3.99 restores patience from the checkpoint by default.
        if self.resume and overrides and "patience" in overrides:
            self.args.patience = overrides["patience"]

    def get_model(self, cfg=None, weights=None, verbose=True):
        variant = cfg.get("uavdet_variant", self.variant) if isinstance(cfg, dict) else self.variant
        if variant == "baseline":
            return super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        model = build_model(variant, nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model


class UAVDetValidator(DetectionValidator):
    def __call__(self, *args, **kwargs):
        try:
            result = super().__call__(*args, **kwargs)
            self.metrics.images_seen = self.seen
            return result
        finally:
            shutdown_data_loader(getattr(self, "dataloader", None))


def train(args):
    if args.resume:
        trainer = UAVDetTrainer(overrides={
            "resume": str(args.resume.resolve(strict=True)),
            **({"device": args.device} if args.device else {}),
            **({"batch": args.batch} if args.batch is not None else {}),
            **({"patience": args.patience} if args.patience is not None else {}),
        })
    else:
        if args.data is None:
            raise ValueError("Specify --data for a new training run.")
        if args.init and args.model not in ("baseline", *FINAL_VARIANTS):
            raise ValueError("--init requires baseline, repvit-final or hhfnet-final")
        if args.model in FINAL_VARIANTS and args.init:
            args.init = str(Path(args.init).resolve(strict=True))
            if not args.init.endswith(".pt"):
                raise ValueError("Final models expect an original .pt checkpoint for --init")

        variant = "baseline" if args.model in STOCK_MODELS else args.model
        overrides = {
            "model": args.init or STOCK_MODELS.get(args.model, STOCK_MODELS["baseline"]),
            "data": str(args.data.resolve(strict=True)),
            "project": str(args.project.resolve()), "name": args.name or f"{args.model}-{args.augment}",
            "device": args.device, "workers": args.workers, "imgsz": args.imgsz,
            "epochs": args.epochs, "batch": args.batch if args.batch is not None else 32,
            "seed": args.seed, "deterministic": True,
            "patience": args.patience if args.patience is not None else DEFAULT_PATIENCE,
            "optimizer": "SGD", "lr0": 0.01, "momentum": 0.937, "weight_decay": 0.0005,
            "iou": 0.7, "translate": 0.1, "scale": 0.5, "fliplr": 1.0,
            "hsv_h": 0.015 if args.augment == "hsv" else 0.0,
            "hsv_s": 0.7 if args.augment == "hsv" else 0.0,
            "hsv_v": 0.4 if args.augment == "hsv" else 0.0,
            "mosaic": float(args.augment == "mosaic"),
            "mixup": 0.2 if args.augment == "mixup" else 0.0,
            "copy_paste": 0.0, "close_mosaic": 0,
            "pretrained": bool(args.init), "amp": not args.no_amp,
            "plots": args.plots, "save_period": args.save_period,
        }
        if variant in CHECKPOINT_RECIPE:
            # Both original train_args use the same settings. Keep older controls intact.
            overrides.update(model=args.init or variant, optimizer="auto", amp=False, warmup_bias_lr=0.0,
                             patience=100 if args.patience is None else args.patience)
            if args.augment == "checkpoint":
                overrides.update(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, mosaic=1.0,
                                 close_mosaic=10, fliplr=0.5)
        if args.check_only:
            with tempfile.TemporaryDirectory(prefix="uavdet-check-") as folder:
                check_startup(args, overrides, Path(folder))
            return
        # The generated DDP child script imports its trainer class.
        # These YAML models use the importable stock trainer on every rank.
        if args.model in STOCK_MODELS and args.device and "," in args.device:
            trainer = DetectionTrainer(overrides=overrides)
        else:
            trainer = UAVDetTrainer(overrides=overrides)
            trainer.variant = variant
    try:
        trainer.train()
    finally:
        shutdown_data_loader(getattr(trainer, "train_loader", None))
        shutdown_data_loader(getattr(trainer, "test_loader", None))
    print(f"Weights directory: {trainer.save_dir / 'weights'}")


def check_startup(args, overrides, folder):
    """Check initial loss, gradients and validation without taking an optimizer step."""
    trainer = UAVDetTrainer(overrides={
        **overrides, "project": str(folder), "name": "train-check", "plots": False, "save": False,
    })
    trainer.variant = "baseline" if args.model in STOCK_MODELS else args.model
    # From pinned Ultralytics 8.3.99. Stop before its epoch loop.
    trainer._setup_train(world_size=1)

    batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
    batch_shape = list(batch["img"].shape)
    trainer.model.train()
    with torch.autocast(trainer.device.type, enabled=trainer.amp):
        loss, _ = trainer.model(batch)
        total_loss = loss.sum()
    if not torch.isfinite(total_loss).item():
        raise RuntimeError("Initial detection loss is not finite")
    loss_value = total_loss.item()
    total_loss.backward()
    gradients = [parameter.grad for parameter in trainer.model.parameters() if parameter.grad is not None]
    if not gradients or not torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all().item():
        raise RuntimeError("No gradients or non-finite gradients from the initial batch")
    trainer.model.zero_grad(set_to_none=True)
    del batch, loss, total_loss, gradients
    memory_mib = (
        round(torch.cuda.max_memory_allocated(trainer.device) / 1024**2)
        if trainer.device.type == "cuda" else None
    )

    # Check the configured test split, then pass two of its real images through
    # the same checkpoint loading, validation and reporting path as a full eval.
    test_path = trainer.data.get("test")
    if not test_path:
        raise ValueError("The dataset YAML must define a non-empty test split")
    test_set = trainer.build_dataset(test_path, mode="val", batch=1)
    if not test_set.im_files:
        raise ValueError("No valid test images were found")
    selected = test_set.im_files[:2]
    test_images = folder / "images" / "test"
    test_labels = folder / "labels" / "test"
    test_images.mkdir(parents=True)
    test_labels.mkdir(parents=True)
    for index, (image, label) in enumerate(zip(selected, img2label_paths(selected))):
        shutil.copyfile(image, test_images / f"{index}{Path(image).suffix}")
        if Path(label).is_file():
            shutil.copyfile(label, test_labels / f"{index}.txt")
    config = folder / "dataset.yaml"
    config.write_text(yaml.safe_dump({
        "path": str(folder),
        "train": trainer.data["train"],
        "val": trainer.data["val"],
        "test": str(test_images),
        "names": trainer.data["names"],
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    checkpoint = folder / "untrained.pt"
    model = deepcopy(trainer.model).cpu().float()
    model.criterion = None
    with checkpoint.open("wb") as handle:
        torch.save({"model": model}, handle)
    _, summary = evaluate(Namespace(
        weights=checkpoint, data=config, split="test", imgsz=args.imgsz, batch=1,
        device=args.device, workers=args.workers, project=folder, name="test-check", plots=False,
    ))
    shutdown_data_loader(trainer.train_loader)
    shutdown_data_loader(trainer.test_loader)
    print("Startup check: " + json.dumps({
        "model": args.model,
        "data": str(args.data.resolve()),
        "device": str(trainer.device),
        "train_images": len(trainer.train_loader.dataset),
        "validation_images": len(trainer.test_loader.dataset),
        "test_images": len(test_set),
        "test_images_evaluated": len(selected),
        "optimizer": type(trainer.optimizer).__name__,
        "early_stopping_patience": trainer.args.patience,
        "initial_loss": loss_value,
        "train_batch": batch_shape,
        "gpu_peak_allocated_mib": memory_mib,
        "test_inference_ms_per_image": summary["speed_ms_per_image"]["inference"],
        "optimizer_steps": 0,
    }, ensure_ascii=False))


@torch.inference_mode()
def _predict_one(backend, validator, batch):
    # Inference mode and the current CUDA device are thread-local.
    device = validator.device
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        image = validator.preprocess(batch.copy())["img"]
        return [p.cpu() for p in validator.postprocess(backend(image))]


@torch.inference_mode()
def evaluate_parallel(model, args, devices):
    """Keep the batch-1 rectangular loader and compute a single dataset-wide AP."""
    collector = UAVDetValidator(args=dict(
        data=str(args.data.resolve(strict=True)), split=args.split, imgsz=args.imgsz,
        batch=1, workers=args.workers, rect=True, half=False, iou=0.7, plots=False,
        project=str(args.project.resolve()), name=args.name, mode="val", task="detect",
    ))
    collector.training = False
    collector.device = torch.device("cpu")
    collector.data = check_det_dataset(collector.args.data, autodownload=False)
    collector.stride = max(int(model.stride.max()), 32)
    collector.init_metrics(model)
    workers = []
    for device in devices:
        validator = copy(collector)
        validator.device = device
        backend = AutoBackend(weights=deepcopy(model), device=device, fp16=False, verbose=False).eval()
        backend.warmup(imgsz=(1, 3, args.imgsz, args.imgsz))
        workers.append((backend, validator))
    counts = [0] * len(devices)
    loader = collector.get_dataloader(collector.data[args.split], 1)
    try:
        iterator = iter(loader)
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            while batches := list(islice(iterator, len(devices))):
                futures = [pool.submit(_predict_one, *worker, batch)
                           for worker, batch in zip(workers, batches)]
                # Preserve original order, including confidence ties and an odd final image.
                for i, (batch, future) in enumerate(zip(batches, futures)):
                    collector.update_metrics(future.result(), batch)
                    counts[i] += 1
                if collector.seen % 200 == 0 or collector.seen == len(loader.dataset):
                    print(f"{args.split}: {collector.seen}/{len(loader.dataset)} images, per device {counts}")
        if collector.seen != len(loader.dataset) or sum(counts) != collector.seen:
            raise RuntimeError("Incomplete parallel evaluation")
        collector.get_stats()
        return collector.metrics, counts
    finally:
        shutdown_data_loader(loader)


def evaluate(args):
    checkpoint = args.weights.resolve(strict=True)
    model = load_detector(checkpoint)
    parameters = sum(parameter.numel() for parameter in model.model.parameters())
    extra = {}
    if args.device and "," in args.device:
        ids = args.device.split(",")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != args.device or torch.cuda.device_count() != len(ids):
            raise RuntimeError("Expected exactly the selected CUDA devices to be visible")
        devices = [torch.device("cuda", i) for i in range(len(ids))]
        metrics, counts = evaluate_parallel(model.model, args, devices)
        extra = {"images_per_gpu": dict(zip(ids, counts)), "images": sum(counts)}
        speed = {}  # Parallel throughput cannot be reported as single-image latency.
    else:
        metrics = model.val(
            validator=UAVDetValidator,
            data=str(args.data.resolve(strict=True)), split=args.split, imgsz=args.imgsz,
            batch=args.batch, device=args.device, workers=args.workers, iou=0.7,
            project=str(args.project.resolve()), name=args.name, plots=args.plots,
        )
        extra["images"] = int(metrics.images_seen)
        speed = {stage: float(value) for stage, value in metrics.speed.items()}
    pipeline_ms = sum(speed.get(stage, 0.0) for stage in ("preprocess", "inference", "postprocess"))
    summary = {
        "weights": str(checkpoint),
        "data": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": str(args.device or "auto"),
        "parameters": parameters,
        **extra,
        "checkpoint_mb": checkpoint.stat().st_size / 1_000_000,
        **{key: float(value) for key, value in metrics.results_dict.items()},
        "speed_ms_per_image": speed,
        "inference_fps": 1000 / speed["inference"] if speed.get("inference", 0) > 0 else None,
        "pipeline_fps": 1000 / pipeline_ms if pipeline_ms > 0 else None,
    }
    report = metrics.save_dir / "metrics.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return report, summary


def report_evaluation(args):
    report, _ = evaluate(args)
    print(f"Metrics: {report}")


def common_options(parser):
    dataset_input = parser.add_mutually_exclusive_group()
    dataset_input.add_argument("--data", type=Path, help="Prepared Ultralytics dataset YAML.")
    dataset_input.add_argument("--dataset", choices=("dut", "detfly"), help="Use a locally prepared thesis dataset.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", help="Device, e.g. 0, cpu or 0,1 for DDP training or parallel evaluation.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name")
    parser.add_argument("--plots", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    training = actions.add_parser("train")
    common_options(training)
    training.add_argument("--model", choices=sorted({*STOCK_MODELS, *VARIANTS}), default="baseline")
    training.add_argument("--init", help="Baseline YAML/weights or original .pt for the corresponding final model.")
    training.add_argument("--resume", type=Path, help="Unfinished training checkpoint.")
    training.add_argument("--batch", type=int)
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument(
        "--patience", type=int,
        help=f"Patience (final and MCN models 100, others {DEFAULT_PATIENCE}, 0 disables).",
    )
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--save-period", type=int, default=-1)
    training.add_argument("--no-amp", action="store_true")
    training.add_argument("--check-only", action="store_true", help="Check trainer setup and two test images without updating model weights.")
    training.add_argument("--augment", choices=("thesis", "hsv", "mosaic", "mixup", "checkpoint"))
    training.set_defaults(run=train)

    assessment = actions.add_parser("eval")
    common_options(assessment)
    assessment.add_argument("--weights", type=Path, required=True)
    assessment.add_argument("--split", choices=("val", "test"), default="test")
    assessment.add_argument("--batch", type=int, default=1)
    assessment.set_defaults(run=report_evaluation, name="evaluation")
    args = parser.parse_args()
    if args.action == "train":
        if args.augment is None:
            args.augment = "checkpoint" if args.model in CHECKPOINT_RECIPE else "thesis"
        if args.augment == "checkpoint" and args.model not in CHECKPOINT_RECIPE:
            parser.error("checkpoint augmentation requires a final or MCN model")
        if args.resume and args.init:
            parser.error("choose --init or --resume")
    if args.dataset:
        args.data = PREPARED_ROOT / args.dataset / "dataset.yaml"
    if args.action == "train" and args.patience is not None and args.patience < 0:
        parser.error("--patience must be zero or positive")
    if args.action == "train" and args.resume and args.check_only:
        parser.error("--check-only starts a fresh model and cannot be combined with --resume")
    if args.action == "eval" or not args.resume:
        if args.data is None:
            parser.error("specify --dataset or --data")
        if not args.data.is_file():
            parser.error(f"dataset YAML not found: {args.data}. Run python -m uavdet.data first.")
    if args.device and "," in args.device:
        devices = args.device.split(",")
        if not all(i.isdecimal() for i in devices) or len(set(devices)) != len(devices):
            parser.error("--device must list distinct GPU indices")
        if args.action == "eval":
            if args.batch != 1 or args.plots:
                parser.error("parallel evaluation requires --batch 1 without --plots")
            if torch.cuda.is_initialized() and os.environ.get("CUDA_VISIBLE_DEVICES") != args.device:
                parser.error("CUDA already initialized with a different device list")
            os.environ["CUDA_VISIBLE_DEVICES"] = args.device
            return args.run(args)
        if args.resume or args.check_only:
            parser.error("multi-GPU is supported for fresh model training")
        custom_ddp = args.model in REP_VIT_P4_VARIANTS + CHECKPOINT_RECIPE and "LOCAL_RANK" in os.environ
        if args.model not in STOCK_MODELS and not custom_ddp:
            parser.error("launch a supported custom variant with torch.distributed.run")
        batch = args.batch if args.batch is not None else 32
        if batch <= 0 or batch % len(devices):
            parser.error("--batch must be positive and divisible by the number of GPUs")
    args.run(args)


if __name__ == "__main__":
    main()
