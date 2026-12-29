"""Schedule the thesis experiments or the compact RepViT controls on idle GPUs."""
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LOGS = ROOT / "server-logs"

# Put the longer Det-Fly jobs near the front. Both DUT tables share the same baseline.
JOBS = [
    ("detfly", "baseline"), ("dut", "repvit-thesis"), ("dut", "hhfnet"),
    ("detfly", "repvit-thesis"), ("detfly", "hhfnet"), ("dut", "baseline"),
    ("dut", "repvit-thesis-backbone"), ("dut", "repvit-thesis-downsample"),
    ("dut", "repvit-thesis-ric"), ("dut", "hhfnet-core"),
    ("dut", "hhfnet-csf"), ("dut", "hhfnet-prfa"),
]

COMPACT_DUT_JOBS = [
    ("dut", "repvit-compact-conv"),
    ("dut", "repvit-compact-conv-gate"),
    ("dut", "repvit-compact-separable"),
    ("dut", "repvit-compact-separable-gate"),
]

BACKBONE_DUT_JOBS = [
    ("dut", "compact-c3k2"),
    ("dut", "yolo11n-repvit-p4"),
    ("dut", "yolo11n-repvit-p5"),
]

HHFNET_DUT_JOBS = [
    ("dut", "hhfnet-backbone-only"),
    ("dut", "hhfnet-neck-only"),
    ("dut", "hhfnet-prfa-csf-p3"),
    ("dut", "hhfnet-prfa-csf-p4"),
]

HHFNET_PROJECTION_JOBS = [
    ("dut", "hhfnet-proj-learn-learn"),
    ("dut", "hhfnet-proj-pad-learn"),
    ("dut", "hhfnet-proj-learn-pad"),
    ("dut", "hhfnet-proj-pad-pad"),
]

HHFNET_FEEDBACK_JOBS = [
    ("dut", "hhfnet-neck-prfa"),
    ("dut", "hhfnet-neck-prfa-detail"),
    ("dut", "hhfnet-neck-prfa-detail-csf"),
    ("dut", "hhfnet-neck-prfa-detail-cross-csf"),
]

HHFNET_BASE_JOBS = [
    ("dut", "hhfnet-base-p3-detail"),
    ("dut", "hhfnet-base-p5-local"),
    ("dut", "hhfnet-base-p5-bypass"),
    ("dut", "hhfnet-base-p5-local-p3-detail"),
]

# Schedule C and D first when fewer than four GPUs are idle.
LAYER_FUSIONS = ("hhfnet-p4-topdown", "hhfnet-p4-bottomup")
LAYER_BACKBONES = ("hhfnet-p2-wide", "hhfnet-p4-skip")
LAYER_JOBS = [("dut", name) for name in (*LAYER_FUSIONS, *LAYER_BACKBONES)]
P4_BALANCE_JOBS = [("dut", name) for name in (
    "hhfnet-neck-only", "hhfnet-p4-channel-skip", "hhfnet-p4-balance", "hhfnet-p4-channel-skip-p4-balance",
)]
P3_SAMPLING_JOBS = [("dut", name) for name in (
    "hhfnet-p3-repdown", "hhfnet-p3-bilinear", "hhfnet-p3-repdown-bilinear", "hhfnet-neck-only",
)]
REP_VIT_SCALE_JOBS = [("dut", name) for name in (
    "repvit-no-p5", "repvit", "repvit-no-p4", "repvit-no-p3",
)]
YOLO_P5_JOBS = [("dut", "baseline"), ("dut", "yolo11n-no-p5")]
REP_VIT_P4_JOBS = [("dut", "repvit-p4-backbone")]
REP_VIT_P2_JOBS = [("dut", "repvit-p2-p4")]
REP_VIT_THESIS_P2_JOBS = [("dut", "repvit-thesis-p2-p4")]
FINAL_DUT_JOBS = [("dut", "repvit-final"), ("dut", "hhfnet-final")]
MCN_DUT_JOBS = [("dut", "repvit-mcn"), ("dut", "hhfnet-mcn")]
HHFNET_MCN_V2_JOBS = [("dut", "hhfnet-mcn-v2")]
REP_VIT_PAN_JOBS = [("dut", "repvit-pan-mcn-v2"), ("dut", "repvit-pan")]
MCN_V2_MODELS = ("repvit-pan-mcn-v2", "hhfnet-mcn-v2")
RELAN_DUT_JOBS = [("dut", f"{base}-relan") for base in MCN_V2_MODELS]
A2_P4_DUT_JOBS = [("dut", f"{base}-a2-p4") for base in MCN_V2_MODELS]
A2_P4_LL_DUT_JOBS = [("dut", f"{base}-a2-p4-ll") for base in MCN_V2_MODELS]
P2_HAAR_DUT_JOBS = [("dut", f"{base}-p2-haar") for base in MCN_V2_MODELS]
P2_HAAR_NWD_DUT_JOBS = [("dut", "repvit-pan-mcn-v2-p2-haar-nwd")]
REPVIT_PATCH_JOBS = [("dut", "repvit-pan-mcn-v2-p2-haar-nwd-patch")]
MCN_DUAL_SUITES = {
    "mcn-v2-relan-dut": RELAN_DUT_JOBS,
    "mcn-v2-a2-p4-dut": A2_P4_DUT_JOBS,
    "mcn-v2-a2-p4-ll-dut": A2_P4_LL_DUT_JOBS,
    "mcn-v2-p2-haar-dut": P2_HAAR_DUT_JOBS,
    "repvit-patch-dut": REPVIT_PATCH_JOBS,
    "mcn-v2-p2-haar-nwd-dut": P2_HAAR_NWD_DUT_JOBS,
}
MCN_DUAL_BASES = {model: base
                  for jobs in (RELAN_DUT_JOBS, A2_P4_DUT_JOBS, A2_P4_LL_DUT_JOBS, P2_HAAR_DUT_JOBS)
                  for (_, model), base in zip(jobs, MCN_V2_MODELS)}
MCN_DUAL_BASES.update({m: m.removesuffix("-nwd") for _, m in P2_HAAR_NWD_DUT_JOBS})
MCN_DUAL_BASES["repvit-pan-mcn-v2-p2-haar-nwd-patch"] = "repvit-pan-mcn-v2-p2-haar-nwd"
SINGLE_TEST_JOBS = set(P2_HAAR_DUT_JOBS + P2_HAAR_NWD_DUT_JOBS + REPVIT_PATCH_JOBS)
REPVIT_P2_GUIDED_JOBS = [("dut", "repvit-pan-mcn-v2-p2-haar-nwd-patch-guided")]
MCN_DUAL_SUITES["repvit-guided-dut"] = REPVIT_P2_GUIDED_JOBS
MCN_DUAL_BASES["repvit-pan-mcn-v2-p2-haar-nwd-patch-guided"] = "repvit-pan-mcn-v2-p2-haar-nwd-patch"
SCORE_CONTROLS = {
    "repvit-pan-mcn-v2-p2-haar-nwd-patch-guided-cls": "repvit-pan-mcn-v2-p2-haar-nwd-patch-guided",
}
SCORE_DUT_JOBS = [("dut", name) for name in SCORE_CONTROLS]
MCN_DUAL_SUITES["repvit-guided-cls-dut"] = SCORE_DUT_JOBS
MCN_DUAL_BASES.update(SCORE_CONTROLS)
MAP_KEYS = ("metrics/mAP50(B)", "metrics/mAP50-95(B)")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(path)


def smi(table, fields):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{table}={fields}", "--format=csv,noheader,nounits"], text=True
    )
    return [line.split(", ") for line in output.splitlines() if line.strip()]


def idle_gpus():
    occupied = {row[0] for row in smi("compute-apps", "gpu_uuid")}
    return [idx for idx, uuid, used, util in smi("gpu", "index,uuid,memory.used,utilization.gpu")
            if uuid not in occupied and int(used) < 256 and int(util) < 5]


class GPUQueue:
    """Reserve idle devices for one phase of a job in this process."""

    def __init__(self, priority_plan=None, *, idle_checks=1):
        self.lock = Lock()
        self.idle_checks = idle_checks
        self.reserved = set()
        self.priority_states = []
        self.priority_cards = set()
        if priority_plan is not None:
            plan = json.loads(priority_plan.read_text())
            self.priority_cards.update(plan["gpus"])
            self.priority_states = [priority_plan.parent / f"{ds}-{model}.json" for ds, model in plan["jobs"]]

    @contextmanager
    def device(self, pinned=None, count=1):
        streaks = {}
        while True:
            with self.lock:
                excluded = self.reserved.copy()
                for path in self.priority_states:
                    if not path.is_file():
                        excluded.update(self.priority_cards)
                        break
                    state = json.loads(path.read_text())
                    if state["phase"] not in ("completed", "failed"):
                        excluded.update((state.get("gpu") or "").split(","))
                candidates = [g for g in idle_gpus() if g not in excluded and pinned in (None, g)]
                # A shared GPU can briefly look idle between another user's jobs.
                streaks = {g: streaks.get(g, 0) + 1 for g in candidates}
                candidates = [g for g in candidates if streaks[g] >= self.idle_checks]
                candidates.sort(key=streaks.get, reverse=True)
                if len(candidates) >= count:
                    devices = candidates[:count]
                    self.reserved.update(devices)
                    break
            time.sleep(15)
        try:
            yield ",".join(devices)
        finally:
            with self.lock:
                self.reserved.difference_update(devices)


def execute(gpu, dataset, model, seed=0, gpu_queue=None, train_cards=1, workers=4, test_cards=1):
    name = f"{dataset}-{model}" + (f"-seed{seed}" if seed else "")
    gpu_queue = gpu_queue or GPUQueue()
    state = dict(gpu=gpu, dataset=dataset, model=model, started=timestamp(), seed=seed)
    state_file = LOGS / (name + ".json")
    try:
        for phase in ("train", "test"):
            if phase == "train":
                args = ["train", "--model", model, "--epochs", "100", "--patience", "100",
                        "--batch", "32", "--seed", str(seed), "--name", name]
            else:
                args = ["eval", "--split", "test", "--weights", str(RUNS / name / "weights/best.pt"),
                        "--batch", "1", "--name", name + "-test"]
            state.update(gpu=None, phase="waiting-for-gpu", next_phase=phase, updated=timestamp())
            save(state_file, state)
            count = train_cards if phase == "train" else test_cards
            with gpu_queue.device(gpu, count) as device:
                primary = device.split(",")[0]
                env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=device,
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           MPLBACKEND="Agg", YOLO_CONFIG_DIR=str(ROOT / f".yolo-config-{primary}"))
                common = ["--dataset", dataset, "--device", device, "--workers", str(workers), "--project", str(RUNS)]
                state.update(gpu=device, phase=phase, updated=timestamp())
                state[f"{phase}_gpu"] = device
                save(state_file, state)
                with (LOGS / f"{name}-{phase}.log").open("x") as log:
                    entry = [sys.executable, "-u", "-m", "uavdet.experiment"]
                    if phase == "train" and count > 1 and model in (
                        "repvit-p4-backbone", "repvit-p2-p4", "repvit-thesis-p2-p4", "hhfnet-mcn-v2",
                        "repvit-pan", "repvit-pan-mcn-v2",
                        *MCN_DUAL_BASES,
                    ):
                        # Start each rank in the custom CLI so it builds the chosen variant.
                        entry = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
                                 f"--nproc-per-node={count}", "--module", "uavdet.experiment"]
                    command = [*entry, *args, *common]
                    print(timestamp(), "GPU", device, name, phase, flush=True)
                    subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (RUNS / name / "results.csv").open() as f:
            epochs = list(csv.DictReader(f))
        metrics = json.loads((RUNS / (name + "-test") / "metrics.json").read_text())
        if len(epochs) != 100 or metrics["split"] != "test" or not Path(metrics["weights"]).samefile(RUNS / name / "weights/best.pt"):
            raise ValueError(f"Incomplete experiment {name}")
        if dataset == "dut" and model in MCN_DUAL_BASES:
            if metrics.get("images") != 2200 or len(set(state["train_gpu"].split(","))) != 2:
                raise ValueError(f"Incomplete DUT experiment for {name}")
            if (dataset, model) in SINGLE_TEST_JOBS:
                if "," in state["test_gpu"] or metrics.get("device") != state["test_gpu"]:
                    raise ValueError(f"Expected single-GPU evaluation for {name}")
            else:
                expected = {gpu_id: 1100 for gpu_id in state["test_gpu"].split(",")}
                if len(expected) != 2 or metrics.get("images_per_gpu") != expected:
                    raise ValueError(f"Incomplete two-GPU DUT test for {name}")
        state.update(phase="completed", epochs=len(epochs), finished=timestamp(), metrics=metrics)
    except Exception as error:
        state.update(phase="failed", error=str(error), finished=timestamp())
        print(timestamp(), name, "FAILED:", error, flush=True)
    save(state_file, state)
    return state


def write_base_comparison(results, *, matched_reference=False):
    # Independent DUT test of hhfnet-neck-only, and the basic structure in thesis Table 4.3.
    reference = (85.29433, 54.34192)
    rows = [("hhfnet-neck-only (seed 0)", *reference), ("thesis Table 4.3 base", 91.76, 59.79)]
    if matched_reference:
        rows[0] = ("hhfnet-neck-only (historical seed 0)", *reference)
        control = next(r["metrics"] for r in results if r["model"] == "hhfnet-neck-only")
        reference = tuple(100 * control[k] for k in MAP_KEYS)
    for result in sorted(results, key=lambda item: item["model"]):
        metrics = result["metrics"]
        rows.append((result["model"], 100 * metrics["metrics/mAP50(B)"], 100 * metrics["metrics/mAP50-95(B)"]))
    write_map_rows(LOGS / "dut-base-test-map.csv", rows, reference)


def write_scale_comparison(results):
    scores = {r["model"]: tuple(100 * r["metrics"][key] for key in MAP_KEYS) for r in results}
    rows = [(name, *scores[name]) for name in ("repvit", "repvit-no-p5", "repvit-no-p4", "repvit-no-p3")]
    write_map_rows(LOGS / "dut-repvit-scale-test-map.csv", rows, scores["repvit"])


def write_mcn_comparison(result):
    """Report each variant against its V2 parent, plus matched P4 controls."""
    model = result["model"]
    parent = MCN_DUAL_BASES[model]
    rows = []
    references = [parent]
    if model in (f"{parent}-a2-p4", f"{parent}-a2-p4-ll"):
        references.append(f"{parent}-relan")
    if model == f"{parent}-a2-p4-ll":
        references.append(f"{parent}-a2-p4")
    for name in references:
        path = ROOT / "references" / f"{name}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        if data["split"] == "test" and data["batch"] == 1 and data["imgsz"] == 640:
            rows.append((name, *(100 * data[key] for key in MAP_KEYS)))
    if rows and rows[0][0] == parent:
        rows.append((model, *(100 * result["metrics"][key] for key in MAP_KEYS)))
        write_map_rows(LOGS / f"dut-{model}-test-map.csv", rows, rows[0][1:])
        if model == f"{parent}-a2-p4-ll" and rows[-2][0] == f"{parent}-a2-p4":
            write_map_rows(LOGS / f"dut-{model}-ll-effect.csv", rows[-2:], rows[-2][1:])


def write_map_rows(path, rows, reference):
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "mAP50_pct", "mAP50-95_pct", "delta_mAP50_pp", "delta_mAP50-95_pp"])
        for name, ap50, ap in rows:
            writer.writerow([name, f"{ap50:.5f}", f"{ap:.5f}", f"{ap50-reference[0]:+.5f}", f"{ap-reference[1]:+.5f}"])
    path.with_suffix(".tmp").replace(path)


def run_jobs(cards, schedule):
    jobs = queue.Queue()
    for job in schedule:
        jobs.put(job)

    def lane(gpu):
        results = []
        while True:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                return results
            results.append(execute(gpu, *job))

    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        return [result for lane_results in pool.map(lane, cards) for result in lane_results]


def validation_pair(weights):
    import torch
    # PyTorch needs the custom modules when loading our own training checkpoints.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    metrics = torch.load(weights, map_location="cpu", weights_only=False)["train_metrics"]
    return tuple(float(metrics[key]) for key in MAP_KEYS)


def select_candidate(names, scores, reference):
    eligible = [n for n in names if all(s > r for s, r in zip(scores[n], reference))]
    return max(eligible, key=lambda n: (scores[n][1], scores[n][0]), default=None)


def layer_followup(cards, results, reference):
    scores = {r["model"]: validation_pair(RUNS / f"dut-{r['model']}/weights/best.pt") for r in results}
    record = dict(reference_validation=reference, validation=scores, metric_order=MAP_KEYS, results=[])
    path = LOGS / "layer-followup.json"
    backbone = select_candidate(LAYER_BACKBONES, scores, reference)
    fusion = select_candidate(LAYER_FUSIONS, scores, reference)
    if backbone and fusion:
        combo = backbone + "-" + fusion.removeprefix("hhfnet-")
        save(path, dict(record, phase="combination", candidate=combo))
        extra = run_jobs(cards, [("dut", combo)])
        record["results"].extend(extra)
        if extra[0]["phase"] != "completed":
            save(path, dict(record, phase="failed"))
            return False
        scores[combo] = validation_pair(RUNS / f"dut-{combo}/weights/best.pt")
        write_base_comparison(results + extra)
    winner = select_candidate(scores, scores, reference)
    if winner is None:
        save(path, dict(record, phase="no-validation-gain"))
        return True
    save(path, dict(record, phase="paired-seeds", candidate=winner))
    paired = run_jobs(cards, [("dut", name, seed) for seed in (1, 2) for name in ("hhfnet-neck-only", winner)])
    record["results"].extend(paired)
    passed = all(r["phase"] == "completed" for r in paired)
    if passed:
        rows = []
        for seed in (1, 2):
            pair = {r["model"]: r["metrics"] for r in paired if r["seed"] == seed}
            ref, candidate = pair["hhfnet-neck-only"], pair[winner]
            rows.append(dict(seed=seed, reference_pct=[100 * ref[k] for k in MAP_KEYS],
                             candidate_pct=[100 * candidate[k] for k in MAP_KEYS],
                             delta_pp=[100 * (candidate[k] - ref[k]) for k in MAP_KEYS]))
        record["paired_test_maps"] = rows
    save(path, dict(record, phase="completed" if passed else "failed", candidate=winner))
    return passed


def main():
    import shutil
    parser = argparse.ArgumentParser(description=__doc__)
    suites = {"thesis": JOBS, "compact-dut": COMPACT_DUT_JOBS, "backbone-dut": BACKBONE_DUT_JOBS}
    suites["hhfnet-dut"] = HHFNET_DUT_JOBS
    suites["hhfnet-projection-dut"] = HHFNET_PROJECTION_JOBS
    suites["hhfnet-feedback-dut"] = HHFNET_FEEDBACK_JOBS
    suites["hhfnet-base-dut"] = HHFNET_BASE_JOBS
    suites["hhfnet-layer-dut"] = LAYER_JOBS
    suites["hhfnet-p4-balance-dut"] = P4_BALANCE_JOBS
    suites["hhfnet-p3-sampling-dut"] = P3_SAMPLING_JOBS
    suites["repvit-scales-dut"] = REP_VIT_SCALE_JOBS
    suites["yolo11n-p5-dut"] = YOLO_P5_JOBS
    suites["repvit-p4-dut"] = REP_VIT_P4_JOBS
    suites["repvit-p2-dut"] = REP_VIT_P2_JOBS
    suites["repvit-thesis-p2-dut"] = REP_VIT_THESIS_P2_JOBS
    suites["final-dut"] = FINAL_DUT_JOBS
    suites["mcn-dut"] = MCN_DUT_JOBS
    suites["hhfnet-mcn-v2-dut"] = HHFNET_MCN_V2_JOBS
    suites["repvit-pan-dut"] = REP_VIT_PAN_JOBS
    suites.update(MCN_DUAL_SUITES)
    parser.add_argument("--suite", choices=suites, default="thesis")
    parser.add_argument("--reference-weights", type=Path, help="seed-0 hhfnet-neck-only best.pt for layer selection")
    parser.add_argument("--priority-plan", type=Path, help="Give active jobs in this earlier plan first use of their GPUs")
    args = parser.parse_args()
    suite = args.suite
    schedule = suites[suite]
    paired = suite in ("final-dut", "mcn-dut")
    if suite == "hhfnet-layer-dut":
        weights = args.reference_weights or ROOT.parent / "hhfnet-dut-bd3f2f4/runs/dut-hhfnet-neck-only/weights/best.pt"
        reference = validation_pair(weights.resolve(strict=True))
    LOGS.mkdir(exist_ok=True)
    marker = LOGS / "plan.json"
    if marker.exists() or any((RUNS / (f"{ds}-{model}" + suffix)).exists()
                              for ds, model in schedule for suffix in ("", "-test")):
        raise RuntimeError("Use a new experiment directory for this batch")
    train_cards = 2 if suite in (
        "yolo11n-p5-dut", "repvit-p4-dut", "repvit-p2-dut", "repvit-thesis-p2-dut", "hhfnet-mcn-v2-dut",
        "repvit-pan-dut", *MCN_DUAL_SUITES,
    ) else 1
    # Match the original V2 baselines for the P2 upsampling ablation.
    test_cards = 2 if suite in MCN_DUAL_SUITES and not SINGLE_TEST_JOBS.issuperset(schedule) else 1
    queued = train_cards == 2 or suite in ("hhfnet-p3-sampling-dut", "repvit-scales-dut")
    if args.priority_plan and not queued:
        parser.error("--priority-plan is supported by the queued suites")
    idle_checks = 3 if suite in MCN_DUAL_SUITES else 1
    gpu_queue = GPUQueue(args.priority_plan, idle_checks=idle_checks) if queued else None
    if paired:
        # Wait for a pair, then pin each model to its own card through testing.
        print(timestamp(), "Waiting for two idle GPUs for DUT", flush=True)
        with GPUQueue().device(count=len(schedule)) as pair:
            cards = pair.split(",")
    else:
        cards = [row[0] for row in smi("gpu", "index")] if queued else idle_gpus()[:len(schedule)]
    if len(cards) < train_cards:
        raise RuntimeError(f"Need at least {train_cards} GPUs for this suite")
    for gpu in cards:
        config = ROOT / f".yolo-config-{gpu}"
        config.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / ".yolo-config/Arial.ttf", config / "Arial.ttf")
    plan = dict(started=timestamp(), gpus=cards, suite=suite, jobs=schedule, epochs=100, patience=100,
                train_batch=32, test_batch=1, seed=0, workers=4)
    if paired:
        plan.update(workers=8, train_gpus_per_job=1, test_gpus_per_job=1)
    if paired or suite in ("hhfnet-mcn-v2-dut", "repvit-pan-dut", *MCN_DUAL_SUITES):
        plan.update(pretrained=False, imgsz=640, optimizer="auto", amp=False, augment="checkpoint")
    if suite == "repvit-pan-dut":
        plan.update(max_concurrent_jobs=1, reference="repvit-pan")
    if suite in ("mcn-v2-p2-haar-nwd-dut", "repvit-patch-dut", "repvit-guided-dut"):
        plan.update(assigner="TinyNWDAssigner", nwd_scale_px=11, nwd_max_weight=0.25,
                    fade_range_px=[16, 32], references=[MCN_DUAL_BASES[m] for _, m in schedule])
    if suite == "repvit-guided-cls-dut":
        plan.update(references=SCORE_CONTROLS, assigners={
            "repvit-pan-mcn-v2-p2-haar-nwd-patch-guided-cls": "TinyNWDAssigner",
        })
    if queued:
        plan.update(gpu_selection="idle at each phase", priority_plan=str(args.priority_plan.resolve()) if args.priority_plan else None,
                    train_gpus_per_job=train_cards, test_gpus_per_job=test_cards, consecutive_idle_checks=idle_checks)
    save(marker, plan)
    if paired:
        with ThreadPoolExecutor(max_workers=len(schedule)) as pool:
            jobs = [pool.submit(execute, gpu, *job, workers=plan["workers"]) for gpu, job in zip(cards, schedule)]
            results = [job.result() for job in jobs]
    elif suite == "repvit-pan-dut":
        # One two-rank experiment at a time, even if all four cards are free.
        results = []
        for job in schedule:
            result = execute(None, *job, gpu_queue=gpu_queue, train_cards=train_cards, workers=plan["workers"])
            results.append(result)
            if result["phase"] != "completed":
                break
    elif queued:
        with ThreadPoolExecutor(max_workers=len(schedule)) as pool:
            jobs = [pool.submit(execute, None, *job, gpu_queue=gpu_queue, train_cards=train_cards,
                                test_cards=test_cards) for job in schedule]
            results = [job.result() for job in jobs]
    else:
        results = run_jobs(cards, schedule)
    passed = len(results) == len(schedule) and all(r["phase"] == "completed" for r in results)
    if passed and suite in ("hhfnet-base-dut", "hhfnet-layer-dut"):
        write_base_comparison(results)
    if passed and suite in ("hhfnet-p4-balance-dut", "hhfnet-p3-sampling-dut"):
        write_base_comparison(results, matched_reference=True)
    if passed and suite == "repvit-scales-dut":
        write_scale_comparison(results)
    if passed and suite == "repvit-pan-dut":
        scores = {r["model"]: tuple(100 * r["metrics"][key] for key in MAP_KEYS) for r in results}
        rows = [(name, *scores[name]) for name in ("repvit-pan", "repvit-pan-mcn-v2")]
        write_map_rows(LOGS / "dut-repvit-pan-test-map.csv", rows, scores["repvit-pan"])
    if suite in MCN_DUAL_SUITES:
        for result in results:
            if result["phase"] == "completed":
                write_mcn_comparison(result)
    if passed and suite == "yolo11n-p5-dut":
        scores = {r["model"]: tuple(100 * r["metrics"][key] for key in MAP_KEYS) for r in results}
        rows = [(name, *scores[name]) for name in ("baseline", "yolo11n-no-p5")]
        write_map_rows(LOGS / "dut-yolo11n-p5-test-map.csv", rows, scores["baseline"])
    if passed and suite == "hhfnet-layer-dut":
        save(LOGS / "single-layer-summary.json", dict(finished=timestamp(), passed=True, results=results))
        passed = layer_followup(cards, results, reference)
    save(LOGS / "summary.json", dict(finished=timestamp(), passed=passed, results=results))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
