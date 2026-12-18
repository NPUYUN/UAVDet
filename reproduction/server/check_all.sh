#!/usr/bin/env bash
# Validate all three models on both datasets; zero optimizer steps.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu="${DEVICE:-0}"
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo 'DEVICE must be one physical card index'; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpu"
export MPLBACKEND=Agg
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PWD/.yolo-config}"
mkdir -p server-logs "$YOLO_CONFIG_DIR"
python server/prepare_server.py
python -c 'import torch, torchvision, ultralytics; print("torch:", torch.__version__, "torchvision:", torchvision.__version__, "ultralytics:", ultralytics.__version__, "CUDA:", torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
python -m pip freeze > server-logs/environment.txt
nvidia-smi > server-logs/nvidia-smi.txt
for dataset in dut detfly; do
  for model in baseline repvit hhfnet; do
    python -u -m uavdet.experiment train --dataset "$dataset" --model "$model" \
      --device 0 --batch "${CHECK_BATCH:-32}" --workers "${WORKERS:-8}" \
      --check-only 2>&1 | tee "server-logs/check-${dataset}-${model}.log"
  done
done
