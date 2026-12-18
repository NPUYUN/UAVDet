#!/usr/bin/env bash
# One physical GPU only. Usage: GPU=0 bash server/train_single.sh dut hhfnet
set -euo pipefail
cd "$(dirname "$0")/.."
gpu="${GPU:-0}"
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo 'GPU must be one physical card index'; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpu"
export MPLBACKEND=Agg
export YOLO_CONFIG_DIR="$PWD/.yolo-config"
dataset="${1:-dut}"
model="${2:-hhfnet}"
mkdir -p server-logs "$YOLO_CONFIG_DIR"
python server/prepare_server.py
# AMP enabled by default; retain the thesis optimizer, image size and deterministic setting.
python -u -m uavdet.experiment train --dataset "$dataset" --model "$model" \
  --device 0 --batch "${BATCH:-32}" --workers "${WORKERS:-8}" \
  --epochs 100 --patience 20 --name "${dataset}-${model}-single" \
  2>&1 | tee "server-logs/train-${dataset}-${model}-single.log"
