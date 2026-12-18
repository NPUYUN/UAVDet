#!/usr/bin/env bash
# Sequential training and full test evaluation: three models, two datasets, one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/UAVDet/env/bin:$PATH"
export MPLBACKEND=Agg
export YOLO_CONFIG_DIR="$PWD/.yolo-config"
export GPU="${GPU:-0}"
[[ "$GPU" =~ ^[0-9]+$ ]] || exit 2
export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p server-logs "$YOLO_CONFIG_DIR"
exec 9>server-logs/pipeline.lock
flock -n 9 || { echo 'A project pipeline is already running'; exit 2; }
trap 'rc=$?; printf "FAILED exit=%s time=%s\n" "$rc" "$(date -Is)" > server-logs/pipeline.state; exit "$rc"' ERR
printf 'STARTUP_CHECK time=%s\n' "$(date -Is)" > server-logs/pipeline.state
python server/prepare_server.py
python -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0))'
if python - <<'PY'
import hashlib, json, os
from pathlib import Path
report = json.loads(Path("server-logs/startup-verification.json").read_text())
assert report["passed"] and len(report["checks"]) == 6
assert report["gpu"] == int(os.environ["GPU"])
assert report["batch"] == int(os.environ.get("BATCH", "32"))
assert report["workers"] == int(os.environ.get("WORKERS", "8"))
assert report["source_sha256"] == hashlib.sha256(Path("uavdet/experiment.py").read_bytes()).hexdigest()
PY
then
  echo 'Using the completed six-group startup verification for this source and configuration.'
else
  DEVICE="$GPU" CHECK_BATCH="${BATCH:-32}" WORKERS="${WORKERS:-8}" bash server/check_all.sh
fi
python -m pip freeze > server-logs/environment.txt
for dataset in dut detfly; do
  for model in baseline repvit hhfnet; do
    name="server-${dataset}-${model}"
    [[ ! -e "runs/$name" ]] || { echo "Run already exists: $name"; exit 2; }
    printf 'TRAIN dataset=%s model=%s time=%s\n' "$dataset" "$model" "$(date -Is)" > server-logs/pipeline.state
    python -u -m uavdet.experiment train --dataset "$dataset" --model "$model" \
      --device 0 --batch "${BATCH:-32}" --workers "${WORKERS:-8}" \
      --epochs 100 --patience 20 --name "$name" \
      2>&1 | tee "server-logs/${name}-train.log"
    printf 'TEST dataset=%s model=%s time=%s\n' "$dataset" "$model" "$(date -Is)" > server-logs/pipeline.state
    python -u -m uavdet.experiment eval --dataset "$dataset" \
      --weights "runs/$name/weights/best.pt" --device 0 --batch "${TEST_BATCH:-16}" \
      --workers "${WORKERS:-8}" --name "${name}-test" \
      2>&1 | tee "server-logs/${name}-test.log"
  done
done
printf 'COMPLETED time=%s\n' "$(date -Is)" > server-logs/pipeline.state
