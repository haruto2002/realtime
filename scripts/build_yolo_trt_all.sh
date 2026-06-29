#!/usr/bin/env bash
# Build missing YOLO26 TensorRT engines for all (or selected) sizes.
# Each size: up to 6 engines (4K/FHD/QFHD × FP16/INT8). Existing engines are skipped.
#
# Run:        bash scripts/build_yolo_trt_all.sh
# Subset:     bash scripts/build_yolo_trt_all.sh n x
# Pick GPU:   GPU=1 bash scripts/build_yolo_trt_all.sh
# Inventory:  bash scripts/build_yolo_trt_all.sh --status
# Force:      FORCE=1 bash scripts/build_yolo_trt_all.sh m
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-/homes/hnakayama/realtime}}"
cd "$REPO"
LIB="$REPO/scripts/yolo_trt_lib.sh"
if [[ ! -f "$LIB" ]]; then
  echo "error: $LIB not found (set REPO=/path/to/realtime)" >&2
  exit 1
fi
# shellcheck source=scripts/yolo_trt_lib.sh
source "$LIB"

export GPU="${GPU:-0}"

if [[ "${1:-}" == "--status" ]]; then
  report_yolo_engines
  exit 0
fi

SIZES=("$@")
if [[ ${#SIZES[@]} -eq 0 ]]; then
  SIZES=(n s m l x)
fi

echo "Using GPU: $GPU"
report_yolo_engines

for s in "${SIZES[@]}"; do
  echo
  echo "################ yolo26${s} ################"
  build_yolo_size "$s"
done

report_yolo_engines
