#!/usr/bin/env bash
# Build QFHD (960x540, engine 544x960) TensorRT engines for YOLO26.
#
# Run:  bash scripts/build_yolo_trt_qfhd.sh
# All:  bash scripts/build_yolo_trt_qfhd.sh n s m l x
# INT8: BUILD_INT8=1 bash scripts/build_yolo_trt_qfhd.sh

set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$REPO"
LIB="$REPO/scripts/yolo_trt_lib.sh"
if [[ ! -f "$LIB" ]]; then
  echo "error: $LIB not found (set REPO=/path/to/realtime)" >&2
  exit 1
fi
# shellcheck source=scripts/yolo_trt_lib.sh
source "$LIB"

export GPU="${GPU:-0}"
SIZES=("$@")
if [[ ${#SIZES[@]} -eq 0 ]]; then
  SIZES=(n s m l x)
fi

echo "Using GPU: $GPU | QFHD imgsz=544x960 (FHD 1/4)"
for s in "${SIZES[@]}"; do
  echo
  echo "################ yolo26${s} QFHD ################"
  build_yolo_qfhd "$s"
done

report_yolo_engines
