#!/usr/bin/env bash
#SBATCH -p gpu2
#SBATCH -o /homes/hnakayama/realtime/job_logs/%x-%j.out
#SBATCH -e /homes/hnakayama/realtime/job_logs/%x-%j.out

# Build missing TensorRT engines for YOLO26x (skips existing files).
#
# Run:  bash scripts/build_yolo_trt_x.sh
# GPU:  GPU=1 bash scripts/build_yolo_trt_x.sh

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
build_yolo_size x
