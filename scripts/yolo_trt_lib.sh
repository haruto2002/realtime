#!/usr/bin/env bash
# Shared helpers for YOLO26 TensorRT engine builds.
# Sourced by scripts/build_yolo_trt_{n,s,m,l,x}.sh — do not run directly.
#
# Wrappers must source this file via an absolute repo path, e.g.:
#   REPO="${REPO:-${SLURM_SUBMIT_DIR:-/homes/hnakayama/realtime}}"
#   source "$REPO/scripts/yolo_trt_lib.sh"
# (Slurm copies the job script to /var/spool/slurmd/... so BASH_SOURCE-based
#  relative paths will not find this file.)

REPO="${REPO:-${SLURM_SUBMIT_DIR:-/homes/hnakayama/realtime}}"
WDIR="${WDIR:-$REPO/weights/yolo26}"
DATA="${DATA:-$WDIR/hanabi_calib.yaml}"
FRACTION="${FRACTION:-0.02}"
WS="${WS:-16}"
GPU="${GPU:-0}"

engine_exists() {
  local f="$1"
  [[ -f "$f" && -s "$f" ]]
}

engine_basename() {
  basename "$1"
}

build_step() {
  local label="$1"
  local engine="$2"
  shift 2

  if engine_exists "$engine" && [[ "${FORCE:-0}" != "1" ]]; then
    echo "[skip] $(engine_basename "$engine") ($(du -h "$engine" 2>/dev/null | cut -f1))"
    return 0
  fi

  if engine_exists "$engine" && [[ "${FORCE:-0}" == "1" ]]; then
    echo "[force] rebuilding $(engine_basename "$engine")"
  else
    echo "==== [$label] -> $(engine_basename "$engine") ===="
  fi

  if ! "$@"; then
    echo "[error] command failed for $(engine_basename "$engine")" >&2
    return 1
  fi

  if ! engine_exists "$engine"; then
    echo "[error] build finished but engine missing: $engine" >&2
    return 1
  fi

  echo "[ok] $(engine_basename "$engine") ($(du -h "$engine" 2>/dev/null | cut -f1))"
}

run_export_fp16() {
  local size="$1" suffix="$2"
  shift 2
  uv run python export_yolo_trt.py --model-size "$size" "$@" \
    --name-suffix "$suffix" --device "$GPU" --workspace "$WS"
}

run_export_int8() {
  local size="$1" suffix="$2"
  shift 2
  if [[ ! -f "$DATA" ]]; then
    echo "[error] calibration yaml not found: $DATA" >&2
    return 1
  fi
  uv run python export_yolo_trt.py --model-size "$size" "$@" \
    --name-suffix "$suffix" --int8 --data "$DATA" --fraction "$FRACTION" \
    --device "$GPU" --workspace "$WS"
}

# Build all four engines for one model size (n/s/m/l/x).
build_yolo_size() {
  local SIZE="$1"
  local pt="$WDIR/yolo26${SIZE}.pt"
  local e_4k="$WDIR/yolo26${SIZE}_4K.engine"
  local e_fhd="$WDIR/yolo26${SIZE}_FHD.engine"
  local e_qfhd="$WDIR/yolo26${SIZE}_QFHD.engine"
  local e_4k_i8="$WDIR/yolo26${SIZE}_4K_int8.engine"
  local e_fhd_i8="$WDIR/yolo26${SIZE}_FHD_int8.engine"
  local e_qfhd_i8="$WDIR/yolo26${SIZE}_QFHD_int8.engine"

  cd "$REPO"
  echo "Using GPU: $GPU | size: yolo26${SIZE}"

  if [[ ! -f "$pt" ]]; then
    echo "[skip] weight missing: $(basename "$pt")"
    return 0
  fi

  local done=0
  for e in "$e_4k" "$e_fhd" "$e_qfhd" "$e_4k_i8" "$e_fhd_i8" "$e_qfhd_i8"; do
    if engine_exists "$e"; then ((done++)) || true; fi
  done
  echo "[status] $done/6 engines already present"

  build_step "yolo26${SIZE} 4K FP16" "$e_4k" \
    run_export_fp16 "$SIZE" 4K --imgsz 2176 3840

  build_step "yolo26${SIZE} FHD FP16" "$e_fhd" \
    run_export_fp16 "$SIZE" FHD --imgsz 1088 1920

  build_step "yolo26${SIZE} QFHD FP16" "$e_qfhd" \
    run_export_fp16 "$SIZE" QFHD --imgsz 544 960

  build_step "yolo26${SIZE} 4K INT8" "$e_4k_i8" \
    run_export_int8 "$SIZE" 4K --imgsz 2176 3840

  build_step "yolo26${SIZE} FHD INT8" "$e_fhd_i8" \
    run_export_int8 "$SIZE" FHD --imgsz 1088 1920

  build_step "yolo26${SIZE} QFHD INT8" "$e_qfhd_i8" \
    run_export_int8 "$SIZE" QFHD --imgsz 544 960

  echo "==== [yolo26${SIZE}] summary ===="
  for e in "$e_4k" "$e_fhd" "$e_qfhd" "$e_4k_i8" "$e_fhd_i8" "$e_qfhd_i8"; do
    if engine_exists "$e"; then
      echo "  ok  $(engine_basename "$e")"
    else
      echo "  --  $(engine_basename "$e")  (missing)"
    fi
  done
}

# Build missing QFHD TensorRT engines only (FP16 + optional INT8).
build_yolo_qfhd() {
  local SIZE="$1"
  local pt="$WDIR/yolo26${SIZE}.pt"
  local e_qfhd="$WDIR/yolo26${SIZE}_QFHD.engine"
  local e_qfhd_i8="$WDIR/yolo26${SIZE}_QFHD_int8.engine"

  cd "$REPO"
  echo "Using GPU: $GPU | size: yolo26${SIZE} QFHD"

  if [[ ! -f "$pt" ]]; then
    echo "[skip] weight missing: $(basename "$pt")"
    return 0
  fi

  build_step "yolo26${SIZE} QFHD FP16" "$e_qfhd" \
    run_export_fp16 "$SIZE" QFHD --imgsz 544 960

  if [[ "${BUILD_INT8:-0}" == "1" ]]; then
    build_step "yolo26${SIZE} QFHD INT8" "$e_qfhd_i8" \
      run_export_int8 "$SIZE" QFHD --imgsz 544 960
  fi
}

report_yolo_engines() {
  local sizes=(n s m l x)
  local total=0 present=0
  echo
  echo "Engine inventory ($WDIR):"
  for s in "${sizes[@]}"; do
    for tag in _4K _FHD _QFHD _4K_int8 _FHD_int8 _QFHD_int8; do
      local f="$WDIR/yolo26${s}${tag}.engine"
      ((total++)) || true
      if engine_exists "$f"; then
        ((present++)) || true
        printf "  %-28s %s\n" "$(basename "$f")" "$(du -h "$f" 2>/dev/null | cut -f1)"
      else
        printf "  %-28s (missing)\n" "yolo26${s}${tag}.engine"
      fi
    done
  done
  echo "Total: $present / $total engines"
}
