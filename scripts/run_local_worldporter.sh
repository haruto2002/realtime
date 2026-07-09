#!/usr/bin/env bash
# Jetson local: apt mosquitto -> aggregation -> edge
# worldporter FHD -> MQTT -> worldporter map crop video
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

AGG_LOG="${ROOT}/results/agg_run.log"
EDGE_LOG="${ROOT}/results/edge_run.log"
AGG_PID=""

cleanup() {
  if [[ -n "${AGG_PID}" ]] && kill -0 "${AGG_PID}" 2>/dev/null; then
    kill "${AGG_PID}" 2>/dev/null || true
    wait "${AGG_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

mkdir -p results

# Prefer system (apt) mosquitto; stop leftover docker broker if any.
docker rm -f mosquitto-local >/dev/null 2>&1 || true

if ! command -v mosquitto >/dev/null 2>&1; then
  echo "[err] mosquitto not found (apt package expected: sudo apt install mosquitto)"
  exit 1
fi

ensure_broker() {
  if ss -ltn 2>/dev/null | grep -q ':1883'; then
    return 0
  fi
  echo "[mqtt] nothing on :1883; starting apt mosquitto"
  if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
    sudo systemctl start mosquitto || true
  fi
  if ! ss -ltn 2>/dev/null | grep -q ':1883'; then
    # Fallback: daemonize with a local anonymous config (no root needed if port free)
    local conf="${ROOT}/scripts/mosquitto_local.conf"
    cat > "${conf}" <<'CONF'
listener 1883 127.0.0.1
allow_anonymous true
persistence false
CONF
    mosquitto -c "${conf}" -d
    sleep 0.5
  fi
}

ensure_broker
if ! ss -ltn 2>/dev/null | grep -q ':1883'; then
  echo "[err] nothing listening on :1883"
  exit 1
fi

# Identify broker process for the log line
if pgrep -x mosquitto >/dev/null 2>&1; then
  echo "[mqtt] apt/system mosquitto is listening on :1883"
else
  echo "[mqtt] something is listening on :1883"
fi

# Quick anonymous pub/sub sanity check
if command -v mosquitto_pub >/dev/null 2>&1; then
  mosquitto_pub -h 127.0.0.1 -t 'camera/_ping' -m '{"ping":1}' || {
    echo "[err] mosquitto_pub failed (anonymous publish?). Check /etc/mosquitto/conf.d/"
    exit 1
  }
fi

echo "[agg] starting aggregation -> results/worldporter_map.mp4"
uv run python run.py --cfg pipeline_jetson/config/aggregation.yaml > "${AGG_LOG}" 2>&1 &
AGG_PID=$!
sleep 3
if ! kill -0 "${AGG_PID}" 2>/dev/null; then
  echo "[err] aggregation failed; see ${AGG_LOG}"
  cat "${AGG_LOG}"
  exit 1
fi

echo "[edge] starting edge (worldporter_fhd.mp4)"
uv run python run.py --cfg pipeline_jetson/config/edge.yaml 2>&1 | tee "${EDGE_LOG}"

echo "[wait] aggregation idle flush..."
wait "${AGG_PID}" || true
AGG_PID=""

echo "[done] map video: results/worldporter_map.mp4"
ls -lh results/worldporter_map.mp4 2>/dev/null || {
  echo "[warn] output missing; agg log:"
  tail -50 "${AGG_LOG}"
  exit 1
}
ffprobe -v error -show_entries stream=width,height,nb_frames -of default=noprint_wrappers=1 \
  results/worldporter_map.mp4 2>/dev/null || true
