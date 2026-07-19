#!/usr/bin/env bash
#SBATCH -p cpu2
#SBATCH -o /homes/hnakayama/realtime/job_logs/%x-%j.out
#SBATCH -e /homes/hnakayama/realtime/job_logs/%x-%j.out

set -euo pipefail

cd /homes/hnakayama/realtime
mkdir -p /homes/hnakayama/realtime/job_logs

start_time=$(date +%s)

uv run python miru2026/run_vis.py \
    --config miru2026/config/visualize/debug.yaml

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "実行経過時間: ${elapsed}秒"

# sbatch miru2026/scripts/visualize/debug_vis.sh
# bash miru2026/scripts/visualize/debug_vis.sh