#!/usr/bin/env bash
#SBATCH -p gpu1.1
#SBATCH -o /homes/hnakayama/realtime/job_logs/%x-%j.out
#SBATCH -e /homes/hnakayama/realtime/job_logs/%x-%j.out

set -euo pipefail

cd /homes/hnakayama/realtime
mkdir -p /homes/hnakayama/realtime/job_logs

# uv run python miru2026/run_sync.py \
#     --config miru2026/config/sync/tmp.yaml

# Faster seek-based variant:
uv run python miru2026/run_sync_faster.py --config miru2026/config/sync/faster.yaml

# sbatch miru2026/scripts/sync/run_sync.sh
# bash miru2026/scripts/sync/run_sync.sh
