#!/usr/bin/env bash
#SBATCH -p gpu2
#SBATCH -o /homes/hnakayama/realtime/job_logs/%x-%j.out
#SBATCH -e /homes/hnakayama/realtime/job_logs/%x-%j.out

cd /homes/hnakayama/realtime

place1=$1
place2=$2

CUDA_VISIBLE_DEVICES=0 uv run python miru2026/run_edge.py \
    --cfg miru2026/config/edge/edge_trt.yaml \
    --video_dir /tsukuba-nas0/member/data/firework/yokohama/2025_0804_Yokohama/8K/${place1} \
    --results_save_dir miru2026/edge_results/${place1} \
    --log_save_path miru2026/edge_results/${place1}.log &


CUDA_VISIBLE_DEVICES=1 uv run python miru2026/run_edge.py \
    --cfg miru2026/config/edge/edge_trt.yaml \
    --video_dir /tsukuba-nas0/member/data/firework/yokohama/2025_0804_Yokohama/8K/${place2} \
    --results_save_dir miru2026/edge_results/${place2} \
    --log_save_path miru2026/edge_results/${place2}.log &

wait

# sbatch miru2026/scripts/edge/run_edge_on_two_gpu.sh Kokusaibashi WorldPorters