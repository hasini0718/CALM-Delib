#!/bin/bash
#SBATCH --job-name=calm_compare
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/compare_%j.out
#SBATCH --error=logs/compare_%j.err

set -euo pipefail

mkdir -p logs outputs/comparison

PY=/home/srisaihp_iitp/.conda/envs/calm_delib/bin/python
export LD_PRELOAD="/home/srisaihp_iitp/.conda/envs/calm_delib/lib/libittnotify_stub.so"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

COMMON="--backend hf --dataset gsm8k --split test --limit 10 --seed 42 --agents 3 --max-rounds 2 --max-new-tokens 100 --calibration outputs/summaries/calibrator_pilot.json"

echo "===== FIXED BASELINE ====="
"$PY" -m calm_delib.cli run $COMMON \
  --mode fixed \
  --output outputs/comparison/fixed_test10.jsonl

echo "===== HEURISTIC BASELINE ====="
"$PY" -m calm_delib.cli run $COMMON \
  --mode heuristic \
  --output outputs/comparison/heuristic_test10.jsonl

echo "===== LEARNED CONTROLLER ====="
"$PY" -m calm_delib.cli run $COMMON \
  --mode learned \
  --checkpoint outputs/controller_30_retry.pkl \
  --output outputs/comparison/learned_test10.jsonl

echo "===== ALL COMPARISONS COMPLETED ====="
