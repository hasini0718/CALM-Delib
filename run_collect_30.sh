#!/bin/bash
#SBATCH --job-name=calm_collect30
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/collect30_%j.out
#SBATCH --error=logs/collect30_%j.err

set -euo pipefail

mkdir -p logs outputs/raw

PY=/home/srisaihp_iitp/.conda/envs/calm_delib/bin/python
export LD_PRELOAD="/home/srisaihp_iitp/.conda/envs/calm_delib/lib/libittnotify_stub.so"
export HF_HUB_OFFLINE=1

echo "===== COLLECTING 30 CONTROLLER EXAMPLES ====="

"$PY" -m calm_delib.cli collect \
  --backend hf \
  --dataset gsm8k \
  --model Qwen/Qwen2.5-3B-Instruct \
  --split controller \
  --limit 30 \
  --seed 42 \
  --agents 3 \
  --max-rounds 2 \
  --max-new-tokens 100 \
  --calibration outputs/summaries/calibrator_pilot.json \
  --output outputs/raw/controller_30_retry.jsonl

echo "===== COLLECTION COMPLETED ====="
wc -l outputs/raw/controller_30_retry.jsonl
