#!/bin/bash
#SBATCH --job-name=calm_collect
#SBATCH --account=iitp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=logs/collect_%j.out
#SBATCH --error=logs/collect_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

PY=/home/srisaihp_iitp/.conda/envs/calm_delib/bin/python

export LD_PRELOAD="/home/srisaihp_iitp/.conda/envs/calm_delib/lib/libittnotify_stub.so"
export HF_HUB_OFFLINE=1

mkdir -p logs outputs/raw outputs/summaries

echo "===== COLLECTING CONTROLLER DATA ====="

"$PY" -m calm_delib.cli collect \
  --backend hf \
  --dataset gsm8k \
  --model Qwen/Qwen2.5-3B-Instruct \
  --split controller \
  --limit 3 \
  --seed 42 \
  --agents 3 \
  --max-rounds 2 \
  --max-new-tokens 100 \
  --calibration outputs/summaries/calibrator_pilot.json \
  --output outputs/raw/controller_pilot.jsonl

echo "===== COLLECTION COMPLETED ====="

wc -l outputs/raw/controller_pilot.jsonl
