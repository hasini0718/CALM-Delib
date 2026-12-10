#!/bin/bash
#SBATCH --job-name=calm_extended
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/extended_%j.out
#SBATCH --error=outputs/logs/extended_%j.err

set -euo pipefail

mkdir -p outputs/logs outputs/raw outputs/summaries figures

export PATH="/home/srisaihp_iitp/.conda/envs/calm_delib/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MODEL="Qwen/Qwen2.5-3B-Instruct"

echo "===== EXTENDED CALM-DELIB BENCHMARK ====="
hostname
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

python experiments/run_experiments.py \
  --backend hf \
  --model "$MODEL" \
  --datasets gsm8k math svamp aime amc \
  --cal-limit 100 \
  --train-limit 200 \
  --eval-limit 10 \
  --seeds 42 43 44 \
  --config configs/extended_benchmarks.yaml \
  --tag extended

python experiments/run_ablations.py \
  --backend hf \
  --model "$MODEL" \
  --dataset math \
  --eval-limit 10 \
  --seeds 42 43 44 \
  --config configs/extended_benchmarks.yaml \
  --tag extended

python experiments/export_tables.py --tag extended
python calm_delib/plots.py --backend hf --tag extended --output figures_extended
python experiments/finalize_extended_report.py

echo "===== EXTENDED BENCHMARKS COMPLETE ====="
