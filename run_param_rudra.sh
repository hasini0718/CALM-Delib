#!/bin/bash
#SBATCH --job-name=calm_delib
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/slurm_%j.out
#SBATCH --error=outputs/logs/slurm_%j.err

set -euo pipefail
mkdir -p outputs/logs outputs/raw outputs/summaries figures

export PATH="/home/srisaihp_iitp/.conda/envs/calm_delib/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== NODE AND GPU CHECK ==="
hostname
which python
nvidia-smi || true
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

MODEL="Qwen/Qwen2.5-3B-Instruct"
echo "=== [1/3] MAIN MULTI-SEED BENCHMARK (GSM8K + MATH) ==="
python experiments/run_experiments.py --backend hf --model "$MODEL" --datasets gsm8k --cal-limit 100 --train-limit 200 --eval-limit 200 --seeds 42 43 44 --config configs/calm_delib.yaml
echo "=== [2/3] CONTROLLER ABLATIONS (MATH) ==="
python experiments/run_ablations.py --backend hf --model "$MODEL" --dataset gsm8k --eval-limit 200 --seeds 42 43 44 --config configs/calm_delib.yaml
echo "=== [3/3] GENERATING FINAL PUBLICATION FIGURES ==="
python calm_delib/plots.py --backend hf --output figures
echo "=== ALL PARAM RUDRA EXPERIMENTS COMPLETE ==="
