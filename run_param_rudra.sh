#!/bin/bash
#SBATCH --job-name=calm-delib
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/slurm_%j.out
#SBATCH --error=outputs/logs/slurm_%j.err

set -euo pipefail
mkdir -p outputs/logs outputs/raw outputs/summaries figures

for CONDA_SH in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh"; do
  if [ -f "$CONDA_SH" ]; then source "$CONDA_SH"; break; fi
done
if command -v conda >/dev/null 2>&1; then conda activate calm-delib; fi

echo "=== NODE AND GPU CHECK ==="
hostname
nvidia-smi || true
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

MODEL="Qwen/Qwen2.5-3B-Instruct"
echo "=== [1/3] MAIN MULTI-SEED BENCHMARK (GSM8K + MATH) ==="
python experiments/run_experiments.py --backend hf --model "$MODEL" --datasets gsm8k math --cal-limit 100 --train-limit 200 --eval-limit 200 --seeds 42 43 44 --config configs/calm_delib.yaml
echo "=== [2/3] CONTROLLER ABLATIONS (MATH) ==="
python experiments/run_ablations.py --backend hf --model "$MODEL" --dataset math --eval-limit 200 --seeds 42 43 44 --config configs/calm_delib.yaml
echo "=== [3/3] GENERATING FINAL PUBLICATION FIGURES ==="
python calm_delib/plots.py --backend hf --output figures
echo "=== ALL PARAM RUDRA EXPERIMENTS COMPLETE ==="
