#!/bin/bash
#SBATCH --job-name=calm_pilot
#SBATCH --account=iitp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/calm_pilot_%j.out
#SBATCH --error=logs/calm_pilot_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

PY=/home/srisaihp_iitp/.conda/envs/calm_delib/bin/python

export LD_PRELOAD="/home/srisaihp_iitp/.conda/envs/calm_delib/lib/libittnotify_stub.so"
export HF_HUB_OFFLINE=1

mkdir -p logs outputs/raw outputs/summaries outputs/logs figures

echo "===== GPU CHECK ====="
nvidia-smi

"$PY" -c "import torch; print('Python:', __import__('sys').version); print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE'); assert torch.cuda.is_available()"

echo "===== UNIT TESTS ====="
"$PY" -m unittest discover -s tests -v

echo "===== CALIBRATION ====="
"$PY" -m calm_delib.cli calibrate \
  --backend hf \
  --dataset gsm8k \
  --model Qwen/Qwen2.5-3B-Instruct \
  --split calibration \
  --limit 2 \
  --agents 3 \
  --max-rounds 2 \
  --max-new-tokens 100 \
  --calibration outputs/summaries/calibrator_pilot.json \
  --output outputs/raw/calibration_pilot.jsonl

echo "===== GSM8K TEST EVALUATION ====="
"$PY" -m calm_delib.cli run \
  --backend hf \
  --dataset gsm8k \
  --model Qwen/Qwen2.5-3B-Instruct \
  --split test \
  --mode heuristic \
  --limit 2 \
  --agents 3 \
  --max-rounds 2 \
  --max-new-tokens 100 \
  --calibration outputs/summaries/calibrator_pilot.json \
  --output outputs/raw/test_pilot.jsonl

echo "===== PILOT COMPLETED ====="
echo "Calibration: outputs/raw/calibration_pilot.jsonl"
echo "Test results: outputs/raw/test_pilot.jsonl"
echo "Calibrator: outputs/summaries/calibrator_pilot.json"
