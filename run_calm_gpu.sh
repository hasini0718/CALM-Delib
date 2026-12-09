#!/bin/bash
#SBATCH --job-name=calm_delib
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
#SBATCH --output=logs/calm_%j.out
#SBATCH --error=logs/calm_%j.err

mkdir -p logs outputs/raw outputs/summaries outputs/logs figures
PY=/home/srisaihp_iitp/.conda/envs/calm_delib/bin/python
export LD_PRELOAD="/home/srisaihp_iitp/.conda/envs/calm_delib/lib/libittnotify_stub.so"
export HF_HUB_OFFLINE=1

nvidia-smi
$PY -c "import torch; print('Python:', __import__('sys').version, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0))"
$PY -m unittest discover -s tests -v

$PY experiments/run_experiments.py --backend hf --model Qwen/Qwen2.5-3B-Instruct --cal-limit 60 --train-limit 120 --eval-limit 60 --seeds 42 43 44 --datasets gsm8k

$PY experiments/run_ablations.py --backend hf --model Qwen/Qwen2.5-3B-Instruct --dataset gsm8k --eval-limit 60 --seeds 42 43 44

$PY -m calm_delib.plots --backend hf --output figures
