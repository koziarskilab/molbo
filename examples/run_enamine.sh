#!/bin/bash
#SBATCH --job-name=molbo-enamine
#SBATCH --partition=gen_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -e
source .venv/bin/activate
python -m scripts.run_bo --config-name enamine_screen "$@"
