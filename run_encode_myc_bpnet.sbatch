#!/bin/bash
#SBATCH --job-name=myc_oct4style
#SBATCH --partition=akundaje,owners,normal
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/run_encode_myc_bpnet_%j.out
#SBATCH --error=logs/run_encode_myc_bpnet_%j.err

set -euo pipefail

cd /scratch/users/poojaa/interpretability
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg

python analyze_encode_myc_bpnet.py \
  --model models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000 \
  --backgrounds data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa \
  --out results/encode_myc_ENCSR000DLZ_fold0 \
  --batch-size 2 \
  --n-bootstrap 2000

