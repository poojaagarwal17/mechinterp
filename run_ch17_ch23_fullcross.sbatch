#!/bin/bash
#SBATCH --job-name=ch17ch23_fullcross
#SBATCH --partition=akundaje,owners
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --output=logs/ch17_ch23_fullcross_%j.out
#SBATCH --error=logs/ch17_ch23_fullcross_%j.err

set -euo pipefail

cd /scratch/users/poojaa/interpretability
mkdir -p logs
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg

jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=2400 \
  oct4_ch17_ch23_motif_vs_scramble_fullcross.ipynb

echo "done; table -> figures/oct4_ch17_ablation/motif_vs_scramble_fullcross_table.csv"
