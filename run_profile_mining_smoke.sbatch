#!/bin/bash
#SBATCH --job-name=prof_mine_smoke
#SBATCH --partition=akundaje,owners,normal
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/prof_mine_smoke_%j.out
#SBATCH --error=logs/prof_mine_smoke_%j.err
set -euo pipefail
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39 py-scikit-learn/1.3.2_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg

python run_profile_mining.py all --smoke \
  --model models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000 \
  --out results/profile_mining_smoke_myc
