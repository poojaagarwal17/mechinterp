#!/bin/bash
#SBATCH --job-name=motif_loc_smoke
#SBATCH --partition=akundaje,owners,normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/motif_loc_smoke_%j.out
#SBATCH --error=logs/motif_loc_smoke_%j.err
set -euo pipefail
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39 py-scikit-learn/1.3.2_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg

python run_motif_localization.py all --smoke --cognate MYC \
  --model models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000 \
  --out results/motif_localization_smoke_myc

python run_motif_localization.py all --smoke --cognate OCT4 \
  --model models/oct4_encsr392dga/ENCSR392DGA_split000 \
  --out results/motif_localization_smoke_oct4_new
