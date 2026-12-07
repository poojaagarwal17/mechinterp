#!/bin/bash
#SBATCH --job-name=motif_depth_trace
#SBATCH --partition=akundaje
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/motif_depth_trace_%j.out
#SBATCH --error=logs/motif_depth_trace_%j.err

set -euo pipefail
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

mkdir -p logs
python run_motif_depth_tracing.py all \
  --model models/oct4_encsr392dga/ENCSR392DGA_split000 \
  --backgrounds data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa \
  --motif-name OCT4 --motif-sequence ATGCAAAT \
  --scramble-file data/paired_bpnet_backgrounds/oct4_far_scrambles_100.txt \
  --n-scrambles 100 --out results/motif_depth_tracing_oct4_single_task

python run_motif_depth_tracing.py all \
  --model models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000 \
  --backgrounds data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa \
  --motif-name MYC --motif-sequence CACGTG \
  --scramble-file results/encode_myc_ENCSR000DLZ_fold0/myc_scrambles_100.txt \
  --n-scrambles 100 --out results/motif_depth_tracing_myc_single_task
python build_motif_depth_tracing_notebooks.py
