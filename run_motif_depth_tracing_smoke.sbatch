#!/bin/bash
#SBATCH --job-name=depth_trace_smoke
#SBATCH --partition=akundaje
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/depth_trace_smoke_%j.out
#SBATCH --error=logs/depth_trace_smoke_%j.err
set -euo pipefail
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg
python run_motif_depth_tracing.py extract --smoke --n-scrambles 4 \
 --model models/oct4_encsr392dga/ENCSR392DGA_split000 \
 --motif-name OCT4 --motif-sequence ATGCAAAT \
 --scramble-file data/paired_bpnet_backgrounds/oct4_far_scrambles_100.txt \
 --out results/motif_depth_tracing_smoke_oct4
python run_motif_depth_tracing.py extract --smoke --n-scrambles 4 \
 --model models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000 \
 --motif-name MYC --motif-sequence CACGTG \
 --scramble-file results/encode_myc_ENCSR000DLZ_fold0/myc_scrambles_100.txt \
 --out results/motif_depth_tracing_smoke_myc
