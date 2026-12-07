#!/bin/bash
#SBATCH --job-name=myc_committee
#SBATCH --partition=akundaje,owners,normal
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/myc_committee_%j.out
#SBATCH --error=logs/myc_committee_%j.err

set -euo pipefail
cd /scratch/users/poojaa/interpretability
ml --force purge
ml load devel math
ml load python/3.9.0 py-jupyter/1.0.0_py39 py-tensorflow/2.10.0_py39
source /home/users/poojaa/venvs/bpnet/bin/activate
export MPLBACKEND=Agg

mkdir -p logs
python run_myc_committee_integrator.py
