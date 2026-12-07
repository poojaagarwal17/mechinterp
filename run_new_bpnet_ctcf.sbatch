#!/usr/bin/bash
#SBATCH --job-name=new_bpnet_ctcf
#SBATCH --output=logs/new_bpnet_ctcf.%j.out
#SBATCH --error=logs/new_bpnet_ctcf.%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=akundaje
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail
cd /scratch/users/poojaa/interpretability

module load python/3.9.0 py-tensorflow/2.10.0_py39 biology bedtools/2.27.1

export TF_CPP_MIN_LOG_LEVEL=2
export PIP_CACHE_DIR=/scratch/users/poojaa/pip_cache

python3 --version
python3 -c "import tensorflow as tf; print('TF', tf.__version__); print('GPUs', tf.config.list_physical_devices('GPU'))"

python3 -m ipykernel install --user --name bpnet_tf210_py39 \
    --display-name 'BPNet TF2.10 (py3.9, module env)'

jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=bpnet_tf210_py39 \
    --ExecutePreprocessor.timeout=13500 \
    new_bpnet.ipynb

echo "Notebook execution finished."
