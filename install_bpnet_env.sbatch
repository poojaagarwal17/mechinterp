#!/usr/bin/bash
#SBATCH --job-name=install_bpnet_env
#SBATCH --output=logs/install_bpnet_env.%j.out
#SBATCH --error=logs/install_bpnet_env.%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

MINIFORGE_INSTALLER=/tmp/Miniforge3-26.7.2-0-Linux-x86_64.sh
MINIFORGE_PREFIX=/home/groups/akundaje/poojaa/miniforge3
BPNET_PREFIX=/home/groups/akundaje/poojaa/envs/bpnet
CONDA_PKGS_DIRS=/scratch/groups/akundaje/poojaa/conda_pkgs
PIP_CACHE_DIR=/scratch/groups/akundaje/poojaa/pip_cache
XDG_CACHE_HOME=/scratch/groups/akundaje/poojaa/xdg_cache

export CONDA_PKGS_DIRS PIP_CACHE_DIR XDG_CACHE_HOME

mkdir -p \
    /home/groups/akundaje/poojaa/envs \
    "$CONDA_PKGS_DIRS" \
    "$PIP_CACHE_DIR" \
    "$XDG_CACHE_HOME"

if [[ ! -x "$MINIFORGE_PREFIX/bin/conda" ]]; then
    actual_sha=$(sha256sum "$MINIFORGE_INSTALLER" | awk '{print $1}')
    expected_sha=281b0ac7d550802efc81af633225a5e6116d29ae72f3ab4eae7168c3931a4c05
    if [[ "$actual_sha" != "$expected_sha" ]]; then
        echo "Miniforge checksum mismatch: $actual_sha" >&2
        exit 1
    fi
    bash "$MINIFORGE_INSTALLER" -b -p "$MINIFORGE_PREFIX"
fi

"$MINIFORGE_PREFIX/bin/conda" config --system --set channel_priority strict

"$MINIFORGE_PREFIX/bin/mamba" create -y -p "$BPNET_PREFIX" \
    -c conda-forge -c bioconda \
    python=3.7 pip ipykernel \
    bedtools=2.30.0 samtools=1.19.2 bamtools=2.5.2

"$BPNET_PREFIX/bin/python" -m pip install \
    'git+https://github.com/kundajelab/bpnet.git'

"$BPNET_PREFIX/bin/python" -m ipykernel install --user \
    --name bpnet \
    --display-name 'BPNet (Python 3.7)'

"$BPNET_PREFIX/bin/python" --version
"$BPNET_PREFIX/bin/python" -c \
    'import tensorflow as tf; print("TensorFlow", tf.__version__)'
"$BPNET_PREFIX/bin/bpnet-gc-reference" --help
"$BPNET_PREFIX/bin/bpnet-gc-background" --help

echo "BPNET_ENV=$BPNET_PREFIX"
