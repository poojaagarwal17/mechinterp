#!/bin/bash
#SBATCH --job-name=encode_bpnet_models
#SBATCH --partition=akundaje,owners,normal
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=logs/download_encode_bpnet_models_%j.out
#SBATCH --error=logs/download_encode_bpnet_models_%j.err

set -euo pipefail

workspace=/scratch/users/poojaa/interpretability
mkdir -p "$workspace/logs" "$workspace/models/encode_bpnet"

download_model() {
    experiment=$1
    annotation=$2
    file_accession=$3
    expected_md5=$4
    destination="$workspace/models/encode_bpnet/${experiment}_${annotation}"
    archive="$destination/${file_accession}.tar.gz"
    mkdir -p "$destination/extracted"
    curl -L --fail --retry 3 \
        "https://www.encodeproject.org/files/${file_accession}/@@download/${file_accession}.tar.gz" \
        -o "$archive"
    actual_md5=$(md5sum "$archive" | awk '{print $1}')
    test "$actual_md5" = "$expected_md5"
    tar -xzf "$archive" -C "$destination/extracted"
    tar -tzf "$archive" > "$destination/archive_contents.txt"
    printf '%s\t%s\t%s\t%s\n' "$experiment" "$annotation" "$file_accession" "$actual_md5" > "$destination/download_manifest.tsv"
}

download_model ENCSR000DLZ ENCSR490UCL ENCFF844AAB 776cd6ea9f3bb192ca39eb3ad6d28509
download_model ENCSR000DMA ENCSR951XAM ENCFF543PNK 72015051da5066cec1966cbe547f03c3

