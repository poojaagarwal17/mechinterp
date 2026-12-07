#!/usr/bin/env python3
"""Create nested 2114-bp and 1000-bp BPNet background BEDs.

The source is the set of validated intervals actually sampled by
new_bpnet.ipynb.  Both output BEDs have the same row order and pair ID; the
1000-bp interval is the exact center crop of the corresponding 2114-bp
interval, so position sequence_length // 2 is the same genomic base.
"""

from __future__ import annotations

import json
from pathlib import Path

import pysam


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/bpnet_motif_scan_newmodel/background_intervals.json"
OUT = ROOT / "data/paired_bpnet_backgrounds"
REFERENCE = Path("/oak/stanford/groups/akundaje/refs/mm10_no_alt_analysis_set_ENCODE.fasta")


def main() -> None:
    records = json.loads(SOURCE.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    new_lines = []
    old_lines = []
    mapping_lines = [
        "pair_id\tchrom\tgenomic_center\told_start\told_end\tnew_start\tnew_end\n"
    ]
    new_fasta_lines = []
    old_fasta_lines = []
    seen = set()
    fasta = pysam.FastaFile(str(REFERENCE))
    try:
      for i, record in enumerate(records):
        chrom = str(record["chrom"])
        new_start = int(record["start"])
        new_end = int(record["end"])
        if new_end - new_start != 2114:
            raise ValueError(f"Source interval {i} is not 2114 bp: {record}")
        center = (new_start + new_end) // 2
        old_start = center - 500
        old_end = center + 500
        if not (new_start <= old_start < old_end <= new_end):
            raise AssertionError(f"Old interval is not nested at row {i}")
        key = (chrom, center)
        if key in seen:
            raise ValueError(f"Duplicate genomic center: {key}")
        seen.add(key)
        pair_id = f"bpnet_pair_{i:03d}"
        new_sequence = fasta.fetch(chrom, new_start, new_end).upper()
        old_sequence = fasta.fetch(chrom, old_start, old_end).upper()
        if len(new_sequence) != 2114 or len(old_sequence) != 1000:
            raise ValueError(f"Reference extraction failed for {pair_id}")
        if set(new_sequence) - set("ACGT") or set(old_sequence) - set("ACGT"):
            raise ValueError(f"Non-ACGT reference sequence for {pair_id}")
        if old_sequence != new_sequence[557:1557]:
            raise AssertionError(f"Old sequence is not the exact center crop for {pair_id}")
        new_lines.append(f"{chrom}\t{new_start}\t{new_end}\t{pair_id}\n")
        old_lines.append(f"{chrom}\t{old_start}\t{old_end}\t{pair_id}\n")
        new_fasta_lines.extend([f">{pair_id}|{chrom}:{new_start}-{new_end}\n", new_sequence + "\n"])
        old_fasta_lines.extend([f">{pair_id}|{chrom}:{old_start}-{old_end}\n", old_sequence + "\n"])
        mapping_lines.append(
            f"{pair_id}\t{chrom}\t{center}\t{old_start}\t{old_end}\t{new_start}\t{new_end}\n"
        )
    finally:
        fasta.close()

    (OUT / "new_bpnet_backgrounds_2114.bed").write_text("".join(new_lines), encoding="utf-8")
    (OUT / "old_bpnet_backgrounds_1000.bed").write_text("".join(old_lines), encoding="utf-8")
    (OUT / "new_bpnet_backgrounds_2114.fa").write_text("".join(new_fasta_lines), encoding="utf-8")
    (OUT / "old_bpnet_backgrounds_1000.fa").write_text("".join(old_fasta_lines), encoding="utf-8")
    (OUT / "paired_loci.tsv").write_text("".join(mapping_lines), encoding="utf-8")
    manifest = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_description": "validated intervals sampled by new_bpnet.ipynb",
        "pairs": len(records),
        "new_length": 2114,
        "old_length": 1000,
        "relationship": "old interval is the exact center crop of new interval",
        "shared_insertion_coordinate": "genomic_center; index 1057 in new and 500 in old",
        "reference_fasta": str(REFERENCE),
        "notebook_configuration": {
            "RUN_GC_BACKGROUND_GENERATION": False,
            "NUM_BACKGROUNDS": len(records),
            "BACKGROUND_BED": None,
            "new_BACKGROUND_FASTA": str((OUT / "new_bpnet_backgrounds_2114.fa").resolve()),
            "old_BACKGROUND_FASTA": str((OUT / "old_bpnet_backgrounds_1000.fa").resolve()),
            "note": "Ordered FASTA is recommended so pair IDs remain aligned row by row. BED alternatives are also supplied.",
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
