#!/usr/bin/env python3
"""Add visible paired/Hamming notes and clear outputs made by the old design."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


NOTE = '''## Paired-background comparison configuration

This notebook is configured for the controlled old-versus-new comparison. It
uses the ordered model-specific FASTA whose records share genomic centers with
the other model's FASTA. All composition-matched scramble controls are required
to have Hamming distance **greater than 3** from the canonical motif, and the
ten-control robustness sets contain unique sequences. Outputs from the earlier
unpaired/unfiltered run were cleared when this configuration was applied.
'''


def main() -> None:
    for name in ("new_bpnet.ipynb", "bpnet.ipynb"):
        path = ROOT / name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        if not any(
            "## Paired-background comparison configuration" in "".join(c.get("source", []))
            for c in notebook["cells"]
        ):
            notebook["cells"].insert(
                1,
                {"cell_type": "markdown", "metadata": {}, "source": NOTE.splitlines(True)},
            )

        assertion_added = False
        for cell in notebook["cells"]:
            source = "".join(cell.get("source", []))
            marker = "scramble = scrambled_motif(motif, rng)\n"
            assertion = (
                marker
                + "assert hamming_distance(scramble, motif) > 3\n"
                + "assert sorted(scramble) == sorted(motif)\n"
            )
            if marker in source and "assert hamming_distance(scramble, motif) > 3" not in source:
                source = source.replace(marker, assertion)
                cell["source"] = source.splitlines(True)
                assertion_added = True
            if cell.get("cell_type") == "code":
                cell["execution_count"] = None
                cell["outputs"] = []

        if not assertion_added and not any(
            "assert hamming_distance(scramble, motif) > 3" in "".join(c.get("source", []))
            for c in notebook["cells"]
        ):
            raise RuntimeError(f"Failed to add primary-control assertion to {name}")
        path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
        print(f"finalized {name}")


if __name__ == "__main__":
    main()
