#!/usr/bin/env python3
"""Patch old/new BPNet notebooks for paired loci and distant scrambles."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAIRED = ROOT / "data/paired_bpnet_backgrounds"


OLD_SCRAMBLE_FUNCTION = '''def scrambled_motif(motif: str, rng: np.random.Generator) -> str:
    chars = list(motif.upper())
    for _ in range(100):
        rng.shuffle(chars)
        candidate = "".join(chars)
        if candidate != motif.upper():
            return candidate
    return "".join(chars)
'''

NEW_SCRAMBLE_FUNCTION = '''def hamming_distance(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError(f"Hamming distance requires equal lengths: {len(a)} != {len(b)}")
    return sum(x != y for x, y in zip(a.upper(), b.upper()))


def scrambled_motif(
    motif: str,
    rng: np.random.Generator,
    min_hamming: int = 4,
    exclude: Optional[Sequence[str]] = None,
) -> str:
    """Composition-matched shuffle at least min_hamming substitutions away."""
    motif = motif.upper()
    excluded = {x.upper() for x in (exclude or [])}
    for _ in range(10000):
        chars = list(motif)
        rng.shuffle(chars)
        candidate = "".join(chars)
        if candidate not in excluded and hamming_distance(candidate, motif) >= min_hamming:
            return candidate
    raise RuntimeError(
        f"Could not draw a unique composition-matched scramble with Hamming >= {min_hamming}"
    )


def unique_scrambled_motifs(
    motif: str,
    rng: np.random.Generator,
    n: int,
    min_hamming: int = 4,
) -> List[str]:
    """Draw n unique composition-matched controls with Hamming distance >3."""
    controls: List[str] = []
    while len(controls) < n:
        controls.append(scrambled_motif(motif, rng, min_hamming, controls))
    return controls
'''


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one occurrence, found {count}")
    return source.replace(old, new)


def patch_notebook(name: str, fasta: Path, output_dir: str, has_filter_scan: bool) -> None:
    path = ROOT / name
    notebook = json.loads(path.read_text(encoding="utf-8"))
    full_source = "\n".join("".join(c.get("source", [])) for c in notebook["cells"])
    if "def unique_scrambled_motifs(" in full_source:
        raise RuntimeError(f"{name} already appears patched")

    replacements = {
        "RUN_GC_BACKGROUND_GENERATION = True": "RUN_GC_BACKGROUND_GENERATION = False",
        "BACKGROUND_FASTA = None": f'BACKGROUND_FASTA = "{fasta.resolve()}"',
        "OUTPUT_DIR = Path(\"results/bpnet_motif_scan\")": f'OUTPUT_DIR = Path("{output_dir}")',
        "OUTPUT_DIR = Path(\"results/bpnet_motif_scan_newmodel\")": f'OUTPUT_DIR = Path("{output_dir}")',
    }

    changed = {key: 0 for key in replacements}
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if not source:
            continue
        if OLD_SCRAMBLE_FUNCTION in source:
            source = source.replace(OLD_SCRAMBLE_FUNCTION, NEW_SCRAMBLE_FUNCTION)
        for old, new in replacements.items():
            if old in source:
                source = source.replace(old, new)
                changed[old] += 1
        source = source.replace(
            "independent_scrambles = [scrambled_motif(motif, multi_rng) for _ in range(N_SCRAMBLES)]",
            "independent_scrambles = unique_scrambled_motifs(motif, multi_rng, N_SCRAMBLES)",
        )
        source = source.replace(
            "nanog_independent_scrambles = [scrambled_motif(NANOG_MOTIF, nanog_rng) for _ in range(N_SCRAMBLES)]",
            "nanog_independent_scrambles = unique_scrambled_motifs(NANOG_MOTIF, nanog_rng, N_SCRAMBLES)",
        )
        if has_filter_scan:
            source = source.replace(
                "null_sequences = [s for s in permutation_sequences if s not in {motif, rc_motif}]",
                "null_sequences = [\n"
                "    s for s in permutation_sequences\n"
                "    if s not in {motif, rc_motif} and hamming_distance(s, motif) > 3\n"
                "]",
            )
        cell["source"] = source.splitlines(True)

    if changed["RUN_GC_BACKGROUND_GENERATION = True"] != 1:
        raise RuntimeError(f"{name}: failed to patch GC-generation flag")
    if changed["BACKGROUND_FASTA = None"] != 1:
        raise RuntimeError(f"{name}: failed to patch FASTA path")
    output_changes = sum(v for k, v in changed.items() if k.startswith("OUTPUT_DIR"))
    if output_changes != 1:
        raise RuntimeError(f"{name}: failed to patch exactly one output directory")

    final_source = "\n".join("".join(c.get("source", [])) for c in notebook["cells"])
    required = [
        "RUN_GC_BACKGROUND_GENERATION = False",
        str(fasta.resolve()),
        "def unique_scrambled_motifs(",
        "unique_scrambled_motifs(motif, multi_rng, N_SCRAMBLES)",
        "unique_scrambled_motifs(NANOG_MOTIF, nanog_rng, N_SCRAMBLES)",
    ]
    if has_filter_scan:
        required.append("hamming_distance(s, motif) > 3")
    missing = [item for item in required if item not in final_source]
    if missing:
        raise RuntimeError(f"{name}: post-patch validation failed: {missing}")

    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"patched {name}")


def main() -> None:
    patch_notebook(
        "new_bpnet.ipynb",
        PAIRED / "new_bpnet_backgrounds_2114.fa",
        "results/bpnet_motif_scan_newmodel_paired_hamming_gt3",
        True,
    )
    patch_notebook(
        "bpnet.ipynb",
        PAIRED / "old_bpnet_backgrounds_1000.fa",
        "results/bpnet_motif_scan_paired_hamming_gt3",
        False,
    )


if __name__ == "__main__":
    main()
