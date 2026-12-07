#!/usr/bin/env python3
"""Create a fixed, distance-stratified set of 100 OCT4 scramble controls."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/paired_bpnet_backgrounds/oct4_far_scrambles_100.txt"
MANIFEST = ROOT / "data/paired_bpnet_backgrounds/oct4_far_scrambles_100.json"
MOTIF = "ATGCAAAT"
SEED = 18
TARGET_BY_DISTANCE = {4: 20, 5: 31, 6: 32, 7: 15, 8: 2}


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def main() -> None:
    variants = sorted({"".join(p) for p in itertools.permutations(MOTIF)})
    buckets = {
        distance: [s for s in variants if hamming(s, MOTIF) == distance]
        for distance in TARGET_BY_DISTANCE
    }
    rng = np.random.default_rng(SEED)
    selected = []
    for distance, target in TARGET_BY_DISTANCE.items():
        bucket = buckets[distance]
        if len(bucket) < target:
            raise ValueError(f"Distance {distance}: requested {target}, available {len(bucket)}")
        indices = rng.choice(len(bucket), size=target, replace=False)
        selected.extend(bucket[int(i)] for i in indices)
    rng.shuffle(selected)

    assert len(selected) == len(set(selected)) == 100
    assert all(sorted(s) == sorted(MOTIF) and hamming(s, MOTIF) > 3 for s in selected)
    OUT.write_text("\n".join(selected) + "\n", encoding="utf-8")
    manifest = {
        "motif": MOTIF,
        "seed": SEED,
        "n_controls": len(selected),
        "selection": "unique composition-matched permutations sampled without replacement within Hamming-distance strata",
        "target_by_distance": TARGET_BY_DISTANCE,
        "available_by_distance": {k: len(v) for k, v in buckets.items()},
        "controls_file": str(OUT.resolve()),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
