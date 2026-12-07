#!/usr/bin/env python3
"""Calibrate full and partial OCT4 filter detectors for old and new BPNet.

Generalizes the new-model-only fragment/subset scan (from
``experiment1b_oct4_sequence_preference.ipynb``) to BOTH the legacy old BPNet
(``conv1d_1``) and the new TF-Atlas BPNet (``main_conv_0``), over ALL 64
first-layer channels, and adds a cross-filter Benjamini-Hochberg FDR so that
"this channel encodes a (piece of) OCT4" becomes a principled call rather than a
hand-picked hypothesis.

For every channel it scores, via per-position base-centered cosine maximized over
all valid filter offsets and both strands:
  * the full motif (ATGCAAAT),
  * every contiguous and gapped subset of 2..8 motif positions,
and ranks OCT4's best score against the 839 composition-matched permutations of
the motif (the same 840-variant null used in experiment 1B). This is weight-only
analysis: no model inference, no GPU.

Outputs (results/partial_motif_detectors/):
  {old,new}_filter_fragment_calibrated.csv  one row per channel x category
  {old,new}_channel_summary.csv             one row per channel (full + best fragment + q)
  calibration_metadata.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from experiment1_common import one_hot, variants
from correlate_oct4_first_layer_filters import load_model_compat

BASES = "ACGT"
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}
DEFAULT_MOTIF = "ATGCAAAT"

# Category bookkeeping (ported verbatim from experiment1b_oct4_sequence_preference.ipynb).
CATEGORIES = ["full_motif", "contiguous", "gapped", "all_subsets"] + [f"k{k}" for k in range(2, 9)]
# Fragment family used for the principled partial-detector call: fixed-length subsets of
# length 3..7 (each k category already maximizes over both contiguous and gapped masks of
# that length). all_subsets is excluded because letting the null maximize over *every*
# subset dilutes OCT4's rank; k2 is excluded to avoid trivial dimers; k8 is excluded
# because it IS the full motif (handled by the full_motif test).
FRAGMENT_CATEGORIES = [f"k{k}" for k in range(3, 8)]


def normal_sf(z: float) -> float:
    """One-sided upper-tail probability of the standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def build_masks(motif_len: int) -> list[dict]:
    masks = []
    for k in range(2, motif_len + 1):
        for selected in combinations(range(motif_len), k):
            selected = np.asarray(selected, dtype=int)
            span = int(selected[-1] - selected[0] + 1)
            masks.append(
                dict(
                    k=k,
                    selected=selected,
                    relative=selected - selected[0],
                    span=span,
                    contiguous=bool(span == k),
                    mask="".join("1" if i in set(selected) else "0" for i in range(motif_len)),
                )
            )
    return masks


def categories_for(mask: dict) -> list[str]:
    out = [f"k{mask['k']}", "all_subsets"]
    out.append("contiguous" if mask["contiguous"] else "gapped")
    if mask["k"] == 8:
        out.append("full_motif")
    return out


def extract_first_layer_kernel(model_path: Path, layer_name: str) -> np.ndarray:
    print(f"Loading {model_path} -> {layer_name}")
    model = load_model_compat(Path(model_path))
    kernel = np.asarray(model.get_layer(layer_name).get_weights()[0], dtype=np.float64)
    if kernel.ndim != 3 or kernel.shape[1] != 4:
        raise ValueError(f"Expected [width, 4, channels], found {kernel.shape}")
    result = kernel.copy()
    del model, kernel
    keras.backend.clear_session()
    gc.collect()
    return result


def scan_channel(
    channel: int,
    filter_centered: np.ndarray,
    width: int,
    masks: list[dict],
    sequences: list[str],
    sequence_centered: np.ndarray,
    rc_centered: np.ndarray,
    oct4_index: int,
) -> list[dict]:
    """Per-category OCT4 best cosine and its percentile/p among the null variants."""
    n = len(sequences)
    best = {cat: np.full(n, -np.inf, dtype=np.float32) for cat in CATEGORIES}
    meta = {cat: dict(score=-np.inf) for cat in CATEGORIES}
    filt = filter_centered[:, :, channel]
    for mask in masks:
        sel, rel, span = mask["selected"], mask["relative"], mask["span"]
        for strand, Xall in [("+", sequence_centered), ("-", rc_centered)]:
            X = Xall[:, sel, :].reshape(n, -1)
            xnorm = np.linalg.norm(X, axis=1)
            for offset in range(width - span + 1):
                F = filt[offset + rel, :].reshape(-1)
                fnorm = np.linalg.norm(F)
                denom = xnorm * fnorm
                score = np.divide(X @ F, denom, out=np.full(n, np.nan), where=denom > 0)
                for cat in categories_for(mask):
                    best[cat] = np.fmax(best[cat], score)
                    observed = float(score[oct4_index])
                    if observed > meta[cat]["score"]:
                        if strand == "-":
                            oriented = "".join(COMPLEMENT[b] for b in sequences[oct4_index][::-1])
                        else:
                            oriented = sequences[oct4_index]
                        meta[cat] = dict(
                            score=observed,
                            mask=mask["mask"],
                            k=mask["k"],
                            span=span,
                            motif_positions=",".join(str(int(i + 1)) for i in sel),
                            selected_bases="".join(oriented[int(i)] for i in sel),
                            filter_offset=offset,
                            strand=strand,
                        )
    rows = []
    for cat in CATEGORIES:
        values = best[cat]
        obs = float(values[oct4_index])
        null = np.delete(values, oct4_index)
        null_mean = float(null.mean())
        null_sd = float(null.std(ddof=1))
        z = (obs - null_mean) / null_sd if null_sd > 0 else np.inf
        # Parametric (normal-tail) p gives resolution below the 1/840 empirical floor so
        # Benjamini-Hochberg can separate channels; the empirical values are kept as a
        # distribution-free companion.
        p_param = normal_sf(z) if np.isfinite(z) else 0.0
        rows.append(
            dict(
                channel=channel,
                category=cat,
                correlation=obs,
                empirical_percentile=100 * ((null < obs).sum() + 0.5 * (null == obs).sum()) / len(null),
                empirical_p=(1 + (null >= obs).sum()) / (1 + len(null)),
                null_mean=null_mean,
                null_sd=null_sd,
                z_score=z,
                p_param=p_param,
                **{k: v for k, v in meta[cat].items() if k != "score"},
            )
        )
    return rows


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """BH step-up q-values; order-preserving, monotone."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]  # enforce monotonicity from the largest p
    out = np.empty(m, dtype=float)
    out[order] = np.clip(q, 0, 1)
    return out


def scan_model(
    model_name: str,
    model_path: Path,
    layer_name: str,
    masks: list[dict],
    sequences: list[str],
    sequence_centered: np.ndarray,
    rc_centered: np.ndarray,
    oct4_index: int,
) -> pd.DataFrame:
    kernel = extract_first_layer_kernel(model_path, layer_name)
    width, _, n_channels = kernel.shape
    filter_centered = kernel - kernel.mean(axis=1, keepdims=True)
    print(f"  {model_name}: kernel {kernel.shape}; scanning {n_channels} channels")
    rows = []
    for channel in range(n_channels):
        rows.extend(
            scan_channel(
                channel, filter_centered, width, masks,
                sequences, sequence_centered, rc_centered, oct4_index,
            )
        )
    df = pd.DataFrame(rows)
    df.insert(0, "model", model_name)
    df.insert(1, "layer", layer_name)

    # Best fragment per channel = the fixed length (k3..k7) at which OCT4 ranks highest
    # vs the composition-matched null (min parametric p across lengths).
    frag_rows = df[df.category.isin(FRAGMENT_CATEGORIES)].copy()
    best_frag = frag_rows.loc[frag_rows.groupby("channel")["p_param"].idxmin()].set_index("channel")

    # Cross-filter Benjamini-Hochberg (per model, across the 64 channels) on the full-motif
    # p and on each channel's best-fragment p.
    full = df[df.category == "full_motif"].set_index("channel")
    full_q = dict(zip(full.index, benjamini_hochberg(full.p_param.to_numpy())))
    frag_q = dict(zip(best_frag.index, benjamini_hochberg(best_frag.p_param.to_numpy())))
    df["full_motif_q"] = df.channel.map(full_q)
    df["best_fragment_q"] = df.channel.map(frag_q)
    best_frag["best_fragment_q"] = best_frag.index.map(frag_q)

    df.attrs["best_fragment"] = best_frag  # stash for the summary writer
    del kernel, filter_centered
    gc.collect()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-model", type=Path, default=Path("bpnet.model.h5"))
    parser.add_argument(
        "--new-model", type=Path, default=Path("models/oct4_encsr392dga/ENCSR392DGA_split000")
    )
    parser.add_argument("--old-layer", default="conv1d_1")
    parser.add_argument("--new-layer", default="main_conv_0")
    parser.add_argument("--motif", default=DEFAULT_MOTIF)
    parser.add_argument("--out", type=Path, default=Path("results/partial_motif_detectors"))
    args = parser.parse_args()

    motif = args.motif.upper()
    if any(b not in BASES for b in motif):
        raise ValueError("motif must contain only A/C/G/T")
    args.out.mkdir(parents=True, exist_ok=True)

    # Composition-matched null (model independent): all distinct permutations of the motif.
    sequences = variants(motif)
    oct4_index = sequences.index(motif)
    sequence_oh = one_hot(sequences).astype(np.float64)
    sequence_centered = sequence_oh - sequence_oh.mean(axis=2, keepdims=True)
    rc_centered = sequence_centered[:, ::-1, ::-1]
    masks = build_masks(len(motif))
    print(
        f"motif={motif} null_variants={len(sequences)} oct4_index={oct4_index} "
        f"masks={len(masks)} (contiguous={sum(m['contiguous'] for m in masks)}, "
        f"gapped={sum(not m['contiguous'] for m in masks)})"
    )

    for model_name, model_path, layer in (
        ("old BPNet", args.old_model, args.old_layer),
        ("new BPNet", args.new_model, args.new_layer),
    ):
        df = scan_model(
            model_name, model_path, layer, masks,
            sequences, sequence_centered, rc_centered, oct4_index,
        )
        stem = "old" if model_name.startswith("old") else "new"
        df.to_csv(args.out / f"{stem}_filter_fragment_calibrated.csv", index=False)

        full = df[df.category == "full_motif"].set_index("channel").sort_index()
        frag = df.attrs["best_fragment"].sort_index()
        summary = pd.DataFrame({
            "channel": full.index,
            "full_correlation": full.correlation.values,
            "full_percentile": full.empirical_percentile.values,
            "full_motif_q": full.full_motif_q.values,
            "best_fragment_correlation": frag.correlation.values,
            "best_fragment_percentile": frag.empirical_percentile.values,
            "best_fragment_q": frag.best_fragment_q.values,
            "best_fragment_bases": frag.selected_bases.values,
            "best_fragment_positions": frag.motif_positions.values,
            "best_fragment_k": frag.k.values,
            "best_fragment_strand": frag.strand.values,
            "best_fragment_mask": frag["mask"].values,
        })
        summary.to_csv(args.out / f"{stem}_channel_summary.csv", index=False)
        n_full = int((full.full_motif_q <= 0.05).sum())
        n_partial = int(((frag.best_fragment_q <= 0.05) & (frag.correlation >= 0.5)
                         & (full.full_motif_q > 0.05)).sum())
        print(f"  {model_name}: {n_full} full detectors (full_motif_q<=0.05), "
              f"{n_partial} partial-only detectors; "
              f"wrote {stem}_filter_fragment_calibrated.csv + {stem}_channel_summary.csv")

    (args.out / "calibration_metadata.json").write_text(
        json.dumps(
            dict(
                motif=motif,
                reverse_complement="".join(COMPLEMENT[b] for b in motif[::-1]),
                null_variants=len(sequences),
                n_masks=len(masks),
                old_model=str(args.old_model), old_layer=args.old_layer,
                new_model=str(args.new_model), new_layer=args.new_layer,
                similarity="per-position base-centered cosine, max over offsets and strands",
                null="all composition-matched permutations under identical category search",
                significance="normal-tail p from per-channel null mean/sd (resolves below the 1/840 empirical floor); empirical percentile/p kept as distribution-free companions",
                best_fragment="min parametric p over fixed lengths k3..k7 (each maximizes over contiguous and gapped masks of that length); k8 excluded (= full motif), k2 excluded (trivial dimers)",
                fdr="Benjamini-Hochberg across the 64 channels, per model, on full_motif p_param and on the Bonferroni-adjusted best-fragment p",
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote results to {args.out}")


if __name__ == "__main__":
    main()
