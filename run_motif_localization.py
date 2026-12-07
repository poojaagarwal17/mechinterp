#!/usr/bin/env python3
"""Motif localization + specificity across BPNet depth (single-task models).

Single-task models have one output head, so motif specificity cannot be read off
cross-head contrasts (the multitask trick). Instead specificity is measured from
the internal activations themselves, along two axes (Global Importance Analysis
style insertions; Koo & Ploenzke 2020):

  Axis 1  affinity ladder      -- cognate motif vs its single-bp mutants: does
                                  the representation sharply reject 1-off motifs?
  Axis 2  real-motif battery   -- cognate vs a panel of unrelated real TF motifs:
                                  does the detector fire selectively, not just for
                                  any structured/GC-rich sequence?

Composition-matched far-scrambles remain the weak negative used to TRAIN each
layer's detection direction; mutants and battery motifs are held-out, harder
negatives the trained direction must also reject to count as specific.

Also reported per layer (localization): channel spread (k-sparse k95 +
participation ratio) and spatial spread (position-resolved AUROC vs receptive
field).

Stages:
  extract  -- insert the stimulus panel into paired backgrounds, cache position-
              resolved activations for every trunk layer (no profile/count).
  localize -- per-layer specificity + localization; write CSVs and a figure.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from motif_depth_tracing_core import (aligned_indices, architectural_layers,
                                       distant_scrambles, hamming, infer_geometry,
                                       materialize_sequence, one_hot, read_fasta,
                                       save_json, split_for_background)
import motif_localization as ml

# Canonical real-motif consensus sequences, with documented consensus->sequence
# provenance. Short, unambiguous motifs only. CTCF is intentionally omitted: its
# ~19 bp degenerate motif needs explicit PFM->sequence handling (see handoff),
# which is a separate task, not an arbitrary consensus.
REAL_MOTIFS = {
    "MYC": "CACGTG",      # MYC-MAX E-box, canonical CACGTG
    "OCT4": "ATGCAAAT",   # POU5F1 octamer ATGCAAAT
    "GATA": "AGATAA",     # GATA WGATAR consensus with W=A, R=A
    "AP1": "TGACTCA",     # AP-1 TRE (TGA(C/G)TCA) -> TGACTCA
    "SP1": "GGGGCGGGG",   # SP1 GC-box
    "CRE": "TGACGTCA",    # CREB/ATF cAMP response element (palindrome)
}
COGNATE_SCRAMBLE_FILES = {
    "OCT4": "data/paired_bpnet_backgrounds/oct4_far_scrambles_100.txt",
    "MYC": "results/encode_myc_ENCSR000DLZ_fold0/myc_scrambles_100.txt",
}
SMOKE_BACKGROUNDS = [0, 1, 2, 3, 4, 5, 60, 61, 62, 80, 81, 82]  # spans all splits


def load_model(path):
    from tensorflow import keras
    from correlate_oct4_first_layer_filters import load_model_compat
    path = Path(path)
    if path.is_dir():
        import tensorflow as tf
        return keras.models.load_model(str(path), custom_objects={"tf": tf}, compile=False)
    return load_model_compat(path)


def sequence_inputs(model, encoded):
    """One-hot to the sequence input; zeros to bias inputs. Robust to input naming."""
    inputs = list(model.inputs)
    if len(inputs) == 1:
        return encoded
    target = next((i for i, t in enumerate(inputs) if t.name.split(":")[0] == "sequence"), None)
    if target is None:
        target = next((i for i, t in enumerate(inputs)
                       if len(t.shape) == 3 and t.shape[-1] == 4), 0)
    values = []
    for i, tensor in enumerate(inputs):
        if i == target:
            values.append(encoded)
        else:
            shape = [len(encoded)] + [int(x) for x in tensor.shape[1:]]
            values.append(np.zeros(shape, tensor.dtype.as_numpy_dtype))
    return values


def single_mutants(motif):
    """Every single-base substitution of the motif (Hamming distance 1)."""
    out = []
    for i, base in enumerate(motif):
        for alt in "ACGT":
            if alt != base:
                out.append((i, motif[:i] + alt + motif[i + 1:]))
    return out


def cognate_scrambles(name, motif, n_scrambles, seed):
    path = Path(COGNATE_SCRAMBLE_FILES.get(name, ""))
    if path.exists():
        values = [x.strip().upper() for x in path.read_text().splitlines() if x.strip()]
        return values[:n_scrambles]
    return distant_scrambles(motif, n_scrambles, seed, strict=False)


def build_manifest(background_fasta, cognate, n_scrambles, seed):
    """Stimulus panel: cognate + single-bp mutants + far-scrambles + battery.

    ``cognate`` is a key of REAL_MOTIFS. The battery is every other real motif.
    All insertions are central and forward in v1.
    """
    motif = REAL_MOTIFS[cognate]
    records = read_fasta(background_fasta)[:100]
    if len(records) < 100:
        raise ValueError(f"Expected >=100 backgrounds, found {len(records)}")
    scrambles = cognate_scrambles(cognate, motif, n_scrambles, seed)
    mutants = single_mutants(motif)
    battery = {k: v for k, v in REAL_MOTIFS.items() if k != cognate}

    rows = []
    for bi, (background_id, background) in enumerate(records):
        split = split_for_background(bi)
        center = len(background) // 2

        def emit(tag, kind, label, seq, mismatch, is_cognate):
            start = center - len(seq) // 2
            rows.append(dict(example_id=f"b{bi:03d}__{tag}", background_index=bi,
                             background_id=background_id, split=split,
                             condition_type=kind, motif_label=label,
                             inserted_sequence=seq, insertion_start=start,
                             mismatch=mismatch, is_cognate=is_cognate))

        emit(f"{cognate}__cognate", "cognate", cognate, motif, 0, 1)
        for pos, seq in mutants:
            emit(f"{cognate}__mut_p{pos}_{seq}", "mutant", cognate, seq, 1, 0)
        for i, seq in enumerate(scrambles):
            emit(f"{cognate}__scr_{i:03d}", "scramble", cognate, seq,
                 hamming(seq, motif), 0)
        for name, seq in battery.items():
            emit(f"other__{name}", "other", name, seq, np.nan, 0)

    manifest = pd.DataFrame(rows)
    assert manifest.groupby("background_index").split.nunique().max() == 1
    return manifest


def extraction(args):
    import tensorflow as tf
    out = Path(args.out)
    chunks = out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    backgrounds = [seq for _, seq in read_fasta(args.backgrounds)[:100]]
    manifest = build_manifest(args.backgrounds, args.cognate, args.n_scrambles, args.seed)
    if args.smoke:
        manifest = manifest[manifest.background_index.isin(SMOKE_BACKGROUNDS)].copy()
    manifest.to_csv(out / "stimulus_manifest.csv", index=False)

    model = load_model(args.model)
    names = architectural_layers(model)
    geometry = infer_geometry(model, names, len(backgrounds[0]))
    geometry.to_csv(out / "geometry.csv", index=False)
    by_layer = geometry.set_index("layer")
    extractor = tf.keras.Model(model.inputs, [model.get_layer(x).output for x in names])

    done = set()
    for path in chunks.glob("chunk_*.npz"):
        with np.load(path, allow_pickle=False) as cached:
            done.update(cached["example_id"].astype(str))
    pending = manifest[~manifest.example_id.isin(done)]
    for begin in range(0, len(pending), args.chunk_size):
        frame = pending.iloc[begin:begin + args.chunk_size]
        sequences = [materialize_sequence(backgrounds[int(row.background_index)], row)
                     for _, row in frame.iterrows()]
        encoded = one_hot(sequences)
        activations = extractor(sequence_inputs(model, encoded), training=False)
        activations = activations if isinstance(activations, (list, tuple)) else [activations]
        payload = {"example_id": frame.example_id.to_numpy(dtype="U")}
        for name, values in zip(names, activations):
            values = np.asarray(values, np.float32)
            local = []
            for j, (_, row) in enumerate(frame.iterrows()):
                idx, _ = aligned_indices(int(row.insertion_start),
                                         len(row.inserted_sequence), by_layer.loc[name],
                                         args.local_half_width)
                local.append(values[j, idx, :])
            payload[f"local__{name}"] = np.stack(local)
            payload[f"global__{name}"] = values.mean(axis=1)
        target = chunks / f"chunk_{len(done):06d}_{len(done) + len(frame):06d}.npz"
        np.savez_compressed(target, **payload)
        done.update(frame.example_id)
        print(f"saved {target.name} ({len(done)}/{len(manifest)})", flush=True)
    save_json(out / "extraction_complete.json",
              {"n_examples": int(len(manifest)), "n_layers": len(names),
               "smoke": bool(args.smoke), "local_half_width": args.local_half_width,
               "cognate": args.cognate, "cognate_sequence": REAL_MOTIFS[args.cognate],
               "battery": {k: v for k, v in REAL_MOTIFS.items() if k != args.cognate},
               "model": str(args.model)})


def load_cache(out):
    out = Path(out)
    manifest = pd.read_csv(out / "stimulus_manifest.csv")
    ids, arrays = [], {}
    for path in sorted((out / "chunks").glob("chunk_*.npz")):
        with np.load(path, allow_pickle=False) as cached:
            ids.extend(cached["example_id"].astype(str))
            for key in cached.files:
                if key != "example_id":
                    arrays.setdefault(key, []).append(cached[key])
    arrays = {key: np.concatenate(value) for key, value in arrays.items()}
    order = pd.Series(np.arange(len(ids)), index=ids)
    manifest = manifest[manifest.example_id.isin(order.index)].copy()
    index = order.loc[manifest.example_id].to_numpy()
    return manifest.reset_index(drop=True), {k: v[index] for k, v in arrays.items()}


def localize(args):
    out = Path(args.out)
    manifest, arrays = load_cache(out)
    geometry = pd.read_csv(out / "geometry.csv")
    layers = geometry.layer.tolist()
    by_layer = geometry.set_index("layer")

    kind = manifest.condition_type.to_numpy()
    split = manifest.split.to_numpy()
    cog, scr = (kind == "cognate"), (kind == "scramble")
    mut, oth = (kind == "mutant"), (kind == "other")
    train, val, test = (split == "train"), (split == "validation"), (split == "test")
    detect = cog | scr                                     # trains the detector
    y_detect = cog.astype(int)
    battery_names = sorted(manifest.loc[oth, "motif_label"].unique().tolist())

    summary, sparse_rows, tuning_rows, battery_rows, position_rows = [], [], [], [], []
    for layer_index, layer in enumerate(layers):
        local = arrays[f"local__{layer}"]                  # N x P x C
        flat = local.reshape(len(manifest), -1)            # N x (P*C)
        pooled = local.mean(axis=1)                        # N x C
        jump = float(by_layer.loc[layer, "jump"])

        # Train the cognate-vs-scramble detection direction on this layer.
        dtr, dva, dte = detect & train, detect & val, detect & test
        fit = ml.binary_probe(flat[dtr], y_detect[dtr], flat[dva], y_detect[dva],
                             flat[dte], y_detect[dte], seed=args.seed)
        presence_auroc = fit["auroc"]
        presence_perm = ml.permutation_auroc(flat[dtr], y_detect[dtr], flat[dva],
                                             y_detect[dva], flat[dte], y_detect[dte],
                                             seed=args.seed)

        # Axis 1 & 2: how the trained detector rejects harder, held-out negatives.
        selectivity = ml.auroc_against(fit, flat[cog & test], flat[oth & test])
        mutant_rejection = ml.auroc_against(fit, flat[cog & test], flat[mut & test])

        # Tuning curve: mean motif-ness score by distance from the exact motif.
        def mean_score(mask):
            x = flat[mask & test]
            return float(ml.probe_scores(fit, x).mean()) if len(x) else np.nan
        scores = {"cognate": mean_score(cog), "mutant": mean_score(mut),
                  "scramble": mean_score(scr), "other": mean_score(oth)}
        for group, value in scores.items():
            tuning_rows.append(dict(layer_index=layer_index, layer=layer,
                                    group=group, mean_score=value))

        # Which battery motifs the detector confuses with the cognate.
        for name in battery_names:
            member = oth & (manifest.motif_label.to_numpy() == name)
            battery_rows.append(dict(
                layer_index=layer_index, layer=layer, battery_motif=name,
                auroc_cognate_vs=ml.auroc_against(fit, flat[cog & test], flat[member & test]),
                mean_score=mean_score(member)))

        # (B) channel spread on pooled cognate-vs-scramble features.
        full = ml.binary_probe(pooled[dtr], y_detect[dtr], pooled[dva], y_detect[dva],
                              pooled[dte], y_detect[dte], seed=args.seed)
        curve, _ = ml.sparse_probe_curve(pooled[dtr], y_detect[dtr], pooled[dva],
                                         y_detect[dva], pooled[dte], y_detect[dte],
                                         seed=args.seed)
        k95 = ml.k95_from_curve(curve, full["auroc"])
        participation = ml.channel_participation_ratio(full["clf"], full["scaler"])
        for k, auroc in curve:
            sparse_rows.append(dict(layer_index=layer_index, layer=layer, k=k, auroc=auroc))

        # (C) spatial spread: position-resolved cognate-vs-scramble AUROC.
        baseline = max(0.6, presence_perm + 0.05)
        rows, spread_bp, peak = ml.position_curve(
            local, y_detect, dtr, dva, dte, jump, args.local_half_width,
            baseline=baseline, seed=args.seed)
        for position, offset_bp, auroc in rows:
            position_rows.append(dict(layer_index=layer_index, layer=layer,
                                      position=position, offset_bp=offset_bp, auroc=auroc))

        summary.append(dict(
            layer_index=layer_index, layer=layer,
            receptive_field=float(by_layer.loc[layer, "receptive_field"]),
            output_length=int(by_layer.loc[layer, "output_length"]), jump=jump,
            presence_auroc=presence_auroc, presence_perm_auroc=presence_perm,
            selectivity_auroc=selectivity, mutant_rejection_auroc=mutant_rejection,
            score_cognate=scores["cognate"], score_mutant=scores["mutant"],
            score_scramble=scores["scramble"], score_other=scores["other"],
            k95=k95, participation_ratio=participation,
            spatial_spread_bp=spread_bp, spatial_peak_auroc=peak,
            position_baseline=baseline))
        print(f"[{layer_index:2d}] {layer:18s} presence={presence_auroc:.3f} "
              f"selectivity={selectivity:.3f} mutant_rej={mutant_rejection:.3f} "
              f"k95={k95} spread={spread_bp:.0f}bp", flush=True)

    pd.DataFrame(summary).to_csv(out / "localization_summary.csv", index=False)
    pd.DataFrame(sparse_rows).to_csv(out / "sparse_curves.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(out / "tuning_curves.csv", index=False)
    pd.DataFrame(battery_rows).to_csv(out / "battery_detail.csv", index=False)
    pd.DataFrame(position_rows).to_csv(out / "position_curves.csv", index=False)
    save_json(out / "localization_metadata.json",
              {"seed": args.seed, "cognate": args.cognate,
               "cognate_sequence": REAL_MOTIFS[args.cognate],
               "battery": {k: v for k, v in REAL_MOTIFS.items() if k != args.cognate},
               "local_half_width": args.local_half_width,
               "split": "60/20/20 by background", "sparse_ks": list(ml.SPARSE_KS)})
    make_figure(out)


def make_figure(out):
    import matplotlib.pyplot as plt
    out = Path(out)
    summary = pd.read_csv(out / "localization_summary.csv")
    meta = pd.read_json(out / "localization_metadata.json", typ="series")
    x = summary.layer_index.to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(11, 14), sharex=True)

    axes[0].plot(x, summary.presence_auroc, "-o", label="presence (cognate vs scramble)")
    axes[0].plot(x, summary.selectivity_auroc, "-s",
                 label="selectivity (cognate vs real-motif battery)")
    axes[0].plot(x, summary.mutant_rejection_auroc, "-^",
                 label="mutant rejection (cognate vs 1-bp mutants)")
    axes[0].plot(x, summary.presence_perm_auroc, "--", color="gray", label="permutation")
    axes[0].axhline(0.5, color="k", lw=0.6)
    axes[0].set_ylabel("AUROC")
    axes[0].set_title(f"(A) specificity vs depth -- cognate {meta['cognate']} "
                      f"({meta['cognate_sequence']})")
    axes[0].legend(fontsize=8)

    axes[1].plot(x, summary.score_cognate, "-o", label="cognate")
    axes[1].plot(x, summary.score_mutant, "-^", label="1-bp mutant")
    axes[1].plot(x, summary.score_scramble, "-x", label="far scramble")
    axes[1].plot(x, summary.score_other, "-s", label="other real motifs")
    axes[1].set_ylabel("mean detector score")
    axes[1].set_title("(A') tuning: detector score by distance from the exact motif")
    axes[1].legend(fontsize=8)

    axes[2].plot(x, summary.k95, "-o", color="darkgreen", label="k95 (channels for 95%)")
    axes[2].set_ylabel("k95 channels")
    twin = axes[2].twinx()
    twin.plot(x, summary.participation_ratio, "-^", color="purple",
              label="participation ratio")
    twin.set_ylabel("participation ratio")
    axes[2].set_title("(B) channel spread: localized (low) vs distributed (high)")
    lines = axes[2].get_lines() + twin.get_lines()
    axes[2].legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

    axes[3].plot(x, summary.spatial_spread_bp, "-o", color="teal",
                 label="above-baseline width (bp)")
    axes[3].plot(x, summary.receptive_field, "--", color="orange",
                 label="receptive field (bp)")
    axes[3].set_ylabel("bp")
    axes[3].set_xlabel("layer index")
    axes[3].set_title("(C) spatial spread vs receptive field")
    axes[3].legend(fontsize=8)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(summary.layer, rotation=90, fontsize=6)

    fig.tight_layout()
    fig.savefig(out / "localization_depth.png", dpi=150)
    fig.savefig(out / "localization_depth.svg")
    plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["extract", "localize", "all"])
    p.add_argument("--model")
    p.add_argument("--cognate", choices=sorted(REAL_MOTIFS), required=True,
                   help="which real motif is this model's cognate target")
    p.add_argument("--backgrounds",
                   default="data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--n-scrambles", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--local-half-width", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.command in ("extract", "all"):
        extraction(args)
    if args.command in ("localize", "all"):
        localize(args)


if __name__ == "__main__":
    main()
