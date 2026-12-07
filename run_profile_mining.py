#!/usr/bin/env python3
"""Find where the OUTPUT PROFILE is represented, by mining the model's own predictions.

Idea (invariance / representational alignment): if two different genomic sequences
are mapped by the model to the same output profile, then at the layer where the
profile is represented their activations should agree -- even though their inputs
(and early-layer activations) differ. So we locate the depth where activation
geometry stops tracking the INPUT sequence and starts tracking the OUTPUT profile.

Library = real MYC ChIP-seq peaks (ENCODE ENCSR000DLZ), 2114 bp windows centred on
each peak summit, sequences from the lab's GRCh38 reference. We run the model once
to get, per locus: predicted profile shape + logcounts (README formula) and a
spatially-wide, channel-resolved activation representation at every trunk layer.

Analyses:
  - RSA by depth: Spearman( RDM_activation , RDM_profile ) vs ( RDM_activation ,
    RDM_sequence ), plus the partial correlation isolating profile from sequence.
    The crossover depth = where the profile representation emerges.
  - Mined-pair convergence: explicit same-profile/different-sequence pairs vs a
    sequence-distance-matched different-profile control; per-layer activation
    distance for each. (This is the direct form of the original pairwise idea.)
"""
from __future__ import annotations

import argparse
import gzip
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from motif_depth_tracing_core import (aligned_indices, architectural_layers,
                                       infer_geometry, one_hot, save_json)

REFERENCE = "/oak/stanford/groups/akundaje/projects/variant-scorer-test/GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta"
STANDARD = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
INPUT_LEN, OUTPUT_LEN = 2114, 1000
PROFILE_OUTPUT, COUNTS_OUTPUT = 0, 1


def load_model(path):
    import tensorflow as tf
    from tensorflow import keras
    return keras.models.load_model(str(path), custom_objects={"tf": tf}, compile=False)


def model_inputs(model, encoded):
    inputs = list(model.inputs)
    if len(inputs) == 1:
        return encoded
    target = next((i for i, t in enumerate(inputs) if t.name.split(":")[0] == "sequence"), None)
    if target is None:
        target = next((i for i, t in enumerate(inputs) if len(t.shape) == 3 and t.shape[-1] == 4), 0)
    prof_len = int(model.outputs[PROFILE_OUTPUT].shape[1])
    values = []
    for i, t in enumerate(inputs):
        if i == target:
            values.append(encoded)
        else:
            shape = [len(encoded)] + [int(d) if d is not None else prof_len for d in t.shape[1:]]
            values.append(np.zeros(shape, t.dtype.as_numpy_dtype))
    return values


def read_peaks(path, n_loci, seed):
    rows = []
    for line in gzip.open(path, "rt"):
        f = line.rstrip("\n").split("\t")
        chrom, start, summit_off = f[0], int(f[1]), int(f[9])
        if chrom not in STANDARD:
            continue
        summit = start + summit_off
        begin = summit - INPUT_LEN // 2
        rows.append((chrom, begin, summit))
    frame = pd.DataFrame(rows, columns=["chrom", "begin", "summit"])
    if n_loci and len(frame) > n_loci:
        frame = frame.sample(n_loci, random_state=seed).reset_index(drop=True)
    return frame


def extract_sequences(frame, fasta):
    import pysam
    ref = pysam.FastaFile(fasta)
    lengths = {c: ref.get_reference_length(c) for c in frame.chrom.unique()}
    seqs, keep = [], []
    for i, r in frame.iterrows():
        if r.begin < 0 or r.begin + INPUT_LEN > lengths[r.chrom]:
            continue
        s = ref.fetch(r.chrom, r.begin, r.begin + INPUT_LEN).upper()
        if s.count("N") > 0.05 * INPUT_LEN:
            continue
        seqs.append(s); keep.append(i)
    return frame.loc[keep].reset_index(drop=True), seqs


def profile_shape(profile_logits, logcounts):
    """README formula -> per-base profile; return sum-normalized shape and logcounts."""
    from scipy.special import logsumexp
    logits = profile_logits.reshape(len(profile_logits), -1)        # N x 2000
    log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
    shape = np.exp(log_prob)                                         # sums to 1 per locus
    return shape.astype(np.float32), np.asarray(logcounts, np.float32).reshape(-1)


def binned_representation(values, geom_row, n_bins):
    """Crop a layer's [B,L,C] activation to the output-aligned central 1 kb and
    average-pool spatially into n_bins, keeping channels -> [B, n_bins, C]."""
    idx, _ = aligned_indices(INPUT_LEN // 2, 1, geom_row, OUTPUT_LEN // 2)
    cropped = values[:, idx, :]                                     # [B, ~1000, C]
    edges = np.linspace(0, cropped.shape[1], n_bins + 1).astype(int)
    return np.stack([cropped[:, a:b, :].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)


def extraction(args):
    import tensorflow as tf
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    frame = read_peaks(args.peaks, args.n_loci if not args.smoke else 200, args.seed)
    frame, seqs = extract_sequences(frame, args.reference)
    frame.to_csv(out / "loci.csv", index=False)
    print(f"loci: {len(frame)} (from {args.peaks})", flush=True)

    model = load_model(args.model)
    names = architectural_layers(model)
    geom = infer_geometry(model, names, INPUT_LEN); geom.to_csv(out / "geometry.csv", index=False)
    by_layer = geom.set_index("layer")
    extractor = tf.keras.Model(model.inputs, [model.get_layer(x).output for x in names])

    reps = {name: [] for name in names}
    shapes, counts, seq_idx = [], [], []
    lookup = {b: i for i, b in enumerate("ACGT")}
    for begin in range(0, len(seqs), args.batch):
        batch = seqs[begin:begin + args.batch]
        encoded = one_hot(batch)
        acts = extractor(model_inputs(model, encoded), training=False)
        acts = acts if isinstance(acts, (list, tuple)) else [acts]
        pred = model(model_inputs(model, encoded), training=False)
        pred = list(pred) if isinstance(pred, (list, tuple)) else [pred]
        sh, ct = profile_shape(np.asarray(pred[PROFILE_OUTPUT]), np.asarray(pred[COUNTS_OUTPUT]))
        shapes.append(sh); counts.append(ct)
        for name, values in zip(names, acts):
            reps[name].append(binned_representation(np.asarray(values, np.float32),
                                                    by_layer.loc[name], args.n_bins))
        seq_idx.append(np.array([[lookup.get(b, 4) for b in s] for s in batch], np.int8))
        print(f"  extracted {min(begin + args.batch, len(seqs))}/{len(seqs)}", flush=True)

    payload = {f"rep__{name}": np.concatenate(reps[name]) for name in names}
    np.savez_compressed(out / "mining_cache.npz", profile_shape=np.concatenate(shapes),
                        logcounts=np.concatenate(counts), seq_idx=np.concatenate(seq_idx),
                        layers=np.array(names, dtype="U"), **payload)
    save_json(out / "mining_meta.json", {"n_loci": int(len(frame)), "n_bins": args.n_bins,
              "n_layers": len(names), "model": str(args.model), "smoke": bool(args.smoke)})


# ---- analysis ---------------------------------------------------------------

def correlation_rdm(matrix):
    """Upper-triangular correlation-distance vector (1 - Pearson across features)."""
    x = matrix - matrix.mean(axis=1, keepdims=True)
    x /= (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    corr = x @ x.T
    iu = np.triu_indices(len(matrix), k=1)
    return (1.0 - corr[iu]).astype(np.float32)


def ranks(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), float); r[order] = np.arange(len(a))
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def partial_spearman(a, b, c):
    """Spearman(a,b) controlling for c."""
    rab, rac, rbc = spearman(a, b), spearman(a, c), spearman(b, c)
    denom = np.sqrt(max(1 - rac**2, 1e-12) * max(1 - rbc**2, 1e-12))
    return (rab - rac * rbc) / denom


def analysis(args):
    out = Path(args.out)
    z = np.load(out / "mining_cache.npz", allow_pickle=False)
    layers = list(z["layers"].astype(str))
    geom = pd.read_csv(out / "geometry.csv").set_index("layer")
    n = len(z["profile_shape"])
    rng = np.random.default_rng(args.seed)

    rdm_profile = correlation_rdm(z["profile_shape"])
    onehot = np.eye(5, dtype=np.float32)[z["seq_idx"].astype(int)][:, :, :4].reshape(n, -1)
    rdm_seq = correlation_rdm(onehot)
    iu = np.triu_indices(n, k=1)

    rows = []
    rep_rdms = {}
    for layer in layers:
        rep = z[f"rep__{layer}"].reshape(n, -1)
        rep = (rep - rep.mean(0)) / (rep.std(0) + 1e-8)              # scale-normalize per feature
        rdm_act = correlation_rdm(rep); rep_rdms[layer] = rdm_act
        rows.append(dict(layer=layer, receptive_field=float(geom.loc[layer, "receptive_field"]),
                         rsa_profile=spearman(rdm_act, rdm_profile),
                         rsa_sequence=spearman(rdm_act, rdm_seq),
                         rsa_profile_partial=partial_spearman(rdm_act, rdm_profile, rdm_seq),
                         rsa_sequence_partial=partial_spearman(rdm_act, rdm_seq, rdm_profile)))
        print(f"  {layer:18s} rsa_profile={rows[-1]['rsa_profile']:.3f} "
              f"rsa_seq={rows[-1]['rsa_sequence']:.3f} "
              f"partial_profile={rows[-1]['rsa_profile_partial']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "rsa_by_depth.csv", index=False)

    # Mined pairs: same-profile/different-sequence TEST vs seq-matched different-profile CONTROL.
    pr = rdm_profile; sq = rdm_seq
    hi_seq = sq >= np.quantile(sq, 0.6)                              # genuinely different sequences
    test = hi_seq & (pr <= np.quantile(pr[hi_seq], 0.05))           # same profile
    diff = hi_seq & (pr >= np.quantile(pr[hi_seq], 0.5))
    ti = np.where(test)[0]
    # match control to test on sequence distance by binning
    bins = np.quantile(sq[ti], np.linspace(0, 1, 11))
    control = []
    for lo, h in zip(bins[:-1], bins[1:]):
        pool = np.where(diff & (sq >= lo) & (sq < h))[0]
        want = int(((sq[ti] >= lo) & (sq[ti] < h)).sum())
        if len(pool) and want:
            control.extend(rng.choice(pool, min(want, len(pool)), replace=False))
    ci = np.array(control, int)
    conv = [dict(layer=layer,
                 test_same_profile=float(rep_rdms[layer][ti].mean()),
                 control_diff_profile=float(rep_rdms[layer][ci].mean()) if len(ci) else np.nan)
            for layer in layers]
    pd.DataFrame(conv).to_csv(out / "mined_convergence.csv", index=False)
    save_json(out / "mining_analysis_meta.json",
              {"n_loci": int(n), "n_test_pairs": int(len(ti)), "n_control_pairs": int(len(ci))})
    make_figure(out)


def make_figure(out):
    import matplotlib.pyplot as plt
    out = Path(out)
    rsa = pd.read_csv(out / "rsa_by_depth.csv"); conv = pd.read_csv(out / "mined_convergence.csv")
    x = np.arange(len(rsa))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    axes[0].plot(x, rsa.rsa_sequence, "-o", label="RSA vs input sequence")
    axes[0].plot(x, rsa.rsa_profile, "-s", label="RSA vs output profile")
    axes[0].plot(x, rsa.rsa_profile_partial, "--", label="RSA vs profile | sequence (partial)")
    axes[0].axhline(0, color="k", lw=0.6); axes[0].set_ylabel("Spearman(RDM)")
    axes[0].set_title("Where representation geometry switches sequence -> profile")
    axes[0].legend(fontsize=8)
    axes[1].plot(x, conv.test_same_profile, "-s", label="same-profile / different-seq pairs")
    axes[1].plot(x, conv.control_diff_profile, "-o", label="diff-profile (seq-matched control)")
    axes[1].set_ylabel("mean activation RDM distance")
    axes[1].set_title("Mined-pair convergence (lower = activations agree)")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(rsa.layer, rotation=90, fontsize=6); ax.set_xlabel("layer")
    fig.tight_layout(); fig.savefig(out / "profile_emergence.png", dpi=150); plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["extract", "analyze", "all"])
    p.add_argument("--model", required=True)
    p.add_argument("--peaks", default="data/ENCSR000DLZ_MYC_IDR_peaks.bed.gz")
    p.add_argument("--reference", default=REFERENCE)
    p.add_argument("--out", required=True)
    p.add_argument("--n-loci", type=int, default=2000)
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--smoke", action="store_true")
    return p


def main():
    a = parser().parse_args()
    if a.command in ("extract", "all"):
        extraction(a)
    if a.command in ("analyze", "all"):
        analysis(a)


if __name__ == "__main__":
    main()
