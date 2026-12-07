#!/usr/bin/env python3
"""Per-channel ablation at blocks 7/8 scored on the OUTPUT PROFILE SHAPE.

RSA + mining showed the profile representation is carried in the deep stream
(blocks ~7-8). This tests it causally: ablate each channel of a deep layer to its
background-mean map and measure how much the predicted profile SHAPE (not just
counts) changes. Channels with large profile-shape effect are profile-steering.
Then: do the top channels, when ablated, make a same-profile/different-sequence
pair's outputs diverge?

Reuses tier2_ablation.clone_with_ablation (graph surgery) and the mining library.
"""
from pathlib import Path
import argparse, gc, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2"); os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np, pandas as pd

from run_profile_mining import (read_peaks, extract_sequences, profile_shape,
                                 model_inputs, load_model, REFERENCE,
                                 PROFILE_OUTPUT, COUNTS_OUTPUT)
from motif_depth_tracing_core import one_hot

TARGET_LAYERS = ["main_add_7", "main_add_8", "main_add_8_relu"]


def predict(model, seqs, batch):
    pred = model.predict(model_inputs(model, one_hot(seqs)), batch_size=batch, verbose=0)
    pred = list(pred) if isinstance(pred, (list, tuple)) else [pred]
    sh, ct = profile_shape(np.asarray(pred[PROFILE_OUTPUT]), np.asarray(pred[COUNTS_OUTPUT]))
    return sh, ct                                                # shape (N,2000) normalized, counts (N,)


def shape_corr_rowwise(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def pair_loci_from_cache(threshold=0.95):
    z = np.load("results/profile_mining_myc/mining_cache.npz", allow_pickle=False)
    shape = z["profile_shape"]
    S = shape - shape.mean(1, keepdims=True); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    pc = S @ S.T; np.fill_diagonal(pc, -1)
    ii, jj = np.where(np.triu(pc, 1) >= threshold)
    return ii, jj


def run(args):
    from tensorflow import keras
    from tier2_ablation import clone_with_ablation
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model)

    # Screen library: first n_screen in-bounds peak windows.
    frame = read_peaks(args.peaks, args.n_screen, args.seed)
    frame, seqs = extract_sequences(frame, args.reference)
    print(f"screen loci: {len(seqs)}", flush=True)
    base_shape, base_counts = predict(model, seqs, args.batch)

    rows = []
    for layer in args.layers:
        bgmap = keras.Model(model.inputs, model.get_layer(layer).output).predict(
            model_inputs(model, one_hot(seqs)), batch_size=args.batch, verbose=0)
        bgmap = np.asarray(bgmap, np.float64).mean(0)           # [L, C]
        C = int(bgmap.shape[-1])
        for c in range(C):
            abl = clone_with_ablation(model, layer, [c], bgmap)
            sh, ct = predict(abl, seqs, args.batch)
            del abl; keras.backend.clear_session(); gc.collect()
            prof_effect = float((1 - shape_corr_rowwise(sh, base_shape)).mean())
            counts_effect = float(np.abs(ct - base_counts).mean())
            rows.append(dict(layer=layer, channel=c, profile_shape_effect=prof_effect,
                             counts_effect=counts_effect))
        best = max((r for r in rows if r["layer"] == layer), key=lambda r: r["profile_shape_effect"])
        print(f"{layer}: top profile channel {best['channel']} effect={best['profile_shape_effect']:.4f}", flush=True)
    screen = pd.DataFrame(rows); screen.to_csv(out / "channel_profile_effects.csv", index=False)

    # Pair-divergence test: ablate the top-k profile channels at the strongest layer,
    # measure same-profile pairs' output-shape distance before vs after.
    layer_rank = screen.groupby("layer").profile_shape_effect.max().sort_values(ascending=False)
    best_layer = layer_rank.index[0]
    topk = screen[screen.layer == best_layer].nlargest(args.topk, "profile_shape_effect").channel.tolist()
    ii, jj = pair_loci_from_cache()
    uniq = np.unique(np.concatenate([ii, jj]))
    mining_loci = pd.read_csv("results/profile_mining_myc/loci.csv").iloc[uniq].reset_index(drop=True)
    mining_loci["cache_idx"] = uniq                            # carried through extraction
    pframe, pseqs = extract_sequences(mining_loci, args.reference)
    pos = {int(ci): i for i, ci in enumerate(pframe["cache_idx"])}
    base_p, _ = predict(model, pseqs, args.batch)
    bgmap = keras.Model(model.inputs, model.get_layer(best_layer).output).predict(
        model_inputs(model, one_hot(pseqs)), batch_size=args.batch, verbose=0)
    bgmap = np.asarray(bgmap, np.float64).mean(0)
    abl = clone_with_ablation(model, best_layer, topk, bgmap)
    abl_p, _ = predict(abl, pseqs, args.batch)
    pr = []
    for a, b in zip(ii, jj):
        if int(a) in pos and int(b) in pos:
            ia, ib = pos[int(a)], pos[int(b)]
            before = float(1 - shape_corr_rowwise(base_p[ia:ia+1], base_p[ib:ib+1])[0])
            after = float(1 - shape_corr_rowwise(abl_p[ia:ia+1], abl_p[ib:ib+1])[0])
            pr.append(dict(before=before, after=after))
    pr = pd.DataFrame(pr)
    pr.to_csv(out / "pair_divergence.csv", index=False)
    print(f"\nablated top-{args.topk} profile channels {topk} at {best_layer} ({len(pr)} pairs):")
    print(f"  same-profile pair output-shape distance  before={pr.before.mean():.3f}  after={pr.after.mean():.3f}")
    print(f"  fraction of pairs whose outputs diverged (after>before): {(pr.after>pr.before).mean():.2f}")
    make_figure(out)


def make_figure(out):
    import matplotlib.pyplot as plt
    out = Path(out)
    s = pd.read_csv(out / "channel_profile_effects.csv")
    layers = list(dict.fromkeys(s.layer))
    fig, ax = plt.subplots(figsize=(12, 4))
    for layer in layers:
        d = s[s.layer == layer].sort_values("channel")
        ax.plot(d.channel, d.profile_shape_effect, "-o", ms=3, label=layer)
    ax.set_xlabel("channel"); ax.set_ylabel("profile-shape effect (1 - corr)")
    ax.set_title("Per-channel ablation effect on output profile shape"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "channel_profile_effects.png", dpi=150); plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--peaks", default="data/ENCSR000DLZ_MYC_IDR_peaks.bed.gz")
    p.add_argument("--reference", default=REFERENCE)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", nargs="+", default=TARGET_LAYERS)
    p.add_argument("--n-screen", type=int, default=300)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261202)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
