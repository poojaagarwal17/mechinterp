#!/usr/bin/env python3
"""Causal confirmation of the per-neuron sequence/profile labels.

The attribution (neuron_attribution.csv) is correlational. Here we ablate the
*identified* neuron groups and test the matched causal effect, vs bottom-ranked
and random channels as controls:

  profile neurons (deep)  -> ablate -> change in OUTPUT PROFILE shape (real loci)
  sequence neurons (conv0)-> ablate -> loss of MOTIF RESPONSE (motif insertion)

If the labels are causal, top-profile channels change the profile more than
controls, and top-sequence channels remove the motif's output response more than
controls. Reuses tier2_ablation.clone_with_ablation.
"""
from pathlib import Path
import argparse, gc, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2"); os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np, pandas as pd

from run_profile_mining import (read_peaks, extract_sequences, profile_shape,
                                 model_inputs, load_model, REFERENCE,
                                 PROFILE_OUTPUT, COUNTS_OUTPUT)
from motif_depth_tracing_core import one_hot
from tier2_ablation import read_fasta

MYC = "CACGTG"
ATTR = Path("results/profile_mining_myc/neuron_attribution.csv")


def predict(model, seqs, batch):
    pred = model.predict(model_inputs(model, one_hot(seqs)), batch_size=batch, verbose=0)
    pred = list(pred) if isinstance(pred, (list, tuple)) else [pred]
    sh, ct = profile_shape(np.asarray(pred[PROFILE_OUTPUT]), np.asarray(pred[COUNTS_OUTPUT]))
    return sh, ct


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def insert(seqs, motif):
    out = []
    for s in seqs:
        c = (len(s) - len(motif)) // 2
        out.append(s[:c] + motif + s[c + len(motif):])
    return out


def bg_mean(model, layer, seqs, batch):
    from tensorflow import keras
    a = keras.Model(model.inputs, model.get_layer(layer).output).predict(
        model_inputs(model, one_hot(seqs)), batch_size=batch, verbose=0)
    return np.asarray(a, np.float64).mean(0)


def groups_for(attr, layer, score, rng):
    d = attr[attr.layer == layer]
    return {"top5": d.nlargest(5, score).channel.tolist(),
            "bottom5": d.nsmallest(5, score).channel.tolist(),
            "random5": sorted(rng.choice(int(d.channel.max()) + 1, 5, replace=False).tolist())}


def run(args):
    from tensorflow import keras
    from tier2_ablation import clone_with_ablation
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    attr = pd.read_csv(ATTR); rng = np.random.default_rng(args.seed)
    model = load_model(args.model)

    # ---- Part A: profile neurons -> output profile (real loci) ----
    frame = read_peaks(args.peaks, args.n_loci, args.seed)
    frame, loci = extract_sequences(frame, args.reference)
    base_shape, base_counts = predict(model, loci, args.batch)
    rows = []
    for layer in ("main_dil_conv_7", "main_add_8_relu"):
        bmap = bg_mean(model, layer, loci, args.batch)
        for name, chans in groups_for(attr, layer, "profile_score", rng).items():
            abl = clone_with_ablation(model, layer, chans, bmap)
            sh, ct = predict(abl, loci, args.batch); del abl; keras.backend.clear_session(); gc.collect()
            rows.append(dict(test="profileA", layer=layer, group=name, channels=str(chans),
                             profile_shape_change=float((1 - rowcorr(sh, base_shape)).mean()),
                             counts_change=float(np.abs(ct - base_counts).mean())))
            print(f"[A] {layer} {name:8s} profile_change={rows[-1]['profile_shape_change']:.4f}", flush=True)

    # ---- Part B: sequence neurons -> motif response (motif insertion) ----
    bg = read_fasta(args.backgrounds, args.n_bg)
    mot = insert(bg, MYC)
    sh_bg, ct_bg = predict(model, bg, args.batch)
    sh_mot, ct_mot = predict(model, mot, args.batch)
    motif_counts_gain = float((ct_mot - ct_bg).mean())
    bmap0 = bg_mean(model, "main_conv_0", bg, args.batch)      # no-motif background level
    print(f"[B] motif counts gain (no ablation) = {motif_counts_gain:.4f}", flush=True)
    for name, chans in groups_for(attr, "main_conv_0", "sequence_score", rng).items():
        abl = clone_with_ablation(model, "main_conv_0", chans, bmap0)
        sh_m, ct_m = predict(abl, mot, args.batch); del abl; keras.backend.clear_session(); gc.collect()
        frac = (ct_mot.mean() - ct_m.mean()) / motif_counts_gain if motif_counts_gain else np.nan
        rows.append(dict(test="sequenceB", layer="main_conv_0", group=name, channels=str(chans),
                         motif_counts_removed_frac=float(frac),
                         motif_profile_change=float((1 - rowcorr(sh_m, sh_mot)).mean())))
        print(f"[B] conv_0 {name:8s} motif_counts_removed={frac:+.3f} "
              f"motif_profile_change={rows[-1]['motif_profile_change']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(out / "neuron_causal_screen.csv", index=False)
    make_figure(out)


def make_figure(out):
    import matplotlib.pyplot as plt
    out = Path(out); d = pd.read_csv(out / "neuron_causal_screen.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    A = d[d.test == "profileA"]
    labels = [f"{r.layer.replace('main_','')}\n{r.group}" for _, r in A.iterrows()]
    colors = ["tab:red" if g == "top5" else "lightgray" for g in A.group]
    ax[0].bar(range(len(A)), A.profile_shape_change, color=colors)
    ax[0].set_xticks(range(len(A))); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set_ylabel("output profile-shape change (1-corr)")
    ax[0].set_title("Profile neurons -> profile output")
    B = d[d.test == "sequenceB"]
    colors = ["tab:blue" if g == "top5" else "lightgray" for g in B.group]
    ax[1].bar(range(len(B)), B.motif_counts_removed_frac, color=colors)
    ax[1].set_xticks(range(len(B))); ax[1].set_xticklabels(B.group, fontsize=8)
    ax[1].set_ylabel("fraction of motif counts-gain removed")
    ax[1].set_title("Sequence neurons (conv_0) -> motif response")
    fig.tight_layout(); fig.savefig(out / "neuron_causal_screen.png", dpi=150); plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--peaks", default="data/ENCSR000DLZ_MYC_IDR_peaks.bed.gz")
    p.add_argument("--reference", default=REFERENCE)
    p.add_argument("--backgrounds", default="data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa")
    p.add_argument("--out", required=True)
    p.add_argument("--n-loci", type=int, default=300)
    p.add_argument("--n-bg", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261202)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
