#!/usr/bin/env python3
"""Do MYC's first-layer conv filters capture the full E-box or motif *parts*?

main_conv_0 is the only layer that reads DNA. Each of its 64 filters is a
(width x 4) weight matrix over ACGT. We match each filter against the MYC E-box
CACGTG (and its reverse complement) at every contiguous sub-k-mer (k=3..6) and
offset, using row-centered cosine (base-preference match, offset-invariant). A
filter with a high k=6 match detects the whole motif; one high at k=3/4 but low
at k=6 detects only a *piece* (a half-site). This turns Finding 2's "parts of
motifs" from hypothesis into a MYC result.
"""
from pathlib import Path
import argparse, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2"); os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

MOTIF = "CACGTG"
BASES = "ACGT"


def onehot(seq):
    m = np.zeros((len(seq), 4), np.float32)
    for i, b in enumerate(seq):
        m[i, BASES.index(b)] = 1.0
    return m


def revcomp(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def row_center(m):
    return m - m.mean(1, keepdims=True)


def best_match(filt, kmer_oh):
    """Max row-centered cosine of the k-mer one-hot against any window of the filter."""
    k = len(kmer_oh); W = len(filt); best = -1.0; best_off = -1
    a = row_center(kmer_oh).ravel(); na = np.linalg.norm(a) + 1e-12
    for off in range(W - k + 1):
        b = row_center(filt[off:off + k]).ravel()
        c = float(a @ b / (na * (np.linalg.norm(b) + 1e-12)))
        if c > best:
            best, best_off = c, off
    return best, best_off


def load_filters(model_path):
    import tensorflow as tf
    from tensorflow import keras
    model = keras.models.load_model(str(model_path), custom_objects={"tf": tf}, compile=False)
    W = model.get_layer("main_conv_0").get_weights()[0]        # (width, 4, C)
    return np.transpose(W, (2, 0, 1))                          # (C, width, 4)


def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    filters = load_filters(args.model)
    C, width, _ = filters.shape
    print(f"main_conv_0: {C} filters, width {width}", flush=True)

    # motif + RC sub-k-mers
    variants = {MOTIF: onehot(MOTIF), revcomp(MOTIF): onehot(revcomp(MOTIF))}
    kmers = {k: [] for k in (3, 4, 5, 6)}
    for seq, oh in variants.items():
        for k in kmers:
            for s in range(len(seq) - k + 1):
                kmers[k].append(oh[s:s + k])

    rows = []
    for c in range(C):
        f = filters[c]
        scores = {k: max(best_match(f, km)[0] for km in kmers[k]) for k in kmers}
        full6, off6 = max((best_match(f, km) for km in kmers[6]), key=lambda x: x[0])
        rows.append(dict(channel=c, full6=scores[6], best5=scores[5], best4=scores[4],
                         best3=scores[3], best_offset=off6))
    df = pd.DataFrame(rows)

    def classify(r):
        if r.full6 >= 0.55:
            return "full_motif"
        if r.best4 >= 0.65:
            return "partial_motif"
        return "weak"
    df["kind"] = df.apply(classify, axis=1)
    df = df.sort_values("full6", ascending=False).reset_index(drop=True)
    df.to_csv(out / "myc_first_layer_filter_match.csv", index=False)
    print(df.kind.value_counts().to_string())
    print("\ntop full-motif filters:\n", df[df.kind == "full_motif"].head(6).to_string(index=False))
    print("\ntop partial-motif filters:\n", df[df.kind == "partial_motif"].head(6).to_string(index=False))

    # cross-reference the channels the other analyses flagged as motif/sequence units
    try:
        attr = pd.read_csv("results/profile_mining_myc/neuron_attribution.csv")
        seqtop = attr[attr.layer == "main_conv_0"].nlargest(8, "sequence_score").channel.tolist()
        print("\nconv_0 top sequence-neurons (attribution):", seqtop)
        print(df[df.channel.isin(seqtop)][["channel", "full6", "best4", "kind"]].to_string(index=False))
    except Exception as e:
        print("attribution cross-ref skipped:", e)

    make_figure(out, df, filters)


def make_figure(out, df, filters):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"full_motif": "tab:red", "partial_motif": "tab:orange", "weak": "lightgray"}
    for kind, g in df.groupby("kind"):
        ax[0].scatter(g.best4, g.full6, c=colors[kind], label=kind, s=30)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.6)
    ax[0].set_xlabel("best 4-mer sub-match (partial)"); ax[0].set_ylabel("full 6-mer match")
    ax[0].set_title("Full E-box vs partial-motif filters"); ax[0].legend(fontsize=8)
    # weight heatmap of the single best full-motif filter, aligned at its offset
    top = df.iloc[0]; c = int(top.channel); off = int(top.best_offset)
    sub = filters[c][off:off + 6]
    im = ax[1].imshow(sub.T, aspect="auto", cmap="RdBu_r",
                      vmin=-np.abs(sub).max(), vmax=np.abs(sub).max())
    ax[1].set_yticks(range(4)); ax[1].set_yticklabels(list(BASES))
    ax[1].set_xticks(range(6)); ax[1].set_xticklabels(list(MOTIF))
    ax[1].set_xlabel("E-box position"); ax[1].set_title(f"Best full-motif filter ch{c} (6bp window)")
    fig.colorbar(im, ax=ax[1], fraction=0.05)
    fig.tight_layout(); fig.savefig(out / "myc_first_layer_filters.png", dpi=150); plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="results/myc_first_layer_filters")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
