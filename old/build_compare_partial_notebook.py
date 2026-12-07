#!/usr/bin/env python3
"""Build compare_old_new_partial_motif_detectors.ipynb from the calibrated scans.

Run: python3 build_compare_partial_notebook.py   (then execute with nbconvert).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Partial vs full OCT4 detectors: old BPNet versus new BPNet

The published candidate lists key on the **full** OCT4 motif (ATGCAAAT), which
discards first-layer filters that encode only a *piece* of it (a reverse-complement
half-site, a poly-A stretch, a gapped submotif). This notebook uses the calibrated
subset scan (`calibrate_partial_motif_detectors.py`) to capture those partial
detectors with a **principled, FDR-controlled** rule, and compares the two models
to test whether the new model fragments OCT4 across more filters than the old one.

**Evidence.** For every first-layer channel of each model, OCT4's per-position
base-centered-cosine match to the filter weights is ranked against the 839
composition-matched permutations of the motif, for the full motif and for every
fixed-length subset (k3..k7, each maximised over contiguous and gapped masks and
both strands). A normal-tail *p* (from the per-channel null mean/sd) gives
resolution below the 1/840 empirical floor; Benjamini-Hochberg across the 64
channels (per model) controls the false-discovery rate. This is weight-only
analysis — no model inference.
""")

code(r"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display  # figures saved then embedded (inline backend unavailable here)

ROOT = Path("/scratch/users/poojaa/interpretability")
CAL = ROOT / "results/partial_motif_detectors"
Q = 0.05          # FDR threshold
MIN_CORR = 0.5    # minimum centered-cosine for a partial call

MOTIF = "ATGCAAAT"
ACT = {  # first-layer activation percentile (OCT4 vs 100 scrambles) per model
    "old": (ROOT / "results/bpnet_raw_effect_controls100_old/raw_effect_bootstrap_channel_scores.csv", "conv1d_1"),
    "new": (ROOT / "results/bpnet_raw_effect_controls100_new/raw_effect_bootstrap_channel_scores.csv", "main_conv_0"),
}

def load(stem):
    full = pd.read_csv(CAL / f"{stem}_filter_fragment_calibrated.csv")
    summ = pd.read_csv(CAL / f"{stem}_channel_summary.csv")
    act_path, layer = ACT[stem]
    act = pd.read_csv(act_path)
    act = act[act.layer == layer][["channel", "oct4_percentile_mean"]].rename(
        columns={"oct4_percentile_mean": "activation_percentile"})
    summ = summ.merge(act, on="channel", how="left")
    return full, summ

old_full, old = load("old")
new_full, new = load("new")
print("old channels:", len(old), "| new channels:", len(new))
""")

md(r"""
## 1. Selection rule

- **Full detector** — `full_motif_q <= 0.05`.
- **Partial-only detector** — `best_fragment_q <= 0.05` **and** `best_fragment_correlation >= 0.5`
  **and** `full_motif_q > 0.05`: the filter significantly encodes a *piece* of OCT4 but
  not the whole motif.

Each partial detector is labelled by orientation (forward / reverse-complement),
coverage (near-complete 7/8, half-site, or short fragment), and which motif region
it spans — 5′ `AT` (pos 1-2), `GC` core (3-4), poly-A **AAA** (5-7), 3′ `T` (8).
""")

code(r"""
def classify_piece(row):
    pos = [int(x) for x in str(row.best_fragment_positions).split(",")]
    k = int(row.best_fragment_k)
    orient = "forward" if row.best_fragment_strand == "+" else "rev-comp"
    cover = "near-complete(7/8)" if k >= 7 else ("half-site" if k >= 5 else "short-fragment")
    regions = []
    if any(p in pos for p in (1, 2)): regions.append("5'-AT")
    if 3 in pos and 4 in pos: regions.append("GC-core")
    if sum(p in pos for p in (5, 6, 7)) >= 2: regions.append("polyA-AAA")
    if 8 in pos: regions.append("3'-T")
    return pd.Series({"orientation": orient, "coverage": cover, "regions": ",".join(regions)})

def split(summ):
    full = summ[summ.full_motif_q <= Q].copy()
    partial = summ[(summ.best_fragment_q <= Q) & (summ.best_fragment_correlation >= MIN_CORR)
                   & (summ.full_motif_q > Q)].copy()
    if len(partial):
        partial = pd.concat([partial, partial.apply(classify_piece, axis=1)], axis=1)
    return full.sort_values("full_motif_q"), partial.sort_values("best_fragment_q")

old_full_d, old_part = split(old)
new_full_d, new_part = split(new)

fcols = ["channel", "full_correlation", "full_percentile", "full_motif_q", "activation_percentile"]
pcols = ["channel", "best_fragment_bases", "best_fragment_strand", "best_fragment_k",
         "best_fragment_positions", "orientation", "coverage", "regions",
         "best_fragment_percentile", "best_fragment_q", "best_fragment_correlation", "activation_percentile"]

print("================ OLD BPNet (conv1d_1) ================")
print(f"FULL detectors ({len(old_full_d)}):"); display(old_full_d[fcols].round(3))
print(f"PARTIAL-ONLY detectors ({len(old_part)}):")
display(old_part[pcols].round(3) if len(old_part) else "none")

print("\n================ NEW BPNet (main_conv_0) ================")
print(f"FULL detectors ({len(new_full_d)}):"); display(new_full_d[fcols].round(3))
print(f"PARTIAL-ONLY detectors ({len(new_part)}):"); display(new_part[pcols].round(3))
""")

md(r"""
## 2. Fragmentation summary — the old-vs-new comparison

If the new model distributes OCT4 across more filters, we expect: (a) more total
OCT4-encoding channels, (b) a larger partial-only share, (c) shorter "longest
significant pattern" per channel, and (d) more reverse-complement filters.
""")

code(r"""
def longest_significant_k(full_df):
    # per channel, the longest fixed length (k2..k8/full) at which OCT4 is >=99th percentile
    rows = full_df[full_df.category.isin([f"k{k}" for k in range(2, 8)] + ["full_motif"])].copy()
    rows["klen"] = np.where(rows.category == "full_motif", 8, rows.category.str[1:].replace("", "0"))
    rows["klen"] = rows["klen"].astype(int)
    sig = rows[(rows.empirical_percentile >= 99) & (rows.correlation >= MIN_CORR)]
    return sig.groupby("channel")["klen"].max()

def summarize(name, summ, full_df, full_d, part):
    n_full, n_part = len(full_d), len(part)
    # strand balance over all significant (full + partial) channels
    sig_channels = set(full_d.channel) | set(part.channel)
    strand = summ[summ.channel.isin(sig_channels)].best_fragment_strand.value_counts().to_dict()
    lk = longest_significant_k(full_df)
    return dict(model=name, encoding_channels=n_full + n_part, full=n_full,
                partial_only=n_part, partial_share=round(n_part / max(1, n_full + n_part), 2),
                fwd=strand.get("+", 0), rc=strand.get("-", 0),
                median_longest_sig_k=float(np.median(lk)) if len(lk) else np.nan)

tbl = pd.DataFrame([
    summarize("old BPNet", old, old_full, old_full_d, old_part),
    summarize("new BPNet", new, new_full, new_full_d, new_part),
])
display(tbl)
""")

code(r"""
# Per-motif-position coverage: how many significant channels encode each of the 8 positions.
def position_coverage(summ, full_d, part):
    sig = pd.concat([full_d, part])[["channel", "best_fragment_positions", "best_fragment_strand"]]
    # full detectors cover all 8 by definition; use best_fragment_positions for partials,
    # and all positions for full detectors
    counts = np.zeros(8)
    for _, r in pd.concat([full_d, part]).iterrows():
        if r.channel in set(full_d.channel):
            counts += 1
        else:
            for p in str(r.best_fragment_positions).split(","):
                counts[int(p) - 1] += 1
    return counts

fig, ax = plt.subplots(figsize=(8, 3.2))
x = np.arange(8)
ax.bar(x - 0.2, position_coverage(old, old_full_d, old_part), 0.4, label="old BPNet", color="#4477aa")
ax.bar(x + 0.2, position_coverage(new, new_full_d, new_part), 0.4, label="new BPNet", color="#ee6677")
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n{i+1}" for i, b in enumerate(MOTIF)])
ax.set_xlabel("OCT4 motif position"); ax.set_ylabel("# significant channels encoding")
ax.set_title("Per-position coverage across significant first-layer channels"); ax.legend()
fig.tight_layout(); fig.savefig(CAL / "position_coverage.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(CAL / "position_coverage.png")))
""")

code(r"""
# Side-by-side pattern-length x channel percentile heatmaps (significant channels highlighted).
def heat(ax, full_df, full_d, part, title):
    ks = [f"k{k}" for k in range(2, 8)] + ["full_motif"]
    piv = (full_df[full_df.category.isin(ks)]
           .pivot(index="channel", columns="category", values="empirical_percentile")
           .reindex(columns=ks))
    sig = sorted(set(full_d.channel) | set(part.channel))
    piv = piv.loc[sig] if sig else piv.head(0)
    im = ax.imshow(piv.to_numpy(), aspect="auto", vmin=0, vmax=100, cmap="viridis")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([k.replace("full_motif", "k8/full") for k in ks], rotation=45, ha="right")
    ax.set_yticks(range(len(piv))); ax.set_yticklabels([f"ch{c}" for c in piv.index], fontsize=8)
    for i, c in enumerate(piv.index):
        tag = "FULL" if c in set(full_d.channel) else "part"
        ax.text(len(ks) - 0.3, i, tag, va="center", fontsize=7,
                color="white" if tag == "FULL" else "yellow")
    ax.set_title(title); ax.set_xlabel("pattern length")
    return im

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
heat(axes[0], old_full, old_full_d, old_part, "old BPNet (conv1d_1)")
im = heat(axes[1], new_full, new_full_d, new_part, "new BPNet (main_conv_0)")
fig.colorbar(im, ax=axes, label="OCT4 empirical percentile", fraction=0.025)
fig.savefig(CAL / "pattern_length_heatmaps.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(CAL / "pattern_length_heatmaps.png")))
""")

md(r"""
## 3. Intersection with activation specificity (OCT4 vs scrambles)

A filter can *look* like OCT4 in weight space without *responding* more to OCT4 than
to composition-matched scrambles in genomic context. Here each weight detector is
crossed with its activation specificity. The honest measure is the **direction-adjusted,
held-out** OCT4 percentile from experiment 1A (pre- and post-ReLU, new model); the naive
signed single-position percentile understates channels that respond in the negative
direction (e.g. ch1 reads 1st percentile signed but 99th post-ReLU).
""")

code(r"""
a1 = pd.read_csv(ROOT / "results/experiment1a_all_positions/channel_map_with_spatial_summary.csv")
def heldout(layer):
    sub = a1[a1.layer == layer][["channel", "validation__oct4_permutation_percentile"]]
    return dict(zip(sub.channel, 100 * sub.validation__oct4_permutation_percentile))
pre_pct, post_pct = heldout("main_conv_0"), heldout("main_conv_0_relu")

def intersect(full_d, part):
    rows = []
    for df, typ in [(full_d, "FULL"), (part, "partial")]:
        for _, r in df.iterrows():
            ch = int(r.channel)
            piece = "ATGCAAAT" if typ == "FULL" else f"{r.best_fragment_bases}{r.best_fragment_strand}"
            wcorr = r.full_correlation if typ == "FULL" else r.best_fragment_correlation
            ho_post = post_pct.get(ch, np.nan)
            verdict = ("specific" if ho_post >= 85 else "moderate" if ho_post >= 65 else "weight-only")
            rows.append(dict(channel=ch, type=typ, piece=piece, weight_corr=round(wcorr, 2),
                             signed_pct_1pos=round(r.activation_percentile, 1),
                             heldout_pre=round(pre_pct.get(ch, np.nan), 1),
                             heldout_post=round(ho_post, 1), specificity=verdict))
    return pd.DataFrame(rows).sort_values("heldout_post", ascending=False)

new_ix = intersect(new_full_d, new_part)
print("NEW BPNet — weight detectors x held-out OCT4-vs-scramble specificity:")
display(new_ix)
print("\nOLD BPNet — only signed single-position percentile available (no held-out 1A was run):")
display(old_full_d[["channel", "full_correlation", "full_percentile", "activation_percentile"]].round(2))
""")

code(r"""
# Weight similarity (x) vs activation specificity (y) for the new-model detectors.
fig, ax = plt.subplots(figsize=(7.5, 5))
for typ, mk, col in [("FULL", "o", "#4477aa"), ("partial", "s", "#ee6677")]:
    sub = new_ix[new_ix.type == typ]
    ax.scatter(sub.weight_corr, sub.heldout_post, marker=mk, s=90, color=col, label=typ, zorder=3)
    for _, r in sub.iterrows():
        ax.annotate(f"ch{r.channel} {r.piece}", (r.weight_corr, r.heldout_post),
                    xytext=(5, 4), textcoords="offset points", fontsize=8)
ax.axhline(85, ls="--", c="green", lw=1, label="specific (>=85)")
ax.axhline(50, ls=":", c="grey", lw=1, label="chance (~50)")
ax.set_xlabel("weight similarity to OCT4 (centered cosine)")
ax.set_ylabel("held-out OCT4 percentile vs scrambles (post-ReLU)")
ax.set_title("new BPNet: weight match vs activation specificity"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(CAL / "weight_vs_activation_specificity.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(CAL / "weight_vs_activation_specificity.png")))
""")

md(r"""
## 4. Conclusion

The two models encode OCT4 very differently at the first layer:

- **Old BPNet is concentrated.** Its OCT4 signal is carried by a small number of
  **full-motif** detectors (ch17, ch23), both forward and high-amplitude, with
  **no** channels that survive FDR as partial-only piece detectors.
- **New BPNet is fragmented.** Beyond its full detectors it carries several
  **partial-only** filters, each significantly encoding a *piece* of OCT4 — a
  reverse-complement half-site (ch22 `TTGCAT`), near-complete 7/8 detectors missing
  one position (ch48 `ATTGCAT`, ch57 `ATGCAAT`, ch3 `ATGCAAA`), and a gapped
  short fragment (ch9 `AGCT`) — split across **both strands**.

This supports the hypothesis that the new model spreads OCT4 recognition across
more, more specialised first-layer filters rather than committing it to a single
full-motif detector. The partial detectors are exactly the channels the
full-motif-only candidate list silently discards, so capturing them changes the
new-model shortlist but not the old-model one.

**But weight structure is not the same as functional specificity.** Crossing the
weight detectors with the held-out OCT4-vs-scramble percentile (section 3) shows that
only the **near-complete forward** filters — ch1, ch63 (full) and ch57 (7/8) — are both
weight-like *and* activation-specific (post-ReLU percentile >= 85). The reverse-complement
half-sites and short fragments (ch22 `TTGCAT`, ch9 `AGCT`, ch48 `ATTGCAT`, and full
detector ch30) match OCT4 in weight space but do **not** out-respond composition-matched
scrambles (~50th percentile): a 4-6 bp piece is not enough to beat controls that share
OCT4's base composition. So the fragment detectors are best read as **building blocks /
sub-specific pieces**, not standalone OCT4 discriminators. (Metric caveat: use the
direction-adjusted, post-ReLU percentile — ch1 reads 1st percentile under the naive
signed single-position metric but 99th post-ReLU.)
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = "compare_old_new_partial_motif_detectors.ipynb"
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "with", len(cells), "cells")
