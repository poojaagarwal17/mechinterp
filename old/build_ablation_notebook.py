#!/usr/bin/env python3
"""Build ablate_channels_to_background.ipynb (run on a GPU node)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# Mean-ablation of first-layer OCT4 channels → predicted OCT4 signal

**Run this on a GPU node** (e.g. `srun -p gpu -G 1 -c 4 --mem 32G -t 1:00:00 --pty bash`,
then launch the kernel there). It needs ~1–2 min of model inference.

For each candidate first-layer channel we **replace that channel's activation with its mean
over the GC-background sequences** (not scrambles — the genomic GC-matched backgrounds), then
run the model forward on OCT4-motif-inserted sequences and read the predicted OCT4 **counts**.
`frac_motif_signal_removed = (counts_motif − counts_ablated) / (counts_motif − counts_background)`
is the fraction of the motif-induced OCT4 signal that the channel is causally responsible for.

Channels are the **union of every discovery method** at the first layer (`main_conv_0` /
`conv1d_1`), tagged by which methods nominated them: `weight_full`, `weight_partial`,
`percentile`, `activation_raw`, `layer_norm`, `bg_zscore`, `z25_sdnorm_1a`. So the output
directly answers: *do the channels each normalization picks actually drive the OCT4 prediction?*
""")

code(r"""
import sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path("/scratch/users/poojaa/interpretability")
CAL = ROOT / "results/partial_motif_detectors"
N_BACKGROUNDS = 100
BATCH = 16

# Refresh the candidate list (weight-only, no GPU).
subprocess.run([sys.executable, str(ROOT / "assemble_ablation_candidates.py")], check=True, cwd=ROOT)
import ablate_channels_to_background as abl
print("ready")
""")

md("## 1. Run the ablation (GPU)")
code(r"""
df_new = abl.run_model("new", N_BACKGROUNDS, BATCH)
display(df_new.round(4))
""")
code(r"""
df_old = abl.run_model("old", N_BACKGROUNDS, BATCH)
display(df_old.round(4))
""")

md(r"""
## 2. Which normalization methods nominate causally-important channels?

For each discovery method, we summarise the causal effect of the channels it selected
(a channel counts toward every method that tagged it).
""")
code(r"""
both = pd.concat([df_new, df_old], ignore_index=True)
rows = []
for _, r in both.iterrows():
    for m in r.methods.split(";"):
        rows.append(dict(model=r.model, method=m, channel=r.channel,
                         frac=r.frac_motif_signal_removed))
long = pd.DataFrame(rows)
summary = (long.groupby(["model", "method"])
           .agg(n_channels=("channel", "nunique"),
                mean_frac=("frac", "mean"),
                max_frac=("frac", "max"),
                n_causal_gt0p2=("frac", lambda s: int((s > 0.2).sum())))
           .reset_index().sort_values(["model", "mean_frac"], ascending=[True, False]))
display(summary.round(3))
""")

code(r"""
# Per-channel causal effect, annotated by method tags (both models).
def bar(df, title, fname):
    d = df.sort_values("frac_motif_signal_removed", ascending=True)
    colors = ["#cc6677" if "weight_full" in m else "#ee9944" if "weight_partial" in m
              else "#4477aa" for m in d.methods]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.5))
    ax.barh([f"ch{c}" for c in d.channel], d.frac_motif_signal_removed, color=colors)
    for y, (_, r) in enumerate(d.iterrows()):
        ax.text(r.frac_motif_signal_removed, y, "  " + r.methods, va="center",
                fontsize=6.5, color="black")
    ax.axvline(0, color="k", lw=0.8); ax.axvline(0.2, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("fraction of motif OCT4 signal removed by mean-ablation")
    ax.set_title(title); fig.tight_layout()
    fig.savefig(CAL / fname, dpi=130, bbox_inches="tight"); plt.close(fig)
    display(Image(filename=str(CAL / fname)))

bar(df_new, "new BPNet (main_conv_0): causal effect per channel", "ablation_new_bar.png")
bar(df_old, "old BPNet (conv1d_1): causal effect per channel", "ablation_old_bar.png")
""")

md(r"""
## 3. Causal necessity vs activation specificity vs weight match (new model)

Does a channel's OCT4-vs-scramble specificity (percentile) predict that it *causally* drives
the prediction? We merge the ablation effect with the held-out specificity and the weight match.
""")
code(r"""
summ = pd.read_csv(CAL / "new_channel_summary.csv").set_index("channel")
a1 = pd.read_csv(ROOT / "results/experiment1a_all_positions/channel_map_with_spatial_summary.csv")
post = a1[a1.layer == "main_conv_0_relu"].set_index("channel")["validation__oct4_permutation_percentile"] * 100
merged = df_new.copy()
merged["heldout_post_pct"] = merged.channel.map(post)
merged["weight_corr"] = merged.channel.map(summ.full_correlation)
merged["best_fragment_q"] = merged.channel.map(summ.best_fragment_q)
display(merged[["channel", "methods", "frac_motif_signal_removed",
                "heldout_post_pct", "weight_corr"]].round(3)
        .sort_values("frac_motif_signal_removed", ascending=False))

fig, ax = plt.subplots(figsize=(7.5, 5))
sc = ax.scatter(merged.heldout_post_pct, merged.frac_motif_signal_removed,
                c=merged.weight_corr, cmap="viridis", s=90, zorder=3)
for _, r in merged.iterrows():
    ax.annotate(f"ch{int(r.channel)}", (r.heldout_post_pct, r.frac_motif_signal_removed),
                xytext=(4, 3), textcoords="offset points", fontsize=8)
ax.axhline(0, color="k", lw=0.8); ax.axvline(50, color="grey", ls=":", lw=0.8)
ax.set_xlabel("held-out OCT4 percentile vs scrambles (post-ReLU)")
ax.set_ylabel("fraction of motif OCT4 signal removed (causal)")
ax.set_title("new BPNet: specificity vs causal necessity")
fig.colorbar(sc, ax=ax, label="weight similarity to OCT4")
fig.tight_layout(); fig.savefig(CAL / "ablation_specificity_vs_causal.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(CAL / "ablation_specificity_vs_causal.png")))
""")

md(r"""
## 4. Takeaway (auto-generated from the run above)
""")
code(r"""
def top(df, k=5):
    d = df.sort_values("frac_motif_signal_removed", ascending=False).head(k)
    return "; ".join(f"ch{int(r.channel)} ({r.frac_motif_signal_removed:.2f}, {r.methods.split(';')[0]}...)"
                     for _, r in d.iterrows())
print("Most causal NEW channels:", top(df_new))
print("Most causal OLD channels:", top(df_old))
print()
print("Per-method mean causal fraction (higher = that normalization picks channels that matter):")
display(summary.pivot_table(index="method", columns="model", values="mean_frac").round(3))
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
with open("ablate_channels_to_background.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote ablate_channels_to_background.ipynb with", len(cells), "cells")
