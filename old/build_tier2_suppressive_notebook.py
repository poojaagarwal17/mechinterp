#!/usr/bin/env python3
"""Build tier2_suppressive_channels.ipynb (run on a GPU node)."""
import nbformat as nbf

nb = nbf.v4.new_notebook(); cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# Tier 3 — Suppressive channels: which filters *reduce* the OCT4 prediction, and why?

**One question.** Several first-layer channels had **negative** causal effect — mean-ablating them
*raised* the predicted OCT4 counts. Are these (a) **OCT4-specific repressors** (they detect OCT4 yet
push the output down) or (b) **non-specific channels** whose "suppression" is an off-manifold/
composition artifact? We ablate **every** first-layer channel in both models, then cross each
channel's causal effect with its OCT4 activation-specificity and its filter weight-match.
Run on a GPU node (~3–4 min).
""")

code(r"""
import tier2_ablation as t2
import numpy as np, pandas as pd, gc
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path("/scratch/users/poojaa/interpretability")
CAL = ROOT / "results/partial_motif_detectors"; OUT = ROOT / "results/tier2"; OUT.mkdir(parents=True, exist_ok=True)

def specificity(stem):
    if stem == "new":
        a = pd.read_csv(ROOT / "results/experiment1a_all_positions/channel_map_with_spatial_summary.csv")
        a = a[a.layer == "main_conv_0_relu"]
        return dict(zip(a.channel, 100 * a.validation__oct4_permutation_percentile))
    a = pd.read_csv(ROOT / "results/experiment1a_specificity_old/old_bpnet_heldout_specificity.csv")
    a = a[a.layer == "conv1d_1"]
    return dict(zip(a.channel, a.heldout_specificity_pct))

def weight_corr(stem):
    a = pd.read_csv(CAL / f"{stem}_filter_fragment_calibrated.csv")
    a = a[a.category == "full_motif"]
    return dict(zip(a.channel, a.correlation))
""")

code(r"""
# Ablate EVERY first-layer channel in each model.
results = {}
for stem in ["new", "old"]:
    ctx = t2.setup(stem, n_bg=100, batch=16)
    spec, wt = specificity(stem), weight_corr(stem)
    rows = []
    for c in range(ctx["bgmap"].shape[-1]):
        f = t2.frac_removed(ctx, [c])
        rows.append(dict(model=stem, channel=c, causal_frac=f,
                         specificity=spec.get(c, np.nan), weight_corr=wt.get(c, np.nan)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{stem}_all64_causal.csv", index=False)
    results[stem] = df
    print(f"{stem}: ablated {len(df)} channels; "
          f"{(df.causal_frac < -0.1).sum()} suppressors (frac < -0.1)")
    del ctx; keras.backend.clear_session(); gc.collect()
allc = pd.concat(results.values(), ignore_index=True)
""")

code(r"""
# Suppressors, classified by whether they are OCT4-specific.
SUPP = -0.1; SPEC = 70
supp = allc[allc.causal_frac < SUPP].copy()
supp["type"] = np.where(supp.specificity >= SPEC, "OCT4-specific repressor", "non-specific / artifact")
supp = supp.sort_values(["model", "causal_frac"])
print("Suppressive channels (mean-ablation raises the OCT4 prediction):")
display(supp[["model", "channel", "causal_frac", "specificity", "weight_corr", "type"]].round(2))
""")

code(r"""
# Specificity vs causal effect: suppressors live at the bottom; specific ones are repressors.
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, stem in zip(axes, ["new", "old"]):
    d = results[stem]
    ax.axhline(0, color="k", lw=0.8); ax.axhline(SUPP, color="red", ls=":", lw=1)
    ax.axvline(SPEC, color="grey", ls=":", lw=1)
    sc = ax.scatter(d.specificity, d.causal_frac, c=d.weight_corr, cmap="viridis", s=45, zorder=3)
    for _, r in d[(d.causal_frac < SUPP) | (d.causal_frac > 0.3)].iterrows():
        ax.annotate(f"ch{int(r.channel)}", (r.specificity, r.causal_frac),
                    xytext=(3, 2), textcoords="offset points", fontsize=7)
    ax.set_xlabel("OCT4 specificity (held-out percentile vs scrambles)")
    ax.set_title(f"{stem} BPNet"); fig.colorbar(sc, ax=ax, label="weight match")
axes[0].set_ylabel("causal effect (fraction of OCT4 signal removed)")
fig.suptitle("Suppressors (below red line): specific repressors (right) vs artifacts (left)")
fig.tight_layout(); fig.savefig(OUT / "t3_suppressors_scatter.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t3_suppressors_scatter.png")))
""")

md(r"""
## Interpretation

Two populations fall below the red suppression line:

- **OCT4-specific repressors** (high specificity, negative causal): channels that genuinely detect
  OCT4 yet push the predicted counts **down** — a real motif-driven negative contribution (candidate
  gain-control / competition filters). These are mechanistically interesting.
- **Non-specific suppressors** (near-chance specificity, negative causal): their effect is an
  off-manifold or composition artifact of mean-ablation, not an OCT4 response — not load-bearing.

Reading the weight-match colour alongside separates "looks like OCT4 and represses it" from
"doesn't look like OCT4 at all." Compare the two models: whether the new model's distributed design
introduces specific repressors that the old single-filter model lacks.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
with open("tier2_suppressive_channels.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote tier2_suppressive_channels.ipynb with", len(cells), "cells")
