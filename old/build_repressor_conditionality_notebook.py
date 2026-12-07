#!/usr/bin/env python3
"""Build tier2_repressor_conditionality.ipynb (run on a GPU node)."""
import nbformat as nbf

nb = nbf.v4.new_notebook(); cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# Tier 3 — Are the OCT4 repressors conditional on the activating channels?

**One question.** ch57/ch18 (new) and ch60 (old) detect OCT4 yet *lower* the predicted counts. Is
that repression **gain-control** (it only acts when the OCT4-activating channels are driving signal)
or a **standalone** downward bias (it represses even with the activators gone)?

Design — measure predicted OCT4 counts in four states and compare the repressor's effect when the
activators are **intact** vs **ablated**:
- repression (activators intact)  = counts(−repressor) − counts(baseline)
- repression (activators ablated) = counts(−activators−repressor) − counts(−activators)

If the second ≈ 0 while the first > 0, the repression is **conditional / gain-control**. Run on a GPU node.
""")

code(r"""
import tier2_ablation as t2
import numpy as np, pandas as pd, gc
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from IPython.display import Image, display
OUT = Path("/scratch/users/poojaa/interpretability/results/tier2"); OUT.mkdir(parents=True, exist_ok=True)

# activators = the OCT4-activating causal channels; repressors = specific negative-causal channels
CASES = {
    "new": dict(activators=[8, 1, 63, 13], repressors=[57, 18]),
    "old": dict(activators=[17, 8, 33],    repressors=[60]),
}

def counts(ctx, channels):
    # mean predicted OCT4 counts after mean-ablating `channels` (empty = baseline)
    if not channels:
        return ctx["signal_motif"]
    return ctx["signal_motif"] - t2.frac_removed(ctx, channels) * ctx["gain"]
""")

code(r"""
rows = []
for stem, cfg in CASES.items():
    ctx = t2.setup(stem, n_bg=100, batch=16)
    A = cfg["activators"]
    base = counts(ctx, [])
    base_A = counts(ctx, A)                       # activators ablated
    for r in cfg["repressors"]:
        rep_intact = counts(ctx, [r]) - base      # >0 means removing r RAISES counts (repression)
        rep_noact = counts(ctx, A + [r]) - base_A
        rows.append(dict(model=stem, repressor=r,
                         repression_activators_intact=rep_intact,
                         repression_activators_ablated=rep_noact,
                         conditional_fraction=1 - (rep_noact / rep_intact) if rep_intact else np.nan))
    del ctx; keras.backend.clear_session(); gc.collect()
df = pd.DataFrame(rows)
print("Repression in predicted OCT4 counts (positive = ablating the repressor raises the prediction):")
display(df.round(4))
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = [f"{m} ch{r}" for m, r in zip(df.model, df.repressor)]
x = np.arange(len(df)); w = 0.38
ax.bar(x - w/2, df.repression_activators_intact, w, label="activators intact", color="#cc6677")
ax.bar(x + w/2, df.repression_activators_ablated, w, label="activators ablated", color="#88aadd")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("repression (Δ predicted OCT4 counts when repressor removed)")
ax.set_title("Is the repression conditional on the OCT4-activating channels?")
ax.legend(); fig.tight_layout()
fig.savefig(OUT / "t3_repressor_conditionality.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t3_repressor_conditionality.png")))
""")

md(r"""
**Read.** A tall red bar with a near-zero blue bar = **conditional / gain-control**: the channel only
represses while the OCT4-activating channels are driving signal, and does nothing once they are gone
(divisive-normalization-like). Two comparable bars = a **standalone** downward bias independent of the
activators. `conditional_fraction` near 1 means the repression is almost entirely activator-dependent.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
with open("tier2_repressor_conditionality.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote tier2_repressor_conditionality.ipynb with", len(cells), "cells")
