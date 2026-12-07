#!/usr/bin/env python3
"""Build experiment1a_oct4_specificity_old_bpnet.ipynb (run on a GPU node).

Replicates the new-model 1A held-out, direction-adjusted OCT4-vs-scramble specificity
for the OLD BPNet, closing the gap where old ch17/ch23 had no spec% (only the signed
single-position percentile). Reuses the 1A helpers (local_model/geometry/predict_local)
with a model-aware input builder for the legacy model's bias inputs.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))

md(r"""
# Experiment 1A specificity — OLD BPNet (held-out, direction-adjusted)

**Run on a GPU node.** Fills the missing old-model column from our comparison: the
**direction-adjusted, held-out OCT4-vs-scramble percentile** per first-layer channel,
computed exactly like the new-model 1A (so old ch17/ch23 become comparable to new ch1/63/57…).

Method (identical to new-model 1A):
- Insert OCT4 vs its 839 composition-matched permutations at the window centre, on a set of
  GC-matched 1000-bp backgrounds; average the activation over the motif window.
- **Direction** = sign of (OCT4 − controls) on *discovery* backgrounds (so a channel that
  responds negatively still scores as specific).
- **Specificity** = OCT4's direction-adjusted percentile among the 839 controls, averaged over
  *held-out validation* backgrounds — never reselected. 100 = perfectly separates OCT4 from
  composition-matched scrambles; 50 = chance.
""")

code(r"""
import gc, numpy as np, pandas as pd
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from IPython.display import Image, display

import experiment1_common as ec
from experiment1_common import one_hot, variants, geometry, local_model, predict_local
from correlate_oct4_first_layer_filters import load_model_compat

ROOT = Path("/scratch/users/poojaa/interpretability")
CAL = ROOT / "results/partial_motif_detectors"
OUT = ROOT / "results/experiment1a_specificity_old"; OUT.mkdir(parents=True, exist_ok=True)
MOTIF = "ATGCAAAT"; HALF = 12; BATCH = 32
N_BG = 80; N_DISCOVERY = 50          # 50 discovery / 30 held-out validation backgrounds
SEED = 37; np.random.seed(SEED)

# Legacy model has bias inputs with dynamic (None) spatial dims; patch the 1A input
# builder so predict_local fills them with the model's profile output length.
def _model_inputs(model, x):
    x = np.asarray(x, np.float32); prof_len = int(model.outputs[0].shape[1]); z = [x]
    for t in model.inputs[1:]:
        shape = [len(x)] + [int(d) if d is not None else prof_len for d in t.shape[1:]]
        z.append(np.zeros(shape, t.dtype.as_numpy_dtype))
    return z if len(z) > 1 else z[0]
ec.inputs = _model_inputs

model = load_model_compat(ROOT / "bpnet.model.h5")
input_len = int(model.inputs[0].shape[1])
NAMES = ["conv1d_1", "conv1d_2"]
for i in range(1, 10): NAMES += [f"add_{i}"] + ([f"conv1d_{i+2}"] if i <= 8 else [])
NAMES = [n for n in NAMES if n in {l.name for l in model.layers}]
GEOM = geometry(model, NAMES, input_len)
print("layers:", NAMES); display(GEOM)
""")

code(r"""
def read_fasta(path, n):
    seqs, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur = []
        elif line: cur.append(line.upper())
    if cur: seqs.append("".join(cur))
    return seqs[:n]

bgs = read_fasta(ROOT / "data/paired_bpnet_backgrounds/old_bpnet_backgrounds_1000.fa", N_BG)
seqs = variants(MOTIF); oct_i = seqs.index(MOTIF)
ctrl = np.arange(len(seqs)) != oct_i
disc = np.arange(N_DISCOVERY); valid = np.arange(N_DISCOVERY, len(bgs))
start = (len(bgs[0]) - len(MOTIF)) // 2       # centre insertion
print(f"{len(bgs)} backgrounds ({len(disc)} discovery / {len(valid)} validation); "
      f"{len(seqs)} composition variants; insertion at {start}")

def insert(seq, x, s): return seq[:s] + x + seq[s + len(x):]

# Per (background, layer, channel): OCT4-minus-controls effect and OCT4's raw percentile.
am, mi = local_model(model, NAMES, GEOM, int(start), len(MOTIF), HALF)
eff = {n: np.zeros((len(bgs), 64)) for n in NAMES}
pct = {n: np.zeros((len(bgs), 64)) for n in NAMES}
for bi, bg in enumerate(bgs):
    batch = [insert(bg, s, int(start)) for s in seqs]
    acts = predict_local(am, model, NAMES, batch, BATCH)
    for n in NAMES:
        region = acts[n][:, mi[n], :].mean(1)          # [n_seq, 64]
        octv = region[oct_i]; controls = region[ctrl]  # [64], [839,64]
        eff[n][bi] = octv - controls.mean(0)
        pct[n][bi] = 100 * ((controls < octv).mean(0) + 0.5 * (controls == octv).mean(0))
    if bi % 20 == 0: print(f"  background {bi+1}/{len(bgs)}")
    del acts, batch
del am; gc.collect()
print("scan done")
""")

code(r"""
rows = []
for n in NAMES:
    direction = np.where(eff[n][disc].mean(0) >= 0, 1, -1)          # frozen on discovery
    pv = pct[n][valid]
    spec_valid = np.where(direction > 0, pv, 100 - pv).mean(0)      # direction-adjusted, held-out
    for c in range(64):
        rows.append(dict(layer=n, channel=c, direction=int(direction[c]),
                         disc_effect=eff[n][disc][:, c].mean(),
                         valid_effect=eff[n][valid][:, c].mean(),
                         heldout_specificity_pct=spec_valid[c]))
spec = pd.DataFrame(rows)
spec.to_csv(OUT / "old_bpnet_heldout_specificity.csv", index=False)

first = spec[spec.layer == "conv1d_1"].sort_values("heldout_specificity_pct", ascending=False)
print("conv1d_1 — top channels by held-out OCT4-vs-scramble specificity:")
display(first.head(10).round(2))
print("\nThe two old-model weight detectors:")
display(first[first.channel.isin([17, 23])].round(2))
""")

md(r"""
## Completed old-model master table (weight + specificity + causal)

Merge the new specificity into the weight-detector and ablation results so the old
model has the same evidence columns as the new one.
""")
code(r"""
first_spec = spec[spec.layer == "conv1d_1"].set_index("channel")["heldout_specificity_pct"]
summ = pd.read_csv(CAL / "old_channel_summary.csv").set_index("channel")
abl_path = CAL / "old_channel_ablation.csv"
abl = pd.read_csv(abl_path).set_index("channel") if abl_path.exists() else None
cand = pd.read_csv(CAL / "ablation_candidates.csv")
cand = cand[cand.model == "old"].set_index("channel")

tbl = pd.DataFrame({"channel": cand.index})
tbl["methods"] = tbl.channel.map(cand.methods)
tbl["weight_corr"] = tbl.channel.map(summ.full_correlation)
tbl["detector"] = tbl.channel.map(lambda c: "FULL" if c in summ.index and summ.loc[c, "full_motif_q"] <= 0.05 else "-")
tbl["heldout_spec_pct"] = tbl.channel.map(first_spec).round(1)
if abl is not None:
    tbl["causal_frac"] = tbl.channel.map(abl.frac_motif_signal_removed).round(2)
display(tbl.sort_values("heldout_spec_pct", ascending=False).reset_index(drop=True))

fig, ax = plt.subplots(figsize=(7, 4))
d = tbl.dropna(subset=["heldout_spec_pct"]).sort_values("heldout_spec_pct")
colors = ["#cc6677" if dd == "FULL" else "#4477aa" for dd in d.detector]
ax.barh([f"ch{c}" for c in d.channel], d.heldout_spec_pct, color=colors)
ax.axvline(50, color="grey", ls=":", lw=1, label="chance")
ax.axvline(85, color="green", ls="--", lw=1, label="specific")
ax.set_xlabel("held-out OCT4 percentile vs scrambles"); ax.set_title("old BPNet conv1d_1 specificity")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(OUT / "old_bpnet_conv1d_1_specificity.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "old_bpnet_conv1d_1_specificity.png")))
""")

md(r"""
## Interpretation

Read ch17 vs ch23: both are strong weight matches (cosine ≈ 0.79, FDR full detectors). The
question this notebook answers is whether each also **discriminates OCT4 from composition-matched
scrambles** on held-out backgrounds. A high spec% for ch17 and a low one for ch23 would confirm the
new-model pattern — *weight-like ≠ functionally specific* — now symmetrically for the old model;
combined with the ablation `causal_frac`, it tells you which old-model channels are genuine OCT4
detectors versus weight look-alikes.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
with open("experiment1a_oct4_specificity_old_bpnet.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote experiment1a_oct4_specificity_old_bpnet.ipynb with", len(cells), "cells")
