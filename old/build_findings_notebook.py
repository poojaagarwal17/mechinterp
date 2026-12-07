#!/usr/bin/env python3
"""Assemble the motif-localization / causal-ablation findings notebook.

Produces `motif_localization_findings.ipynb`: a self-contained, re-runnable
walk-through of the single-task (MYC, OCT4) results so far -- depth-wise
decodability vs the residual-propagation null, per-block causal write ablation,
and the old-vs-new concentration contrast. Figures are both recomputed from the
saved CSV/JSON artifacts and shown from the cached PNGs.
"""
import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text))


md("""# Where are motifs recognized in single-task BPNet, and how does the signal flow?

**Models.** Two single-task ENCODE BPNet trunks (8 residual blocks, 64 channels,
2114 bp in / 1000 bp out): **MYC** (`CACGTG`) and **new OCT4** (`ATGCAAAT`).

**Question.** Locate where each model recognizes its motif, and follow how that
information propagates with depth — specifically, where the representation stops
being about *which sequence is present* and starts being about the *output
signal*. This is the precursor to choosing an SAE layer for superposition work.

**Why single-task is hard.** With one output head you cannot read specificity
off cross-head contrasts (the multitask trick). Specificity is measured instead
from internal activations via GIA-style insertions, and causation via per-block
ablation.""")

code("""from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path('.')
LOC = {'MYC': ROOT/'results/motif_localization_myc',
       'OCT4': ROOT/'results/motif_localization_oct4_new'}
ABL = {'MYC': ROOT/'results/block_ablation_myc',
       'OCT4': ROOT/'results/block_ablation_oct4_new'}
SCAN = {'old (OSKN, add_3)': ROOT/'results/bpnet_motif_scan/ablation_summary.json',
        'new (OCT4, main_add_7)': ROOT/'results/bpnet_motif_scan_newmodel/ablation_summary.json'}
ASSETS = ROOT/'results/findings_assets'; ASSETS.mkdir(exist_ok=True)""")

md("""## 1. Probing finds the motif at every layer — but that is propagation, not recognition

Linear probes on the motif-centred activation tensor recover motif **presence**
and **cross-motif selectivity** at ~1.0 AUROC at *every* depth. In a residual
network this is the null expectation: once written, a feature rides the skip
connection forward. So saturated decodability localizes nothing.

The only probe axis that moves is **mutant rejection** (exact motif vs single-bp
mutants): it is sharp early and erodes with depth, dropping further at each ReLU.
But a 1-bp change is usually a real lower-affinity site, so this mostly reflects
expected *flexible-motif / graded-affinity* encoding — not a computational
transition. Both observations say: a sequence-side probe is the wrong instrument.""")

code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, (name, out) in zip(axes, LOC.items()):
    s = pd.read_csv(out/'localization_summary.csv')
    ax.plot(s.layer_index, s.presence_auroc, '-o', ms=3, label='presence')
    ax.plot(s.layer_index, s.selectivity_auroc, '-s', ms=3, label='selectivity (vs real motifs)')
    ax.plot(s.layer_index, s.mutant_rejection_auroc, '-^', ms=3, label='mutant rejection (vs 1-bp)')
    ax.plot(s.layer_index, s.presence_perm_auroc, '--', color='gray', label='permutation')
    ax.axhline(0.5, color='k', lw=0.6); ax.set_title(name); ax.set_xlabel('layer index')
    ax.set_ylim(0.35, 1.03)
axes[0].set_ylabel('held-out AUROC'); axes[0].legend(fontsize=8, loc='lower left')
fig.suptitle('Decodability saturates (propagation); only mutant-tuning erodes with depth')
fig.tight_layout(); fig.savefig(ASSETS/'specificity_vs_depth.png', dpi=150); plt.show()""")

code("""# Full four-panel localization figure per model (decodability / tuning / channel spread / spatial spread).
for name, out in LOC.items():
    print(name); display(Image(filename=str(out/'localization_depth.png')))""")

md("""## 2. Causal per-block write ablation localizes the computation

Each residual block adds a *write* into the stream (`main_dil_conv_i`;
`main_conv_0` is the initial write). We replace each write with its background-
mean map on the motif sequences and measure how the motif response reacts at
every downstream layer. This is immune to both confounds above: it tests *use*
(not presence) and scores *effect* (not a sequence contrast).

**Read the heatmap row by row:** ablating `main_conv_0` collapses the motif
response everywhere (the entry point). Ablating mid writes removes 40–77% of the
downstream signal — so each block *actively re-writes/amplifies* the motif, it is
not passively carried. The effect decays monotonically and the last 1–2 blocks
are nearly disengaged (for a single, isolated motif).""")

code("""for name, out in ABL.items():
    print(name); display(Image(filename=str(out/'downstream_influence.png')))""")

code("""# Quantitative gradient: mean influence of each write on strictly-downstream layers.
rows = []
for name, out in ABL.items():
    inf = pd.read_csv(out/'downstream_influence.csv', index_col=0)
    readouts = list(inf.columns)
    for w in inf.index:
        wi = readouts.index(w) if w in readouts else -1
        downstream = inf.loc[w].to_numpy()[wi+1:]
        rows.append(dict(model=name, write=w,
                         mean_downstream_influence=np.nanmean(downstream) if len(downstream) else np.nan,
                         n_fully_collapsed=int((inf.loc[w].to_numpy() > 0.9).sum())))
grad = pd.DataFrame(rows)
display(grad.pivot(index='write', columns='model', values='mean_downstream_influence').round(3))
print('n downstream layers fully collapsed (>0.9) by each write:')
display(grad.pivot(index='write', columns='model', values='n_fully_collapsed'))""")

md("""**Takeaway.** Motif recognition is **front-loaded**: `main_conv_0` plus the
first ~2 blocks are *critical* (only these fully collapse the downstream signal),
the mid blocks *maintain it redundantly*, and the deep blocks *disengage*.
Because only the first layer touches DNA, "detection" is a first-layer act,
possibly completed by assembling partial sub-features over blocks 1–2; everything
deeper transforms an already-extracted feature.""")

md("""## 3. Old model *concentrates* the motif; new model *distributes* it

The same channel-ablation assay (from `bpnet.ipynb` / `new_bpnet.ipynb`) on each
model's top motif layer: the old multitask OSKN model loses ~half its motif
selectivity when 5 channels at `add_3` (led by channel 17) are ablated, whereas
the new model loses only ~22% from its best deep channel set at `main_add_7`.
The new model spreads the representation across channels and blocks — consistent
with the redundancy seen in the per-block ablation, and the key reason a sparse
autoencoder is the natural next tool.""")

code("""labels, drops, details = [], [], []
for name, path in SCAN.items():
    j = json.load(open(path))
    base, abl = j['mean_baseline_motif_minus_scrambled'], j['mean_ablated_motif_minus_scrambled']
    labels.append(name); drops.append(100*(base-abl)/base)
    details.append(f"{name}: ch {j['channels'][:5]}  {base:.3f} -> {abl:.3f}")
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(labels, drops, color=['#4A90E2', '#EEAA33'])
ax.set_ylabel('% motif selectivity removed\\n(top-5 channels at the dominant layer)')
ax.set_title('Concentration (old) vs distribution (new)')
for b, d in zip(bars, drops): ax.text(b.get_x()+b.get_width()/2, d+1, f'{d:.0f}%', ha='center', fontweight='bold')
for t in details: print(t)
fig.tight_layout(); fig.savefig(ASSETS/'concentration_old_vs_new.png', dpi=150); plt.show()""")

md("""## 4. Takeaways and next steps

**Found so far**
1. In both single-task models the motif is **recognized in the first layer**
   (plus assembly over blocks 1–2); everything deeper transforms, not detects.
2. The mid blocks **actively maintain and amplify** the motif feature with heavy
   redundancy; the deep blocks (7–8) are **nearly dispensable** for a single site.
3. There is **no clean motif→profile switch at a trunk layer** — the profile
   effect is assembled through the mid stack (OCT4: complete by ~block 6–7) and
   the final conversion happens in the output head.
4. The **old model concentrates** the motif on a dominant channel; the **new
   model distributes/superposes** it — the SAE-relevant difference.

**Caveats:** background-*mean* ablation makes the `counts` effect noisy (use
paired per-example patching for a clean number); the single isolated motif
under-exercises the large-receptive-field deep blocks (529–1041 bp).

**Next:** (a) paired per-example background patching for trustworthy counts
causality; (b) run the per-block ablation on the old multitask model for a true
apples-to-apples depth profile; (c) multi-motif / spacing stimuli to make the
deep blocks do long-range integration and reveal where "broad signal
transduction" actually happens.""")

nb = nbf.v4.new_notebook()
nb.cells = CELLS
nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
path = 'motif_localization_findings.ipynb'
nbf.write(nb, path)
print('wrote', path, 'with', len(CELLS), 'cells')
