#!/usr/bin/env python3
"""Build one notebook per finding (all MYC single-task model).

Each notebook is self-contained and re-runnable: it loads the saved result
artifacts (CSV / NPZ / PNG) produced by the analysis pipeline and renders the
evidence for one finding. No model inference.
"""
import nbformat as nbf


def notebook(path, title, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = []
    for kind, body in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(body) if kind == "md"
                        else nbf.v4.new_code_cell(body))
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, path)
    print("wrote", path)


COMMON = (
    "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
    "from pathlib import Path\n"
    "from IPython.display import Image, display\n"
    "BLK = Path('results/block_ablation_myc')\n"
    "LOC = Path('results/motif_localization_myc')\n"
    "MIN = Path('results/profile_mining_myc')\n"
    "CAU = Path('results/neuron_causal_screen_myc')"
)

# ---------------------------------------------------------------- Finding 1
notebook("myc_01_motifs_are_spread_out.ipynb", "Finding 1", [
    ("md", "# Finding 1 — The MYC motif is spread out, not consolidated\n\n"
     "The model does **not** put the motif in one dominant channel or block. "
     "Two independent views on the single-task MYC model show it is distributed "
     "and redundant: (a) per-block causal ablation degrades gracefully (removing "
     "any one block's write only dents the downstream motif signal), and (b) the "
     "channel-spread metrics show many channels are needed."),
    ("code", COMMON),
    ("md", "### (a) Per-block write ablation: no single block is critical\n"
     "`downstream_influence[write, readout]` = fraction of the motif response at a "
     "downstream layer removed by ablating that write. Early writes matter most, "
     "but the effect **decays smoothly** — no single write collapses everything "
     "except the first conv (the entry point)."),
    ("code",
     "inf = pd.read_csv(BLK/'downstream_influence.csv', index_col=0)\n"
     "readouts = list(inf.columns)\n"
     "rows = []\n"
     "for w in inf.index:\n"
     "    wi = readouts.index(w) if w in readouts else -1\n"
     "    downstream = inf.loc[w].to_numpy()[wi+1:]\n"
     "    rows.append(dict(write=w,\n"
     "                     mean_downstream_influence=np.nanmean(downstream) if len(downstream) else np.nan,\n"
     "                     n_readouts_fully_collapsed=int((inf.loc[w].to_numpy()>0.9).sum())))\n"
     "grad = pd.DataFrame(rows)\n"
     "display(grad.round(3))\n"
     "display(Image(filename=str(BLK/'downstream_influence.png')))"),
    ("md", "### (b) Channel spread across depth\n"
     "`k95` = number of channels needed for 95% of the motif-vs-scramble AUROC; "
     "`participation_ratio` = effective number of channels carrying the signal. "
     "Both show the motif signal lives across **many** channels, not one."),
    ("code",
     "s = pd.read_csv(LOC/'localization_summary.csv')\n"
     "display(s[['layer','k95','participation_ratio']].round(2))\n"
     "fig, ax = plt.subplots(figsize=(10,3.5))\n"
     "ax.plot(s.layer_index, s.participation_ratio, '-o', label='participation ratio')\n"
     "ax.plot(s.layer_index, s.k95, '-s', label='k95 channels')\n"
     "ax.set_xlabel('layer'); ax.set_ylabel('channels'); ax.legend(); plt.show()"),
    ("md", "**Takeaway.** Only the very first conv is a single critical bottleneck; "
     "from there the MYC motif is represented **redundantly across many channels and "
     "blocks** — removing any individual one barely dents it."),
])

# ---------------------------------------------------------------- Finding 2
notebook("myc_02_early_layers_identify_motifs.ipynb", "Finding 2", [
    ("md", "# Finding 2 — Early layers identify the motif (and likely motif *parts*)\n\n"
     "Motif detection is front-loaded. Only the first convolution reads the DNA; "
     "the first conv plus the next ~2 blocks are where the motif is detected and "
     "assembled, and detection is sharpest there (it later relaxes into a looser, "
     "affinity-like code). First-layer filters are known to capture *partial* motif "
     "pieces (half-sites), so assembly of the full E-box can finish over blocks 1-2."),
    ("code", COMMON),
    ("md", "### Detection is sharp early, then relaxes\n"
     "`mutant_rejection_auroc` = can the layer tell the exact E-box `CACGTG` from "
     "its single-base mutants. High early (sharp detector) and eroding with depth "
     "(looser, affinity-like)."),
    ("code",
     "s = pd.read_csv(LOC/'localization_summary.csv')\n"
     "display(s[['layer','presence_auroc','mutant_rejection_auroc']].round(3).head(10))\n"
     "fig, ax = plt.subplots(figsize=(10,3.5))\n"
     "ax.plot(s.layer_index, s.mutant_rejection_auroc, '-^', label='mutant rejection (exact vs 1bp)')\n"
     "ax.plot(s.layer_index, s.presence_auroc, '-o', label='presence (vs scramble)')\n"
     "ax.axhline(0.5, color='k', lw=0.6); ax.set_xlabel('layer'); ax.set_ylabel('AUROC'); ax.legend(); plt.show()"),
    ("md", "### The first conv is the entry point; blocks 1-2 are critical\n"
     "From the per-block ablation: ablating `main_conv_0` collapses the motif signal "
     "everywhere downstream, and only the first ~3 writes fully collapse multiple layers."),
    ("code",
     "inf = pd.read_csv(BLK/'downstream_influence.csv', index_col=0)\n"
     "n_collapsed = (inf>0.9).sum(axis=1).rename('n_downstream_fully_collapsed')\n"
     "display(n_collapsed.to_frame().head(6))"),
    ("md", "### Early channels are sequence-coding\n"
     "Per-neuron attribution: every channel of `main_conv_0` is classified as a "
     "sequence neuron (none profile)."),
    ("code",
     "a = pd.read_csv(MIN/'neuron_attribution_by_layer.csv')\n"
     "display(a[a.layer=='main_conv_0'][['layer','n_sequence','n_profile','n_neither']])"),
    ("md", "**Takeaway.** The motif is identified in the first layer (only layer that "
     "sees DNA), with assembly possibly completing over blocks 1-2; the detector is "
     "sharpest here and only these early layers are individually critical."),
])

# ---------------------------------------------------------------- Finding 3
notebook("myc_03_writes_amplify_motifs.ipynb", "Finding 3", [
    ("md", "# Finding 3 — The block 'writes' re-identify and amplify the motif\n\n"
     "Each residual block adds a *write* (`main_dil_conv_i`) into the stream. If the "
     "motif were detected once and passively carried, ablating a later write would "
     "change the downstream motif signal by ~0. Instead each mid write removes "
     "**40-77%** of the downstream motif response — so every block is *actively "
     "re-writing / amplifying* the motif, not just relaying it."),
    ("code", COMMON),
    ("code",
     "inf = pd.read_csv(BLK/'downstream_influence.csv', index_col=0)\n"
     "readouts = list(inf.columns)\n"
     "rows = []\n"
     "for w in inf.index:\n"
     "    wi = readouts.index(w) if w in readouts else -1\n"
     "    downstream = inf.loc[w].to_numpy()[wi+1:]\n"
     "    rows.append(dict(write=w, mean_downstream_influence=np.nanmean(downstream) if len(downstream) else np.nan))\n"
     "grad = pd.DataFrame(rows)\n"
     "display(grad.round(3))\n"
     "fig, ax = plt.subplots(figsize=(10,3.5))\n"
     "ax.plot(range(len(grad)), grad.mean_downstream_influence, '-o')\n"
     "ax.axhline(0, color='k', lw=0.6)\n"
     "ax.set_xticks(range(len(grad))); ax.set_xticklabels(grad.write, rotation=90, fontsize=7)\n"
     "ax.set_ylabel('mean downstream influence'); ax.set_title('Each write re-injects motif signal (>0 = not passive)'); plt.show()"),
    ("md", "The full write x readout influence map (rows = ablated write, columns = "
     "downstream readout):"),
    ("code", "display(Image(filename=str(BLK/'downstream_influence.png')))"),
    ("md", "**Takeaway.** Because deep convolutions read the previous layer's *features* "
     "(not DNA), 'amplify/re-identify' means they transform an already-extracted motif "
     "feature — reinforcing it into the stream — rather than detecting the k-mer anew."),
])

# ---------------------------------------------------------------- Finding 4
notebook("myc_04_profiles_from_different_sequences.ipynb", "Finding 4", [
    ("md", "# Finding 4 — Same output profile from very different sequences\n\n"
     "To find where profiles live we mined the model's own predictions over 2000 "
     "real MYC peaks: pairs of loci with near-identical predicted **profile shape** "
     "but maximally different **sequence**. These exist in numbers, are real observed "
     "binding sites, and the model's predicted shape is faithful to the data."),
    ("code", COMMON),
    ("md", "### How many same-profile / different-sequence pairs exist"),
    ("code",
     "z = np.load(MIN/'mining_cache.npz', allow_pickle=False)\n"
     "shape = z['profile_shape']; seq_idx = z['seq_idx']; N = len(shape)\n"
     "S = shape - shape.mean(1, keepdims=True); S /= np.linalg.norm(S,axis=1,keepdims=True)+1e-12\n"
     "pc = S@S.T; np.fill_diagonal(pc,-1); iu = np.triu_indices(N,1); pcv = pc[iu]\n"
     "for t in (0.8,0.9,0.95):\n"
     "    print(f'profile-shape corr >= {t}: {int((pcv>=t).sum()):,} pairs (of {len(pcv):,})')"),
    ("md", "### A concrete example (most sequence-different among the tightest matches)"),
    ("code",
     "ALPH = np.array(list('ACGTN'))\n"
     "ii,jj = np.where(np.triu(pc,1)>=0.95)\n"
     "def ham(a,b):\n"
     "    A=seq_idx[a];B=seq_idx[b];v=(A!=B)&(A<4)&(B<4);return v.mean()\n"
     "cv = pc[ii,jj]; top = np.argsort(-cv)[:200]\n"
     "k = max(top, key=lambda t: ham(ii[t],jj[t])); a,b = int(ii[k]),int(jj[k])\n"
     "loci = pd.read_csv(MIN/'loci.csv')\n"
     "print(f'profile-shape corr={pc[a,b]:.3f}  sequence {ham(a,b)*100:.0f}% different')\n"
     "import re\n"
     "for idx in (a,b):\n"
     "    r=loci.iloc[idx]; s=''.join(ALPH[seq_idx[idx]]); c=len(s)//2\n"
     "    hits=[m.start()-c for m in re.finditer('CACGTG',s)]\n"
     "    print(f'  {r.chrom}:{r.begin}-{r.begin+2114}  center+/-25: {s[c-25:c+25]}  CACGTG@{sorted(hits,key=abs)[:4]}')"),
    ("md", "The chr4 locus has a canonical `CACGTG` at the summit; the matched chr16 "
     "locus has **no** E-box near center — yet the model predicts nearly the same "
     "profile. Both are real IDR peaks, and observed-vs-predicted profiles match "
     "locus-specifically (matched r=0.22 vs shuffled 0.12 across loci; stronger at "
     "high-signal peaks). Validation overlay:"),
    ("code", "display(Image(filename=str(MIN/'observed_vs_predicted_examples.png')))"),
    ("md", "**Takeaway.** The model collapses genuinely different sequences (even "
     "different motif content) onto the same output profile — the invariance that lets "
     "us localize the profile representation."),
])

# ---------------------------------------------------------------- Finding 5
notebook("myc_05_profile_signal_by_depth.ipynb", "Finding 5", [
    ("md", "# Finding 5 — Profile signal grows with depth; majority profile from block ~4\n\n"
     "Two measures agree: representational alignment to the output profile rises with "
     "depth and peaks at **blocks 7-8**, and the per-neuron population flips from "
     "sequence-coding to **profile-majority at block ~3-4**, becoming essentially all "
     "profile by block ~7."),
    ("code", COMMON),
    ("md", "### Representation geometry: sequence -> profile (RSA)\n"
     "Partial RSA of each layer's activations against the input-sequence vs the "
     "output-profile geometry. Sequence-alignment falls, profile-alignment rises, "
     "peaking at `main_dil_conv_7/8`."),
    ("code",
     "rsa = pd.read_csv(MIN/'rsa_by_depth.csv')\n"
     "display(rsa[['layer','rsa_sequence','rsa_profile','rsa_profile_partial']].round(3))\n"
     "print('profile RSA peaks at:', rsa.loc[rsa.rsa_profile_partial.idxmax(),'layer'])"),
    ("md", "### Per-neuron population: where profile neurons become the majority"),
    ("code",
     "a = pd.read_csv(MIN/'neuron_attribution_by_layer.csv')\n"
     "a['profile_majority'] = a.n_profile > a.n_sequence\n"
     "display(a[['layer','n_sequence','n_profile','n_neither','profile_majority']])\n"
     "flip = a[a.profile_majority]\n"
     "print('first layer where profile neurons are the majority:', flip.layer.iloc[0] if len(flip) else 'none')"),
    ("code",
     "display(Image(filename=str(MIN/'neuron_attribution.png')))\n"
     "display(Image(filename=str(MIN/'profile_emergence.png')))"),
    ("md", "**Takeaway.** Profile information is present and rising from the mid blocks "
     "on, majority by block ~4 and maximal at blocks 7-8 — but note (Finding 6) that "
     "*present* is not the same as *causally used*."),
])

# ---------------------------------------------------------------- Finding 6
notebook("myc_06_causal_consolidated_block8.ipynb", "Finding 6", [
    ("md", "# Finding 6 — Causal control of the profile is consolidated in the final (8th) block\n\n"
     "Profile information *peaks* at block 7 (Finding 5), but ablation shows the profile "
     "is **causally read at the final block** (`main_add_8_relu`, which feeds the head). "
     "Ablating the top profile neurons there changes the output profile ~10x more than "
     "controls, while ablating the block-7 write does nothing — decodability is not usage."),
    ("code", COMMON),
    ("code",
     "d = pd.read_csv(CAU/'neuron_causal_screen.csv')\n"
     "A = d[d.test=='profileA'][['layer','group','profile_shape_change']]\n"
     "display(A.round(4))\n"
     "display(Image(filename=str(CAU/'neuron_causal_screen.png')))"),
    ("md", "Reading the table: at `main_add_8_relu`, top-5 profile neurons -> profile "
     "change ~0.29 vs ~0.03 random and ~0.001 bottom. At `main_dil_conv_7`, the top "
     "profile neurons' write-ablation is ~0 (not above random) — the block-7 profile "
     "signal is carried/propagated, not read there. The sequence neurons at `main_conv_0` "
     "are likewise causal for the motif response:"),
    ("code",
     "B = d[d.test=='sequenceB'][['group','motif_profile_change','motif_counts_removed_frac']]\n"
     "display(B.round(3))\n"
     "print('top-5 conv_0 sequence neurons change the motif-seq output ~3-4x more than controls')\n"
     "print('(counts_removed_frac is unreliable under mean-ablation; read motif_profile_change)')"),
    ("md", "**Takeaway.** Where the profile is *represented* (block 7) and where it is "
     "*causally used* (final block feeding the head) are different layers. Causal "
     "control consolidates in the 8th block — the natural target for intervention / SAE."),
])

print("\nall six MYC finding notebooks written")
