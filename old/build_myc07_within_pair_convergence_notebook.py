#!/usr/bin/env python3
"""Builder for myc_07_within_pair_convergence.ipynb (constructs the notebook JSON only;
does NOT execute any analysis). Run from the repo root."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
co = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# myc_07 — Which neurons *converge* across same-profile / different-sequence pairs

**Question.** The model maps many *different* MYC sequences onto the *same* predicted profile
(F-024). For that to happen, the signal must converge somewhere in the trunk — at some depth
the activations of the two sequences have to start looking the same. Treating each
same-profile pair as a repeated "measurement" of one profile with the **sequence varied as
noise**, which individual neurons read the **same value again and again across the pairs**?
Averaging over many different-sequence pairs cancels the sequence-specific variation and
leaves the neurons that are locked to the output profile.

**Model.** MYC single-task, ENCODE `ENCSR000DLZ` fold_0, GRCh38 (E-box `CACGTG`),
profile head. Reads only the cached mining representation — **no new model inference**.

**Method.** Reuse the mined pairs from `run_profile_mining.py`:
- **same-profile** = different-sequence pairs the model maps to the same predicted profile
  (high sequence-distance, bottom-5% profile-distance),
- **different-profile** (control / noise floor) = different-sequence pairs the model maps to
  *different* profiles, matched to the same-profile set on sequence distance.

Each neuron = one (layer × channel); its activation at a locus is a 20-bin spatial vector,
z-scored per bin across loci (so the vector keeps firing *level*, not just shape). For a pair
we measure **agreement** = cosine similarity of the two loci's vectors (1 = identical).
Per neuron:
- **consistency** = mean agreement over all same-profile pairs — the primary ranking:
  high ⇒ the neuron looks the same again and again when the profile is held fixed;
- **frequency** = fraction of same-profile pairs with agreement > 0.5 — the literal
  "shows up again and again as the same";
- the **different-profile control** is the noise floor: a neuron that is also consistent
  when the profile *differs* is not profile-specific (it is low-information / always-on), so
  we flag profile-convergence neurons as those whose same-profile consistency significantly
  exceeds their different-profile consistency (label-permutation null + BH-FDR).

Then: plot consistency **by depth** (the convergence curve), cross-check the per-neuron
ranking against the F-014 partial-RSA "profile neurons", and shortlist channels for the
causal test.

**Builds on.** F-024 (different sequences → same profile), F-014 / F-025 (per-neuron
sequence→profile attribution by depth), F-015 (same-profile pairs converge ~block 7),
F-026 (profile is causally read at block 8).

**What it can't show.** Correlational — a neuron converging across same-profile pairs is a
*candidate* profile carrier, not proof it is *used*. The causal test (single-channel
mean-ablation) is the separate follow-up this screen feeds.""")

co(r"""import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# reuse the exact RDM helper used to build the mined pairs
from run_profile_mining import correlation_rdm

RESULTS = Path("results/profile_mining_myc")          # sits next to mining_cache.npz
FIGDIR  = Path("figures/myc_07_within_pair_convergence")
FIGDIR.mkdir(parents=True, exist_ok=True)

SEED = 20261202                                       # same seed as run_profile_mining
TAU  = 0.5                                            # agreement threshold for the frequency metric

# colorblind-safe palette (Wong 2011)
C_SAME, C_CTRL = "#0072B2", "#D55E00"

z = np.load(RESULTS / "mining_cache.npz", allow_pickle=False)
LAYERS = list(z["layers"].astype(str))
N = len(z["profile_shape"])
print(f"loci N={N}, layers={len(LAYERS)}, rep shape per layer = {z['rep__' + LAYERS[0]].shape}")

# F-014 per-neuron partial-RSA attribution (profile_score / sequence_score / kind)
attr = pd.read_csv(RESULTS / "neuron_attribution.csv")
print("attribution rows:", len(attr), "| columns:", list(attr.columns))""")

co(r'''def reconstruct_pairs():
    """Rebuild the same-profile and seq-matched different-profile pair index sets using the
    identical recipe/seed as run_profile_mining.analysis(). Pair indices address the
    flattened upper-triangular (k=1) pair vector of the N loci."""
    rdm_profile = correlation_rdm(z["profile_shape"])
    onehot = np.eye(5, dtype=np.float32)[z["seq_idx"].astype(int)][:, :, :4].reshape(N, -1)
    rdm_seq = correlation_rdm(onehot)
    pr, sq = rdm_profile, rdm_seq
    hi_seq = sq >= np.quantile(sq, 0.6)                       # genuinely different sequences
    same = hi_seq & (pr <= np.quantile(pr[hi_seq], 0.05))     # same predicted profile
    diff = hi_seq & (pr >= np.quantile(pr[hi_seq], 0.5))      # different predicted profile
    ti = np.where(same)[0]
    bins = np.quantile(sq[ti], np.linspace(0, 1, 11))         # match control to test on seq-dist
    control, local = [], np.random.default_rng(SEED)
    for lo, h in zip(bins[:-1], bins[1:]):
        pool = np.where(diff & (sq >= lo) & (sq < h))[0]
        want = int(((sq[ti] >= lo) & (sq[ti] < h)).sum())
        if len(pool) and want:
            control.extend(local.choice(pool, min(want, len(pool)), replace=False))
    ci = np.array(control, int)
    iu = np.triu_indices(N, k=1)                              # flat pair index -> (locus_a, locus_b)
    return ti, ci, pr, sq, iu

def pair_endpoints(idx, iu):
    return iu[0][idx], iu[1][idx]

def zscore_layer(name):
    """(N, bins, C) activations, z-scored per (bin, channel) across loci. Keeps firing LEVEL
    (we do NOT mean-center within a locus), so a neuron that encodes the profile as an overall
    activation level is captured, not only spatial shape."""
    rep = z[f"rep__{name}"].astype(np.float64)
    return (rep - rep.mean(0, keepdims=True)) / (rep.std(0, keepdims=True) + 1e-8)

def pair_agreement(rep_z, A, B, chunk=4000):
    """Per pair, per channel: cosine similarity of the two loci's 20-bin z-scored vectors.
    1 = the two activations look the same. Returns (n_pairs, C)."""
    C = rep_z.shape[-1]
    out = np.empty((len(A), C), np.float32)
    for s in range(0, len(A), chunk):
        a = rep_z[A[s:s + chunk]]; b = rep_z[B[s:s + chunk]]          # (m, bins, C)
        dot = (a * b).sum(axis=1)                                     # (m, C)
        na = np.sqrt((a * a).sum(axis=1)); nb = np.sqrt((b * b).sum(axis=1))
        out[s:s + chunk] = dot / (na * nb + 1e-12)
    return out

def perm_null_pvals(g_same_sub, g_ctrl_sub, obs_delta_sub, n_perm=1000, seed=0):
    """One-sided label-permutation p that consistency_same - consistency_ctrl > 0, per channel,
    on a subsample. Returns (p, null_mean, null_sd)."""
    r = np.random.default_rng(seed)
    pooled = np.concatenate([g_same_sub, g_ctrl_sub], 0)             # (m, C)
    m, ns = pooled.shape[0], len(g_same_sub)
    ge = np.zeros(pooled.shape[1]); acc = np.zeros(pooled.shape[1]); acc2 = np.zeros(pooled.shape[1])
    for _ in range(n_perm):
        p = r.permutation(m)
        d = pooled[p[:ns]].mean(0) - pooled[p[ns:]].mean(0)
        ge += (d >= obs_delta_sub); acc += d; acc2 += d * d
    pval = (1.0 + ge) / (n_perm + 1.0)
    nmean = acc / n_perm
    nsd = np.sqrt(np.maximum(acc2 / n_perm - nmean ** 2, 0.0))
    return pval, nmean, nsd

def bh_fdr(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    q = np.empty(n); q[order] = (p[order] * n) / (np.arange(n) + 1)
    cummin = np.minimum.accumulate(q[order][::-1])[::-1]             # enforce monotonicity
    q[order] = np.clip(cummin, 0, 1)
    return q''')

md(r"""## Finding 1 — Reconstruct the mined pair sets and verify the control is sequence-matched

**Method.** Rebuild the same-profile and different-profile (sequence-matched) pair sets.
**Control check:** the two sets must have *overlapping* sequence-distance distributions (so any
difference in neuron behaviour isn't just driven by sequence) but *separated* profile-distance
distributions (so they really differ in the predicted profile).

**Expected.** Counts ≈ F-015 (~40.5k each; a <0.1% float-tie difference from the logged numbers
is fine). Sequence-distance distributions overlap; profile-distance clearly separated.""")

co(r"""ti, ci, pr, sq, iu = reconstruct_pairs()
print(f"same-profile / different-seq pairs : {len(ti)}")
print(f"different-profile (seq-matched)    : {len(ci)}")
print(f"(F-015 logged: n_test=40506, n_control=40505)")

print("\nsequence-distance (should OVERLAP):")
print(f"  same-profile mean={sq[ti].mean():.4f}   diff-profile mean={sq[ci].mean():.4f}")
print("profile-distance (should be SEPARATED):")
print(f"  same-profile mean={pr[ti].mean():.4f}   diff-profile mean={pr[ci].mean():.4f}")

A_same, B_same = pair_endpoints(ti, iu)
A_ctrl, B_ctrl = pair_endpoints(ci, iu)""")

co(r"""fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bins = np.linspace(0, max(sq[ti].max(), sq[ci].max()), 60)
ax[0].hist(sq[ti], bins=bins, alpha=0.6, density=True, color=C_SAME, label=f"same-profile (n={len(ti)})")
ax[0].hist(sq[ci], bins=bins, alpha=0.6, density=True, color=C_CTRL, label=f"diff-profile (n={len(ci)})")
ax[0].set_title("Sequence distance — matched (control is valid)")
ax[0].set_xlabel("1 − Pearson over one-hot sequence"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
bins = np.linspace(0, max(pr[ti].max(), pr[ci].max()), 60)
ax[1].hist(pr[ti], bins=bins, alpha=0.6, density=True, color=C_SAME, label="same profile")
ax[1].hist(pr[ci], bins=bins, alpha=0.6, density=True, color=C_CTRL, label="different profile")
ax[1].set_title("Profile distance — separated (the contrast we exploit)")
ax[1].set_xlabel("1 − Pearson over predicted profile shape"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=8)
fig.suptitle("Finding 1: both pair sets vary the SEQUENCE equally; only the PROFILE differs", y=1.03)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"f1_pair_control_validity.{ext}", dpi=150, bbox_inches="tight")
plt.show()""")

md(r"""**Result 1.** _pending run_ — confirm counts, sequence-distance overlap, profile-distance separation.""")

md(r"""## Finding 2 — Per-neuron convergence across same-profile pairs, by depth

**Method.** For every neuron compute **consistency** = mean within-pair agreement (cosine of the
two 20-bin z-scored activation vectors) over *all* same-profile pairs, and **frequency** =
fraction of same-profile pairs with agreement > 0.5. Compute the same two on the
different-profile control (noise floor). The **convergence gap** = consistency_same −
consistency_ctrl isolates agreement that is specific to the profile. Averaged by layer, the
gap is the convergence curve: where the two different sequences' activations start to look the
same *because* the profile is shared.

**Expected (from F-015/F-024/F-025).** Low same-vs-control gap in `main_conv_0` (there the two
different sequences still look different; any agreement is just the shared E-box, present in
the control too), rising with depth and peaking in blocks 7–8 where the profile is represented.""")

co(r"""rows = []
SUB = 10000       # pairs per set for the permutation null (speed/memory); point estimates use ALL pairs
for li, layer in enumerate(LAYERS):
    repz = zscore_layer(layer)
    g_same = pair_agreement(repz, A_same, B_same)       # (n_same, C) cosine agreement
    g_ctrl = pair_agreement(repz, A_ctrl, B_ctrl)       # (n_ctrl, C)
    consistency_same = g_same.mean(0)                   # (C,)
    consistency_ctrl = g_ctrl.mean(0)
    freq_same = (g_same > TAU).mean(0)
    freq_ctrl = (g_ctrl > TAU).mean(0)
    gap = consistency_same - consistency_ctrl           # profile-specific convergence

    # label-permutation null for the gap (seeded per layer)
    rs = np.random.default_rng(SEED + li)
    si = rs.choice(len(g_same), min(SUB, len(g_same)), replace=False)
    ci_ = rs.choice(len(g_ctrl), min(SUB, len(g_ctrl)), replace=False)
    gs_sub, gc_sub = g_same[si], g_ctrl[ci_]
    obs_sub = gs_sub.mean(0) - gc_sub.mean(0)
    pval, nmean, nsd = perm_null_pvals(gs_sub, gc_sub, obs_sub, n_perm=1000, seed=SEED + li)

    for c in range(repz.shape[-1]):
        rows.append(dict(layer_index=li, layer=layer, channel=c,
                         consistency_same=float(consistency_same[c]),
                         consistency_ctrl=float(consistency_ctrl[c]),
                         convergence_gap=float(gap[c]),
                         freq_same=float(freq_same[c]), freq_ctrl=float(freq_ctrl[c]),
                         obs_sub=float(obs_sub[c]), pval=float(pval[c]),
                         null_mean=float(nmean[c]), null_sd=float(nsd[c])))
    print(f"  {layer:18s} consistency_same mean={consistency_same.mean():+.3f} "
          f"max={consistency_same.max():+.3f} | gap mean={gap.mean():+.3f}", flush=True)

inv = pd.DataFrame(rows)
inv["qval"] = bh_fdr(inv["pval"].values)
inv["z_vs_null"] = (inv["obs_sub"] - inv["null_mean"]) / (inv["null_sd"] + 1e-12)
print("\ncomputed convergence metrics for", len(inv), "neurons")""")

co(r"""by_layer = (inv.groupby(["layer_index", "layer"])
            .agg(consistency_same=("consistency_same", "mean"),
                 consistency_ctrl=("consistency_ctrl", "mean"),
                 gap_mean=("convergence_gap", "mean"),
                 gap_max=("convergence_gap", "max"),
                 n_sig=("qval", lambda s: int((s < 0.05).sum())))
            .reset_index().sort_values("layer_index"))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
x = np.arange(len(by_layer))
ax[0].plot(x, by_layer.consistency_same, "-o", color=C_SAME, label="same-profile (convergence)")
ax[0].plot(x, by_layer.consistency_ctrl, "-o", color=C_CTRL, label="diff-profile (noise floor)")
ax[0].plot(x, by_layer.gap_max, "--", color="gray", label="best channel (gap)")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_ylabel("within-pair agreement (cosine)")
ax[0].set_title("Convergence curve: same-profile activations grow alike with depth")
ax[0].set_xticks(x); ax[0].set_xticklabels(by_layer.layer, rotation=90, fontsize=6); ax[0].legend(fontsize=8)
ax[1].bar(x, by_layer.n_sig, color=C_SAME)
ax[1].set_ylabel("# channels with profile-specific convergence (q<0.05)")
ax[1].set_title("How many neurons are consistently the same (profile-specific) by depth")
ax[1].set_xticks(x); ax[1].set_xticklabels(by_layer.layer, rotation=90, fontsize=6)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"f2_convergence_by_depth.{ext}", dpi=150, bbox_inches="tight")
plt.show()
by_layer""")

md(r"""**Result 2.** _pending run_ — report where the same-profile curve lifts off the noise floor,
the peak layer, and whether it matches the F-015 block-7 convergence / F-026 block-8 readout.""")

md(r"""## Finding 3 — Which neurons are *consistently* the same (and significant), per depth

**Method.** Rank neurons by same-profile `consistency`; require the profile-specific gap to pass
the permutation null (BH-FDR q<0.05 across all 26×64 neurons) so we drop neurons that are the
same everywhere for trivial, sequence-independent reasons. Report the top neurons and their
`frequency` (how often they actually land as "the same"), plus the per-layer counts.

**Expected.** Few/none pass in conv_0; many in blocks 6–8.""")

co(r"""sig = inv[inv.qval < 0.05].sort_values("consistency_same", ascending=False)
print(f"profile-specific convergence neurons (q<0.05): {len(sig)} of {len(inv)}")
print("\nTop 15 by same-profile consistency (among significant):")
cols = ["layer", "channel", "consistency_same", "consistency_ctrl", "freq_same", "freq_ctrl", "z_vs_null", "qval"]
print(sig.head(15)[cols].to_string(index=False))

print("\nTop 15 by raw same-profile consistency (ignoring the control) — to show WHY the floor matters:")
print(inv.sort_values("consistency_same", ascending=False).head(15)[cols].to_string(index=False))""")

md(r"""**Result 3.** _pending run_ — note whether the raw-consistency top list is polluted by
always-on neurons (high consistency_ctrl) that the floor/FDR removes.""")

md(r"""## Finding 4 — Does the convergence ranking agree with the F-014 "profile neurons"?

**Method.** Merge with the F-014 per-neuron partial-RSA `profile_score` / `kind`. (1) Spearman
between `consistency_same` (and the `convergence_gap`) and `profile_score` across all neurons;
(2) among F-014 `kind=="profile"` neurons, fraction that reach q<0.05 convergence; (3) baseline:
`main_conv_0` (all-sequence in F-014) should sit near the noise floor.

**Expected.** Positive agreement; conv_0 near the floor, block-7/8 profile neurons on top.""")

co(r"""m = inv.merge(attr[["layer", "channel", "profile_score", "sequence_score", "kind"]],
              on=["layer", "channel"], how="left")

def spearman(a, b):
    a = pd.Series(a).rank().values; b = pd.Series(b).rank().values
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

print(f"Spearman(consistency_same, F-014 profile_score) = {spearman(m.consistency_same, m.profile_score):.3f}")
print(f"Spearman(convergence_gap,  F-014 profile_score) = {spearman(m.convergence_gap,  m.profile_score):.3f}")

prof = m[m.kind == "profile"]; seqn = m[m.kind == "sequence"]
print(f"\nF-014 'profile' neurons:  {len(prof):3d} | q<0.05 convergence: "
      f"{int((prof.qval < 0.05).sum())} ({(prof.qval < 0.05).mean()*100:.0f}%)")
print(f"F-014 'sequence' neurons: {len(seqn):3d} | q<0.05 convergence: "
      f"{int((seqn.qval < 0.05).sum())} ({(seqn.qval < 0.05).mean()*100:.0f}%)")

cz = m[m.layer == "main_conv_0"]; pk = m[m.layer == "main_dil_conv_7"]
print(f"\nBASELINE main_conv_0:    mean gap={cz.convergence_gap.mean():+.3f}, q<0.05 = {int((cz.qval<0.05).sum())}/64")
print(f"PEAK     main_dil_conv_7: mean gap={pk.convergence_gap.mean():+.3f}, q<0.05 = {int((pk.qval<0.05).sum())}/64")""")

co(r"""fig, ax = plt.subplots(figsize=(6.4, 5.6))
kinds = {"sequence": "#0072B2", "profile": "#D55E00", "neither": "lightgray"}
for k, col in kinds.items():
    d = m[m.kind == k]
    ax.scatter(d.profile_score, d.consistency_same, s=10, alpha=0.6, color=col, label=f"F-014 {k}")
rho = spearman(m.consistency_same, m.profile_score)
ax.set_xlabel("F-014 partial-RSA profile_score")
ax.set_ylabel("same-profile consistency (this notebook)")
ax.set_title(f"Convergence ranking vs F-014 profile-coding\nSpearman rho = {rho:.2f}  (n={len(m)} neurons)")
ax.legend(fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"f4_overlap_with_f014.{ext}", dpi=150, bbox_inches="tight")
plt.show()""")

md(r"""**Result 4.** _pending run_.""")

md(r"""## Finding 5 — Shortlist of convergence neurons for the causal follow-up

**Method.** Rank the top same-profile-consistency neurons (requiring q<0.05) at the two depths
that matter: the F-015/F-025 representation peak (`main_dil_conv_7`) and the F-026 causal-readout
block (`main_add_8_relu`). Compare against the F-014 top-5 profile-score neurons and the channels
flagged in the project TODO / F-026 (`main_dil_conv_7` = {50,55,10,49,19}). These feed the
single-channel mean-ablation causal test (separate notebook — requires model inference).""")

co(r"""TODO_DIL7 = {50, 55, 10, 49, 19}
for layer in ("main_dil_conv_7", "main_add_8_relu", "main_conv_0"):
    d = inv[(inv.layer == layer) & (inv.qval < 0.05)]
    top = d.nlargest(5, "consistency_same")[["channel", "consistency_same", "convergence_gap", "freq_same", "qval"]]
    a = attr[attr.layer == layer]
    top_prof = sorted(a.nlargest(5, "profile_score").channel.tolist())
    print(f"\n=== {layer} ===")
    print("top-5 by convergence (q<0.05):", top.channel.tolist())
    print("top-5 by F-014 profile_score :", top_prof)
    if layer == "main_dil_conv_7":
        print("TODO/F-026 dil7 set          :", sorted(TODO_DIL7))
    print(top.to_string(index=False))

shortlist = (inv[(inv.layer.isin(["main_dil_conv_7", "main_add_8_relu"])) & (inv.qval < 0.05)]
             .sort_values(["layer", "consistency_same"], ascending=[True, False])
             .groupby("layer").head(5))
print("\nCausal-test shortlist:")
print(shortlist[["layer", "channel", "consistency_same", "convergence_gap", "freq_same", "qval"]].to_string(index=False))""")

md(r"""**Result 5.** _pending run_.""")

md(r"""## Save artifacts""")

co(r"""inv.to_csv(RESULTS / "within_pair_convergence.csv", index=False)
by_layer.to_csv(RESULTS / "within_pair_convergence_by_layer.csv", index=False)

meta = dict(
    notebook="myc_07_within_pair_convergence.ipynb",
    model="models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000",
    head="profile (mined predicted-profile shape)",
    fold=0, seed=SEED, n_loci=int(N), tau=TAU,
    n_same_pairs=int(len(ti)), n_diff_pairs=int(len(ci)),
    inputs=dict(cache=str(RESULTS / "mining_cache.npz"),
                attribution=str(RESULTS / "neuron_attribution.csv")),
    metric="per-pair agreement = cosine of per-bin z-scored 20-bin activation vectors; "
           "consistency = mean agreement over same-profile pairs; "
           "frequency = fraction agreement>TAU; gap = consistency_same - consistency_ctrl",
    null="label permutation on the gap, 1000 perms, 10000-pair subsample/set, BH-FDR over 1664 neurons",
    builds_on=["F-014", "F-015", "F-024", "F-025", "F-026"],
    no_new_inference=True)
with open(RESULTS / "within_pair_convergence_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("saved:")
print(" ", RESULTS / "within_pair_convergence.csv")
print(" ", RESULTS / "within_pair_convergence_by_layer.csv")
print(" ", RESULTS / "within_pair_convergence_meta.json")
print("  figures ->", FIGDIR)""")

md(r"""## Summary & next step

_Pending run._ This screen ranks neurons by how consistently they read the **same value across
same-profile / different-sequence pairs** — i.e. which neurons the signal converges onto once
the sequence noise is averaged away — using the different-profile control only as a noise floor
to drop always-on neurons. It then checks that ranking against the independent F-014 attribution
and shortlists channels.

**Correlational.** The direct follow-up is the single-channel causal test: mean-ablate each
shortlisted `main_dil_conv_7` / `main_add_8_relu` neuron (vs matched-random and bottom-ranked
controls) and measure the profile-shape change — extending F-026 from the top-5 *group* to
*individual* channels. That requires model inference and lives in a separate notebook.""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "myc_07_within_pair_convergence.ipynb")
print("wrote myc_07_within_pair_convergence.ipynb with", len(cells), "cells")
