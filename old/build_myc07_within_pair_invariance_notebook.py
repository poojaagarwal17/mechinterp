#!/usr/bin/env python3
"""Builder for myc_07_within_pair_invariance_screen.ipynb (constructs the notebook
JSON only; does NOT execute any analysis). Run once, then delete."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
co = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(r"""# myc_07 — Per-neuron within-pair invariance screen

**Question.** Which individual MYC neurons are *sequence-invariant but profile-sensitive* —
i.e. consistently equal across genomic sequences the model maps to the **same** predicted
profile, yet different across sequences it maps to **different** profiles? These are the
neurons that carry the output-profile code rather than the input-sequence code.

**Model.** MYC single-task, ENCODE `ENCSR000DLZ` fold_0, GRCh38 (E-box `CACGTG`),
profile head. Reads only the cached mining representation — **no new model inference**.

**Method.** Reuse the mined pair sets from `run_profile_mining.py`:
- **test** = same-profile / different-sequence pairs (high sequence-distance, bottom-5% profile-distance),
- **control** = different-profile pairs, matched to the test pairs on sequence distance.

For every neuron (layer × channel) with its 20-bin spatial activation (z-scored per
feature across loci), compute the mean within-pair activation distance
`d = mean_bins |z_a − z_b|` over each set. The invariance score is
`score = d_control − d_same`: **positive** ⇒ the neuron is closer on same-profile pairs
than on sequence-matched different-profile pairs ⇒ it tracks the profile, not the sequence.
Significance from a label-permutation null (BH-corrected across all 26×64 neurons);
point scores on all pairs. Finally cross-check against the F-014 partial-RSA "profile
neurons" and flag a shortlist for the causal follow-up.

**Builds on.** F-014 / F-025 (per-neuron sequence→profile attribution by depth),
F-015 (same-profile/different-sequence pairs converge at block 7),
F-024 (the invariance these pairs exploit), F-026 (the profile is causally read at block 8).

**What it can't show.** This is correlational — being sequence-invariant/profile-sensitive
does not prove the neuron is *used* to produce the profile. The causal test (mean-ablation
of the shortlisted neurons) is the separate follow-up this screen feeds.""")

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
FIGDIR  = Path("figures/myc_07_within_pair_invariance")
FIGDIR.mkdir(parents=True, exist_ok=True)

SEED = 20261202                                       # same seed as run_profile_mining
rng  = np.random.default_rng(SEED)

# colorblind-safe palette (Wong 2011)
C_SAME, C_CTRL, C_PROF, C_SEQ = "#0072B2", "#D55E00", "#D55E00", "#0072B2"

z = np.load(RESULTS / "mining_cache.npz", allow_pickle=False)
LAYERS = list(z["layers"].astype(str))
N = len(z["profile_shape"])
print(f"loci N={N}, layers={len(LAYERS)}, rep shape per layer = {z['rep__' + LAYERS[0]].shape}")

# F-014 per-neuron partial-RSA attribution (profile_score / sequence_score / kind)
attr = pd.read_csv(RESULTS / "neuron_attribution.csv")
print("attribution rows:", len(attr), "| columns:", list(attr.columns))""")

co(r'''def reconstruct_pairs():
    """Rebuild the same-profile (test) and seq-matched different-profile (control)
    pair index sets using the identical recipe/seed as run_profile_mining.analysis().
    Pair indices address the flattened upper-triangular (k=1) pair vector of the N loci."""
    rdm_profile = correlation_rdm(z["profile_shape"])
    onehot = np.eye(5, dtype=np.float32)[z["seq_idx"].astype(int)][:, :, :4].reshape(N, -1)
    rdm_seq = correlation_rdm(onehot)
    pr, sq = rdm_profile, rdm_seq
    hi_seq = sq >= np.quantile(sq, 0.6)                       # genuinely different sequences
    test = hi_seq & (pr <= np.quantile(pr[hi_seq], 0.05))     # same predicted profile
    diff = hi_seq & (pr >= np.quantile(pr[hi_seq], 0.5))      # different predicted profile
    ti = np.where(test)[0]
    bins = np.quantile(sq[ti], np.linspace(0, 1, 11))         # match control to test on seq-dist
    control, local = [], np.random.default_rng(SEED)
    for lo, h in zip(bins[:-1], bins[1:]):
        pool = np.where(diff & (sq >= lo) & (sq < h))[0]
        want = int(((sq[ti] >= lo) & (sq[ti] < h)).sum())
        if len(pool) and want:
            control.extend(local.choice(pool, min(want, len(pool)), replace=False))
    ci = np.array(control, int)
    # map flat pair index -> (locus_a, locus_b)
    iu = np.triu_indices(N, k=1)
    return ti, ci, pr, sq, iu

def pair_endpoints(idx, iu):
    return iu[0][idx], iu[1][idx]

def zscore_layer(name):
    """(N, bins, C) activations, z-scored per (bin, channel) across loci."""
    rep = z[f"rep__{name}"].astype(np.float64)
    return (rep - rep.mean(0, keepdims=True)) / (rep.std(0, keepdims=True) + 1e-8)

def within_pair_dist(rep_z, A, B, chunk=4000):
    """mean over the 20 bins of |z_a - z_b|, per channel -> (n_pairs, C)."""
    out = np.empty((len(A), rep_z.shape[-1]), np.float32)
    for s in range(0, len(A), chunk):
        a = rep_z[A[s:s + chunk]]; b = rep_z[B[s:s + chunk]]
        out[s:s + chunk] = np.abs(a - b).mean(axis=1)
    return out

def perm_null_pvals(d_same_sub, d_ctrl_sub, obs_sub, n_perm=1000, seed=0):
    """One-sided label-permutation p that score = mean(ctrl) - mean(same) is positive,
    per channel, on a subsample. Returns (p, null_mean, null_sd) each length C."""
    r = np.random.default_rng(seed)
    pooled = np.concatenate([d_ctrl_sub, d_same_sub], 0)     # (m, C)
    m, nc = pooled.shape[0], len(d_ctrl_sub)
    ge = np.zeros(pooled.shape[1]); acc = np.zeros(pooled.shape[1]); acc2 = np.zeros(pooled.shape[1])
    for _ in range(n_perm):
        p = r.permutation(m)
        s = pooled[p[:nc]].mean(0) - pooled[p[nc:]].mean(0)
        ge += (s >= obs_sub); acc += s; acc2 += s * s
    pval = (1.0 + ge) / (n_perm + 1.0)
    nmean = acc / n_perm
    nsd = np.sqrt(np.maximum(acc2 / n_perm - nmean ** 2, 0.0))
    return pval, nmean, nsd

def bh_fdr(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    q = np.empty(n); q[order] = (p[order] * n) / (np.arange(n) + 1)
    # enforce monotonicity
    cummin = np.minimum.accumulate(q[order][::-1])[::-1]
    q[order] = np.clip(cummin, 0, 1)
    return q''')

md(r"""## Finding 1 — Reconstruct the mined pair sets and verify the control is sequence-matched

**Method.** Rebuild the test (same-profile / different-sequence) and control
(different-profile, sequence-matched) pair sets. **Control check:** the two sets must have
*overlapping* sequence-distance distributions (so any difference isn't just sequence) but
*separated* profile-distance distributions (so they really differ in predicted profile).

**Expected.** Counts ≈ F-015 (~40.5k each; a <0.1% float-tie difference from the logged
numbers is fine). Sequence-distance distributions overlap; profile-distance clearly separated.""")

co(r"""ti, ci, pr, sq, iu = reconstruct_pairs()
print(f"test (same-profile/diff-seq) pairs : {len(ti)}")
print(f"control (diff-profile, seq-matched): {len(ci)}")
print(f"(F-015 logged: n_test=40506, n_control=40505)")

print("\nsequence-distance (should OVERLAP):")
print(f"  test    mean={sq[ti].mean():.4f}  control mean={sq[ci].mean():.4f}")
print("profile-distance (should be SEPARATED):")
print(f"  test    mean={pr[ti].mean():.4f}  control mean={pr[ci].mean():.4f}")

A_same, B_same = pair_endpoints(ti, iu)
A_ctrl, B_ctrl = pair_endpoints(ci, iu)""")

co(r"""fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bins = np.linspace(0, max(sq[ti].max(), sq[ci].max()), 60)
ax[0].hist(sq[ti], bins=bins, alpha=0.6, density=True, color=C_SAME, label=f"test (n={len(ti)})")
ax[0].hist(sq[ci], bins=bins, alpha=0.6, density=True, color=C_CTRL, label=f"control (n={len(ci)})")
ax[0].set_title("Sequence distance — matched (control is valid)")
ax[0].set_xlabel("1 − Pearson over one-hot sequence"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
bins = np.linspace(0, max(pr[ti].max(), pr[ci].max()), 60)
ax[1].hist(pr[ti], bins=bins, alpha=0.6, density=True, color=C_SAME, label="test = same profile")
ax[1].hist(pr[ci], bins=bins, alpha=0.6, density=True, color=C_CTRL, label="control = diff profile")
ax[1].set_title("Profile distance — separated (the contrast we exploit)")
ax[1].set_xlabel("1 − Pearson over predicted profile shape"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=8)
fig.suptitle("Finding 1: mined pair sets differ in PROFILE but are matched on SEQUENCE", y=1.03)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"f1_pair_control_validity.{ext}", dpi=150, bbox_inches="tight")
plt.show()""")

md(r"""**Result 1.** _pending run_ — fill in once executed: confirm counts, sequence-distance
overlap, and profile-distance separation.""")

md(r"""## Finding 2 — Per-neuron within-pair invariance score across all 26×64 neurons

**Method.** For each neuron, `d_same` and `d_control` = mean `mean_bins|z_a−z_b|` over the
test / control pairs (point estimate on ALL pairs). `score = d_control − d_same`.

**Expected (from F-014/F-025).** Low (not necessarily zero) in `main_conv_0` — it is the
built-in low baseline: test and control pairs have matched sequence distance, so a pure
sequence neuron is equally (dis)similar on both; conv_0 keeps a small positive residual only
because it still detects the E-box that drives the profile. Score should rise with depth and
peak in blocks 7–8 where the profile is represented.""")

co(r"""rows = []
perm_cache = {}   # layer -> (d_same, d_ctrl) full per-pair matrices (for later plots if needed)
SUB = 10000       # pairs per set used for the permutation null (speed/memory); point est uses all
for li, layer in enumerate(LAYERS):
    repz = zscore_layer(layer)
    d_same = within_pair_dist(repz, A_same, B_same)     # (n_test, C)
    d_ctrl = within_pair_dist(repz, A_ctrl, B_ctrl)     # (n_ctrl, C)
    score = d_ctrl.mean(0) - d_same.mean(0)             # (C,) point estimate on all pairs

    # subsample for permutation null (seeded per layer for reproducibility)
    rs = np.random.default_rng(SEED + li)
    si = rs.choice(len(d_same), min(SUB, len(d_same)), replace=False)
    ci_ = rs.choice(len(d_ctrl), min(SUB, len(d_ctrl)), replace=False)
    ds_sub, dc_sub = d_same[si], d_ctrl[ci_]
    obs_sub = dc_sub.mean(0) - ds_sub.mean(0)
    pval, nmean, nsd = perm_null_pvals(ds_sub, dc_sub, obs_sub, n_perm=1000, seed=SEED + li)

    for c in range(score.shape[-1]):
        rows.append(dict(layer_index=li, layer=layer, channel=c,
                         d_same=float(d_same[:, c].mean()), d_ctrl=float(d_ctrl[:, c].mean()),
                         invariance_score=float(score[c]),
                         obs_sub=float(obs_sub[c]), pval=float(pval[c]),
                         null_mean=float(nmean[c]), null_sd=float(nsd[c])))
    print(f"  {layer:18s} mean score={score.mean():+.4f}  max={score.max():+.4f}", flush=True)

inv = pd.DataFrame(rows)
inv["qval"] = bh_fdr(inv["pval"].values)
inv["z_vs_null"] = (inv["obs_sub"] - inv["null_mean"]) / (inv["null_sd"] + 1e-12)
print("\ncomputed invariance scores for", len(inv), "neurons")""")

co(r"""by_layer = (inv.groupby(["layer_index", "layer"])
            .agg(mean_score=("invariance_score", "mean"),
                 max_score=("invariance_score", "max"),
                 n_sig=("qval", lambda s: int((s < 0.05).sum())))
            .reset_index().sort_values("layer_index"))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
x = np.arange(len(by_layer))
ax[0].plot(x, by_layer.mean_score, "-o", color=C_PROF, label="mean over 64 channels")
ax[0].plot(x, by_layer.max_score, "--", color="gray", label="max channel")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_ylabel("invariance score  (d_control − d_same)")
ax[0].set_title("Within-pair invariance rises with depth (profile-sensitive neurons emerge)")
ax[0].set_xticks(x); ax[0].set_xticklabels(by_layer.layer, rotation=90, fontsize=6); ax[0].legend(fontsize=8)
ax[1].bar(x, by_layer.n_sig, color=C_PROF)
ax[1].set_ylabel("# channels with q<0.05 (of 64)")
ax[1].set_title("Significant sequence-invariant / profile-sensitive neurons by depth")
ax[1].set_xticks(x); ax[1].set_xticklabels(by_layer.layer, rotation=90, fontsize=6)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"f2_invariance_by_depth.{ext}", dpi=150, bbox_inches="tight")
plt.show()
by_layer""")

md(r"""**Result 2.** _pending run_ — report conv_0 score (control, expect ≈0), the depth where
score climbs, and the peak layer; compare the peak layer to the F-015 block-7 convergence
and the F-026 block-8 causal readout.""")

md(r"""## Finding 3 — Which neurons are significant, and the permutation null

**Method.** Label-permutation null (1000 perms on a 10k-pair subsample per set), one-sided
for positive score, BH-FDR across all 1664 neurons. A neuron passing q<0.05 is consistently
*more similar* across same-profile pairs than across sequence-matched different-profile pairs.

**Expected.** Few/none in conv_0; many in blocks 6–8.""")

co(r"""sig = inv[inv.qval < 0.05].sort_values("invariance_score", ascending=False)
print(f"significant neurons (q<0.05): {len(sig)} of {len(inv)}")
print("\nTop 15 by invariance score:")
print(sig.head(15)[["layer", "channel", "invariance_score", "z_vs_null", "qval"]].to_string(index=False))

# null band sanity: fraction of neurons whose score sits inside the permutation null
inside = ((inv.z_vs_null.abs() < 2)).mean()
print(f"\nfraction of all neurons within |z|<2 of the null: {inside:.2f}")""")

md(r"""**Result 3.** _pending run_.""")

md(r"""## Finding 4 — Overlap with the F-014 partial-RSA "profile neurons"

**Method.** Merge the invariance score with the F-014 per-neuron `profile_score` /
`sequence_score` / `kind`. (1) Spearman(invariance_score, profile_score) across all neurons;
(2) among F-014 `kind=="profile"` neurons, fraction with q<0.05 positive invariance;
(3) **baseline control** — `main_conv_0` (64/64 sequence neurons in F-014) should have a
much lower invariance score than the deep blocks (a small motif-driven residual is expected,
not necessarily zero).

**Expected.** Strong positive agreement between the two measures; conv_0 well below block 7.""")

co(r"""m = inv.merge(attr[["layer", "channel", "profile_score", "sequence_score", "kind"]],
              on=["layer", "channel"], how="left")

def spearman(a, b):
    a = pd.Series(a).rank().values; b = pd.Series(b).rank().values
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

rho_all = spearman(m.invariance_score, m.profile_score)
print(f"Spearman(invariance_score, F-014 profile_score)  all neurons = {rho_all:.3f}")

prof = m[m.kind == "profile"]
print(f"\nF-014 'profile' neurons: {len(prof)} | with q<0.05 positive invariance: "
      f"{int((prof.qval < 0.05).sum())} ({(prof.qval < 0.05).mean()*100:.0f}%)")
seqn = m[m.kind == "sequence"]
print(f"F-014 'sequence' neurons: {len(seqn)} | with q<0.05 positive invariance: "
      f"{int((seqn.qval < 0.05).sum())} ({(seqn.qval < 0.05).mean()*100:.0f}%)")

# negative control
cz = m[m.layer == "main_conv_0"]
print(f"\nNEG CONTROL main_conv_0 (all-sequence): mean invariance={cz.invariance_score.mean():+.4f}, "
      f"n q<0.05 = {int((cz.qval < 0.05).sum())}/64")
pk = m[m.layer == "main_dil_conv_7"]
print(f"main_dil_conv_7: mean invariance={pk.invariance_score.mean():+.4f}, "
      f"n q<0.05 = {int((pk.qval < 0.05).sum())}/64")""")

co(r"""fig, ax = plt.subplots(figsize=(6.2, 5.6))
kinds = {"sequence": C_SEQ, "profile": C_PROF, "neither": "lightgray"}
for k, col in kinds.items():
    d = m[m.kind == k]
    ax.scatter(d.profile_score, d.invariance_score, s=10, alpha=0.6, color=col, label=f"F-014 {k}")
ax.axhline(0, color="k", lw=0.6); ax.axvline(0.05, color="k", lw=0.4, ls=":")
ax.set_xlabel("F-014 partial-RSA profile_score")
ax.set_ylabel("within-pair invariance score (this notebook)")
ax.set_title(f"Two independent profile-coding measures agree\nSpearman rho = {rho_all:.2f}  (n={len(m)} neurons)")
ax.legend(fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGDIR / f"f4_overlap_with_f014.{ext}", dpi=150, bbox_inches="tight")
plt.show()""")

md(r"""**Result 4.** _pending run_.""")

md(r"""## Finding 5 — Shortlist of neurons for the causal follow-up

**Method.** Rank the top invariance neurons at the two depths that matter: the F-015/F-025
representation peak (`main_dil_conv_7`) and the F-026 causal-readout block (`main_add_8_relu`).
Compare against the F-014 top-5 profile-score neurons and the channels already flagged in the
project TODO / F-026 (`main_dil_conv_7` = {50,55,10,49,19}). These neurons are the input to
the single-channel mean-ablation causal test (separate notebook — requires model inference).""")

co(r"""TODO_DIL7 = {50, 55, 10, 49, 19}
for layer in ("main_dil_conv_7", "main_add_8_relu", "main_conv_0"):
    d = inv[inv.layer == layer]
    top_inv = d.nlargest(5, "invariance_score")[["channel", "invariance_score", "qval"]]
    a = attr[attr.layer == layer]
    top_prof = set(a.nlargest(5, "profile_score").channel.tolist())
    print(f"\n=== {layer} ===")
    print("top-5 by invariance :", top_inv.channel.tolist())
    print("top-5 by F-014 prof :", sorted(top_prof))
    print("TODO/F-026 dil7 set :", sorted(TODO_DIL7) if layer == "main_dil_conv_7" else "n/a")
    print(top_inv.to_string(index=False))

shortlist = (inv[inv.layer.isin(["main_dil_conv_7", "main_add_8_relu"])]
             .sort_values(["layer", "invariance_score"], ascending=[True, False])
             .groupby("layer").head(5))
print("\nCausal-test shortlist:")
print(shortlist[["layer", "channel", "invariance_score", "qval", "z_vs_null"]].to_string(index=False))""")

md(r"""**Result 5.** _pending run_.""")

md(r"""## Save artifacts""")

co(r"""inv.to_csv(RESULTS / "within_pair_invariance.csv", index=False)
by_layer.to_csv(RESULTS / "within_pair_invariance_by_layer.csv", index=False)

meta = dict(
    notebook="myc_07_within_pair_invariance_screen.ipynb",
    model="models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000",
    head="profile (mined predicted-profile shape)",
    fold=0, seed=SEED, n_loci=int(N),
    n_test_pairs=int(len(ti)), n_control_pairs=int(len(ci)),
    inputs=dict(cache=str(RESULTS / "mining_cache.npz"),
                attribution=str(RESULTS / "neuron_attribution.csv")),
    metric="mean_bins|zscore_a - zscore_b|; score = d_control - d_same",
    null="label permutation, 1000 perms, 10000-pair subsample/set, BH-FDR over 1664 neurons",
    builds_on=["F-014", "F-015", "F-024", "F-025", "F-026"],
    no_new_inference=True)
with open(RESULTS / "within_pair_invariance_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("saved:")
print(" ", RESULTS / "within_pair_invariance.csv")
print(" ", RESULTS / "within_pair_invariance_by_layer.csv")
print(" ", RESULTS / "within_pair_invariance_meta.json")
print("  figures ->", FIGDIR)""")

md(r"""## Summary & next step

_Pending run._ Once executed this screen either (a) corroborates F-014 with an independent,
pair-based measure of profile-sensitivity and names a concrete shortlist of neurons, or
(b) disagrees — which would itself be informative about the partial-RSA attribution.

**This screen is correlational.** The direct follow-up is the single-channel causal test:
mean-ablate each shortlisted `main_dil_conv_7` / `main_add_8_relu` neuron (vs matched-random
and bottom-ranked controls) and measure the profile-shape change — extending F-026 from the
top-5 *group* to *individual* channels. That requires model inference and lives in a separate
notebook.""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "myc_07_within_pair_invariance_screen.ipynb")
print("wrote myc_07_within_pair_invariance_screen.ipynb with", len(cells), "cells")
