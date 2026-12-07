#!/usr/bin/env python3
"""Per-neuron sequence-vs-profile attribution (which neurons encode which space).

For every neuron (layer x channel) we build its own RDM over the loci from just
that channel's spatial activation, and compare it (partial Spearman) to the
sequence RDM and the profile RDM. A neuron whose geometry uniquely matches the
input sequence is a 'sequence neuron'; one that uniquely matches the output
profile is a 'profile neuron'. Partialling is essential because sequence and
profile RDMs are themselves correlated.

Aggregating by layer gives the depth gradient -- where the population hands off
from sequence-coding to profile-coding neurons. Reads the mining cache only;
no model inference.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT = Path("results/profile_mining_myc")
N_PAIRS = 200_000
THRESH = 0.05                        # min |partial| to count a neuron as coding
SEED = 20261202


def unit_rows(m):
    m = np.asarray(m, np.float32)
    m = m - m.mean(1, keepdims=True)
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)


def pair_dist(unit, I, J, chunk=5000):
    """Correlation distance for the sampled pairs, chunked to bound memory."""
    out = np.empty(len(I), np.float64)
    for s in range(0, len(I), chunk):
        a = unit[I[s:s + chunk]]; b = unit[J[s:s + chunk]]
        out[s:s + chunk] = 1.0 - (a * b).sum(1)
    return out


def ranks(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a)); r[order] = np.arange(len(a))
    return r - r.mean()


def corr_ranked(ra, rb):
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def partial(r_ab, r_ac, r_bc):
    d = np.sqrt(max(1 - r_ac**2, 1e-12) * max(1 - r_bc**2, 1e-12))
    return (r_ab - r_ac * r_bc) / d


def main():
    z = np.load(OUT / "mining_cache.npz", allow_pickle=False)
    layers = list(z["layers"].astype(str)); N = len(z["profile_shape"])
    rng = np.random.default_rng(SEED)
    I = rng.integers(0, N, N_PAIRS); J = rng.integers(0, N, N_PAIRS)
    keep = I != J; I, J = I[keep], J[keep]

    # reference RDMs (ranked once)
    prof_u = unit_rows(z["profile_shape"].astype(np.float64))
    onehot = np.eye(5, dtype=np.float32)[z["seq_idx"].astype(int)][:, :, :4].reshape(N, -1)
    seq_u = unit_rows(onehot.astype(np.float64))
    r_prof = ranks(pair_dist(prof_u, I, J))
    r_seq = ranks(pair_dist(seq_u, I, J))
    r_ps = corr_ranked(r_prof, r_seq)
    print(f"loci={N} pairs={len(I)} corr(seqRDM,profRDM)={r_ps:.3f}", flush=True)

    rows = []
    for li, layer in enumerate(layers):
        rep = z[f"rep__{layer}"].astype(np.float64)              # (N, bins, C)
        C = rep.shape[-1]
        for c in range(C):
            u = unit_rows(rep[:, :, c])
            rc = ranks(pair_dist(u, I, J))
            sp_cp = corr_ranked(rc, r_prof); sp_cs = corr_ranked(rc, r_seq)
            profile_score = partial(sp_cp, sp_cs, r_ps)
            sequence_score = partial(sp_cs, sp_cp, r_ps)
            rows.append(dict(layer_index=li, layer=layer, channel=c,
                             profile_score=profile_score, sequence_score=sequence_score))
        print(f"  {layer:18s} done", flush=True)

    df = pd.DataFrame(rows)

    def label(r):
        p, s = r.profile_score, r.sequence_score
        if max(p, s) < THRESH:
            return "neither"
        return "profile" if p > s else "sequence"
    df["kind"] = df.apply(label, axis=1)
    df.to_csv(OUT / "neuron_attribution.csv", index=False)

    agg = df.groupby(["layer_index", "layer"]).apply(lambda g: pd.Series(dict(
        mean_profile=g.profile_score.mean(), mean_sequence=g.sequence_score.mean(),
        n_profile=(g.kind == "profile").sum(), n_sequence=(g.kind == "sequence").sum(),
        n_neither=(g.kind == "neither").sum()))).reset_index().sort_values("layer_index")
    agg.to_csv(OUT / "neuron_attribution_by_layer.csv", index=False)
    print("\n" + agg.to_string(index=False))

    # top neurons per class at the transition region
    for layer in ("main_conv_0", "main_dil_conv_7", "main_add_8_relu"):
        d = df[df.layer == layer]
        tp = d.nlargest(5, "profile_score")[["channel", "profile_score"]].values.tolist()
        ts = d.nlargest(5, "sequence_score")[["channel", "sequence_score"]].values.tolist()
        print(f"\n{layer}  top profile-neurons {tp}\n{' '*len(layer)}  top sequence-neurons {ts}")

    make_figure(agg, df)


def make_figure(agg, df):
    x = np.arange(len(agg))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].plot(x, agg.mean_sequence, "-o", label="mean sequence-score")
    ax[0].plot(x, agg.mean_profile, "-s", label="mean profile-score")
    ax[0].axhline(0, color="k", lw=0.6); ax[0].legend(fontsize=8)
    ax[0].set_ylabel("partial Spearman (unique coding)")
    ax[0].set_title("Per-neuron coding, averaged by layer")
    ax[0].set_xticks(x); ax[0].set_xticklabels(agg.layer, rotation=90, fontsize=6)
    tot = agg.n_profile + agg.n_sequence + agg.n_neither
    ax[1].bar(x, agg.n_sequence, label="sequence neurons", color="tab:blue")
    ax[1].bar(x, agg.n_profile, bottom=agg.n_sequence, label="profile neurons", color="tab:red")
    ax[1].bar(x, agg.n_neither, bottom=agg.n_sequence + agg.n_profile, label="neither", color="lightgray")
    ax[1].set_ylabel("# channels (of 64)"); ax[1].legend(fontsize=8)
    ax[1].set_title("Neuron population by depth (sequence -> profile handoff)")
    ax[1].set_xticks(x); ax[1].set_xticklabels(agg.layer, rotation=90, fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / "neuron_attribution.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
