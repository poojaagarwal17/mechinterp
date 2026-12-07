#!/usr/bin/env python3
"""Same-profile pair convergence in the profile-READABLE subspace vs raw activation.

The raw-activation distance between same-profile/different-sequence loci rebounds
at the final layers because later blocks add variation in directions the output
head ignores (its null space). Here we project each layer onto a profile-readable
subspace -- a regularized linear readout from that layer's activation to the
output profile's top PCs -- and measure distance there, discarding head-irrelevant
directions. If the rebound was null-space, the readable-subspace curve should not
rebound.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

out = Path("results/profile_mining_myc")
z = np.load(out / "mining_cache.npz", allow_pickle=False)
shape = z["profile_shape"]; layers = list(z["layers"].astype(str)); N = len(shape)

S = shape - shape.mean(1, keepdims=True); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
pc = S @ S.T; np.fill_diagonal(pc, -1)
ii, jj = np.where(np.triu(pc, 1) >= 0.95)                       # same-profile pairs
ci, cj = np.where(np.triu(pc, 1) > 0); m = pc[ci, cj] < 0.30     # different-profile control
rng = np.random.default_rng(0); s = rng.choice(np.where(m)[0], min(2000, m.sum()), replace=False)
ci, cj = ci[s], cj[s]
P = PCA(n_components=50, svd_solver="full").fit_transform(shape)
P = (P - P.mean(0)) / (P.std(0) + 1e-8)


def cdist(M, A, B):
    M = M - M.mean(1, keepdims=True); M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    return (1 - (M[A] * M[B]).sum(1))


rows = []
for layer in layers:
    r = z[f"rep__{layer}"].reshape(N, -1).astype(np.float64)
    r = (r - r.mean(0)) / (r.std(0) + 1e-8)
    Phat = RidgeCV(alphas=[1, 10, 100, 1000, 1e4]).fit(r, P).predict(r)
    rows.append(dict(layer=layer,
                     raw_same=cdist(r, ii, jj).mean(), raw_ctrl=cdist(r, ci, cj).mean(),
                     readable_same=cdist(Phat, ii, jj).mean(),
                     readable_ctrl=cdist(Phat, ci, cj).mean()))
    print(f"  {layer:16s} raw_same={rows[-1]['raw_same']:.3f} "
          f"readable_same={rows[-1]['readable_same']:.3f} "
          f"readable_ctrl={rows[-1]['readable_ctrl']:.3f}", flush=True)

t = pd.DataFrame(rows); t.to_csv(out / "readable_subspace_convergence.csv", index=False)
mn = t.readable_same.idxmin()
print(f"\nreadable same-profile min at {t.layer[mn]} ({t.readable_same.min():.3f})")
print(f"end add_8_relu: raw={t.raw_same.iloc[-1]:.3f} readable={t.readable_same.iloc[-1]:.3f}")

x = np.arange(len(layers))
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(x, t.raw_same, "-o", color="tab:red", label="same-profile: RAW activation")
ax.plot(x, t.readable_same, "-s", color="tab:green", label="same-profile: profile-READABLE subspace")
ax.plot(x, t.readable_ctrl, "--", color="gray", label="different-profile control (readable)")
ax.set_xticks(x); ax.set_xticklabels(layers, rotation=90, fontsize=6)
ax.set_ylabel("correlation distance"); ax.legend(fontsize=8)
ax.set_title("Raw vs profile-readable-subspace convergence (same-profile pairs)")
fig.tight_layout(); fig.savefig(out / "same_profile_readable_subspace.png", dpi=150)
print("saved", out / "same_profile_readable_subspace.png")
