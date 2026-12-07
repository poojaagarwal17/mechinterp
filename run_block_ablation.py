#!/usr/bin/env python3
"""Per-block causal write ablation for single-task BPNet models.

Motivation: in a residual network a motif, once detected, propagates downstream
by the skip connection, so a layer's decodability mostly reflects propagation,
not computation. To find where the motif's effect is actually assembled, we
intervene causally on each block's additive write and measure two things:

  (1) OUTPUT effect  -- change in the model's predicted profile and counts.
  (2) DOWNSTREAM reaction -- how the motif response (motif-minus-background
      window mean) at every trunk layer changes. This write x readout influence
      map separates detection from propagation: ablating the true source
      collapses the motif signal at all downstream readouts; ablating a
      propagation-only block leaves them intact.

Each residual block adds its branch output (``main_dil_conv_i``) to the skip at
``main_add_i``; ``main_conv_0`` is the initial write. We replace each write with
its per-position background-mean map on the motif-inserted sequences. This is
immune to the two confounds that sink probing here: propagation (ablation tests
use, not presence) and affinity flexibility (it scores effect, not a sequence
contrast). Reuses the graph-rebuild intervention from tier2_ablation.py.
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from experiment1_common import one_hot
from motif_depth_tracing_core import architectural_layers
from tier2_ablation import model_inputs, read_fasta

COGNATE = {"MYC": "CACGTG", "OCT4": "ATGCAAAT"}
WRITE_LAYERS = ["main_conv_0"] + [f"main_dil_conv_{i}" for i in range(1, 9)]
PROFILE_OUTPUT, COUNTS_OUTPUT = 0, 1
WINDOW_HALF = 20


def load_model(path):
    import tensorflow as tf
    from tensorflow import keras
    return keras.models.load_model(str(path), custom_objects={"tf": tf}, compile=False)


def insert_motif(seqs, motif):
    out = []
    for s in seqs:
        c = (len(s) - len(motif)) // 2
        out.append(s[:c] + motif + s[c + len(motif):])
    return out


def build_readout_model(model, target_layer, channels, bg_map, readout_layers):
    """Rebuild the functional graph (optionally ablating one write) with outputs
    = [profile, counts] + readout-layer activations, all taken from the rebuilt
    tensor map so they reflect the ablation. ``target_layer=None`` builds the
    unablated baseline. Mirrors tier2_ablation.clone_with_ablation."""
    from tensorflow import keras
    from tier2_ablation import MultiMeanAblate
    tmap = {id(inp): inp for inp in model.inputs}
    wrapper = None
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        src = layer.input
        mapped = [tmap[id(t)] for t in src] if isinstance(src, (list, tuple)) else tmap[id(src)]
        if layer.name == target_layer:
            if wrapper is None:
                wrapper = MultiMeanAblate(layer, channels, bg_map, name=f"{layer.name}_abl")
            out = wrapper(mapped)
        else:
            out = layer(mapped)
        dst = layer.output
        if isinstance(dst, (list, tuple)):
            for o, n in zip(dst, out):
                tmap[id(o)] = n
        else:
            tmap[id(dst)] = out
    finals = [tmap[id(o)] for o in model.outputs]
    readouts = [tmap[id(model.get_layer(j).output)] for j in readout_layers]
    return keras.Model(model.inputs, finals + readouts)


def predict_all(multi_model, model, seqs, batch, n_readouts):
    """Return (profile [B,D], counts [B], window-means list of [B,C] per readout)."""
    pred = multi_model.predict(model_inputs(model, one_hot(seqs)), batch_size=batch, verbose=0)
    pred = list(pred) if isinstance(pred, (list, tuple)) else [pred]
    profile = np.asarray(pred[PROFILE_OUTPUT], np.float64).reshape(len(seqs), -1)
    counts = np.asarray(pred[COUNTS_OUTPUT], np.float64).reshape(len(seqs), -1).sum(axis=1)
    window_means = []
    for arr in pred[2:2 + n_readouts]:
        arr = np.asarray(arr, np.float32)
        length = arr.shape[1]
        center = length // 2
        lo, hi = max(0, center - WINDOW_HALF), center + WINDOW_HALF + 1
        window_means.append(arr[:, lo:hi, :].mean(axis=1))        # [B, C]
    return profile, counts, window_means


def responses(wm_motif, wm_bg):
    """Paired motif-minus-background window mean per readout -> list of [C]."""
    return [(m - b).mean(axis=0) for m, b in zip(wm_motif, wm_bg)]


def projection_fraction(baseline, background, ablated):
    gain = baseline - background
    removed = baseline - ablated
    denom = (gain * gain).sum(axis=1)
    numer = (removed * gain).sum(axis=1)
    keep = denom > 1e-12
    return np.where(keep, numer / np.where(keep, denom, 1.0), np.nan)


def bootstrap_ci(values, n=2000, seed=20261202):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run(args):
    from tensorflow import keras
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    motif = COGNATE[args.cognate]
    n = 2 if args.smoke else args.n_backgrounds
    writes = args.layers or WRITE_LAYERS

    model = load_model(args.model)
    readout_layers = architectural_layers(model)
    nr = len(readout_layers)
    backgrounds = read_fasta(args.fasta, n)
    motif_seqs = insert_motif(backgrounds, motif)
    print(f"[{args.cognate}] {len(backgrounds)} backgrounds, motif {motif}, "
          f"input len {len(backgrounds[0])}, {nr} readout layers", flush=True)

    # Baseline (unablated) outputs, readouts, and per-write background-mean maps.
    baseline = build_readout_model(model, None, None, None, readout_layers)
    prof_motif, counts_motif, wm_motif_base = predict_all(baseline, model, motif_seqs, args.batch, nr)
    prof_bg, counts_bg, wm_bg_base = predict_all(baseline, model, backgrounds, args.batch, nr)
    counts_gain = counts_motif - counts_bg
    resp_base = responses(wm_motif_base, wm_bg_base)
    norm_base = np.array([np.linalg.norm(r) for r in resp_base])
    del baseline
    keras.backend.clear_session()
    gc.collect()

    write_maps = keras.Model(model.inputs, [model.get_layer(w).output for w in writes])
    maps = write_maps.predict(model_inputs(model, one_hot(backgrounds)), batch_size=args.batch, verbose=0)
    maps = maps if isinstance(maps, list) else [maps]
    bg_maps = {w: np.asarray(a, np.float64).mean(axis=0) for w, a in zip(writes, maps)}
    del write_maps, maps
    keras.backend.clear_session()
    gc.collect()
    print(f"[{args.cognate}] counts motif={counts_motif.mean():.4f} bg={counts_bg.mean():.4f} "
          f"gain={counts_gain.mean():.4f}", flush=True)

    rows, per_bg, influence = [], {}, np.full((len(writes), nr), np.nan)
    for wi, write in enumerate(writes):
        bgmap = bg_maps[write]
        channels = list(range(int(bgmap.shape[-1])))
        ablated = build_readout_model(model, write, channels, bgmap, readout_layers)
        prof_abl, counts_abl, wm_motif_abl = predict_all(ablated, model, motif_seqs, args.batch, nr)
        _, _, wm_bg_abl = predict_all(ablated, model, backgrounds, args.batch, nr)
        del ablated
        keras.backend.clear_session()
        gc.collect()

        # (1) output effect
        counts_frac = (counts_motif - counts_abl) / np.where(counts_gain != 0, counts_gain, np.nan)
        profile_frac = projection_fraction(prof_motif, prof_bg, prof_abl)
        c_mean, c_lo, c_hi = bootstrap_ci(counts_frac, seed=args.seed)
        p_mean, p_lo, p_hi = bootstrap_ci(profile_frac, seed=args.seed)
        rows.append(dict(write=write, counts_frac_removed=c_mean, counts_frac_lo=c_lo,
                         counts_frac_hi=c_hi, profile_frac_removed=p_mean,
                         profile_frac_lo=p_lo, profile_frac_hi=p_hi,
                         abs_counts_drop=float((counts_motif - counts_abl).mean())))
        per_bg[f"counts_frac__{write}"] = counts_frac
        per_bg[f"profile_frac__{write}"] = profile_frac

        # (2) downstream reaction: fractional reduction of motif response at each readout
        resp_abl = responses(wm_motif_abl, wm_bg_abl)
        norm_abl = np.array([np.linalg.norm(r) for r in resp_abl])
        influence[wi] = 1.0 - norm_abl / np.where(norm_base > 1e-9, norm_base, np.nan)
        print(f"[{args.cognate}] {write:16s} counts_frac={c_mean:+.3f} "
              f"[{c_lo:+.3f},{c_hi:+.3f}] profile_frac={p_mean:+.3f} "
              f"max_downstream_infl={np.nanmax(influence[wi]):+.3f}", flush=True)

    pd.DataFrame(rows).to_csv(out / "block_ablation_summary.csv", index=False)
    pd.DataFrame(influence, index=writes, columns=readout_layers).to_csv(
        out / "downstream_influence.csv")
    np.savez_compressed(out / "block_ablation_per_background.npz",
                        counts_motif=counts_motif, counts_bg=counts_bg,
                        norm_base=norm_base, readout_layers=np.array(readout_layers, dtype="U"),
                        writes=np.array(writes, dtype="U"), influence=influence, **per_bg)
    make_figures(out, args.cognate, motif, readout_layers, writes)


def make_figures(out, cognate, motif, readout_layers, writes):
    import matplotlib.pyplot as plt
    out = Path(out)
    s = pd.read_csv(out / "block_ablation_summary.csv")
    influence = pd.read_csv(out / "downstream_influence.csv", index_col=0)

    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(x, s.counts_frac_removed,
                yerr=[s.counts_frac_removed - s.counts_frac_lo, s.counts_frac_hi - s.counts_frac_removed],
                fmt="-o", capsize=3, label="counts effect removed")
    ax.errorbar(x, s.profile_frac_removed,
                yerr=[s.profile_frac_removed - s.profile_frac_lo, s.profile_frac_hi - s.profile_frac_removed],
                fmt="-s", capsize=3, label="profile effect removed")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(s.write, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("fraction of motif output effect removed")
    ax.set_title(f"Per-block write ablation: output effect -- {cognate} ({motif})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "block_ablation_output.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(influence.to_numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_yticks(range(len(writes)))
    ax.set_yticklabels(writes, fontsize=8)
    ax.set_xticks(range(len(readout_layers)))
    ax.set_xticklabels(readout_layers, rotation=90, fontsize=6)
    ax.set_xlabel("readout layer (downstream motif response)")
    ax.set_ylabel("ablated write")
    ax.set_title(f"Downstream influence: fraction of motif response removed -- {cognate} ({motif})")
    fig.colorbar(im, ax=ax, fraction=0.025, label="frac motif response removed")
    fig.tight_layout()
    fig.savefig(out / "downstream_influence.png", dpi=150)
    plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--cognate", choices=sorted(COGNATE), required=True)
    p.add_argument("--fasta",
                   default="data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa")
    p.add_argument("--out", required=True)
    p.add_argument("--n-backgrounds", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--layers", nargs="+")
    p.add_argument("--smoke", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
