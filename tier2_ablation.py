#!/usr/bin/env python3
"""Shared engine for the Tier-2 ablation notebooks.

Extends the single-channel mean-ablation (ablate_channels_to_background.py) to ablate
*sets* of first-layer channels to their GC-background mean, and to read out a deep
channel's motif response. Weight of the interpretation: see each tier2_* notebook.
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

from experiment1_common import one_hot
from correlate_oct4_first_layer_filters import load_model_compat

ROOT = Path("/scratch/users/poojaa/interpretability")
MOTIF = "ATGCAAAT"
COUNTS_SELECTOR = 1

CFG = {
    "new": dict(model=ROOT / "models/oct4_encsr392dga/ENCSR392DGA_split000",
                layer="main_conv_0", legacy=False,
                fasta=ROOT / "data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa"),
    "old": dict(model=ROOT / "bpnet.model.h5",
                layer="conv1d_1", legacy=True,
                fasta=ROOT / "data/paired_bpnet_backgrounds/old_bpnet_backgrounds_1000.fa"),
}

# From the final 100-background causal run (new model, main_conv_0).
COMMITTEE = [8, 1, 63, 13]          # the causal detectors (frac >= ~0.44)
SPECIFIC_NOT_CAUSAL = [57, 18, 30]  # specific/weight but causal <= 0
DEEP_LAYER, DEEP_CHANNEL = "main_add_7", 46   # dominant deep integrator


def read_fasta(path, n):
    seqs, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur = []
        elif line: cur.append(line.upper())
    if cur: seqs.append("".join(cur))
    return seqs[:n]


def insert_motif(seqs, motif=MOTIF):
    out = []
    for s in seqs:
        c = (len(s) - len(motif)) // 2
        out.append(s[:c] + motif + s[c + len(motif):])
    return out


def model_inputs(model, x):
    x = np.asarray(x, np.float32)
    prof_len = int(model.outputs[0].shape[1])
    z = [x]
    for t in model.inputs[1:]:
        z.append(np.zeros([len(x)] + [int(d) if d is not None else prof_len for d in t.shape[1:]],
                          t.dtype.as_numpy_dtype))
    return z if len(z) > 1 else z[0]


def predict_counts(model, seqs, batch):
    pred = model.predict(model_inputs(model, one_hot(seqs)), batch_size=batch, verbose=0)
    out = pred[COUNTS_SELECTOR] if isinstance(pred, (list, tuple)) else pred
    a = np.asarray(out, np.float64)
    return a.reshape(a.shape[0], -1).sum(axis=1)


class MultiMeanAblate(keras.layers.Wrapper):
    """Replace a SET of channels with their per-position background mean maps."""
    def __init__(self, layer, channels, bg_mean_map, **kw):
        super().__init__(layer, **kw)
        self.channels = [int(c) for c in channels]
        self.bg_mean_map = tf.constant(np.asarray(bg_mean_map, np.float32))  # [L, C]
        C = int(bg_mean_map.shape[-1])
        m = np.zeros(C, np.float32); m[self.channels] = 1.0
        self.mask = tf.constant(m)  # [C], 1 where ablated

    def call(self, x, **kw):
        y = self.layer(x, **kw)                                  # [B, L, C]
        return y * (1.0 - self.mask) + self.bg_mean_map[tf.newaxis] * self.mask


def clone_with_ablation(model, target_layer, channels, bg_mean_map, readout_layer=None):
    """Rebuild the graph with `channels` mean-ablated at `target_layer`.
    Returns a model to the (ablated) final outputs, or to `readout_layer`'s ablated
    activation if given. Reading `model.get_layer(name).output` would give the ORIGINAL
    (unablated) tensor because layer objects are shared, so the readout must come from the
    rebuilt tensor map."""
    tmap = {id(inp): inp for inp in model.inputs}
    wrapper = None
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        src = layer.input
        mapped = [tmap[id(t)] for t in src] if isinstance(src, (list, tuple)) else tmap[id(src)]
        if layer.name == target_layer:
            if wrapper is None:
                wrapper = MultiMeanAblate(layer, channels, bg_mean_map, name=f"{layer.name}_abl")
            out = wrapper(mapped)
        else:
            out = layer(mapped)
        dst = layer.output
        if isinstance(dst, (list, tuple)):
            for o, n in zip(dst, out): tmap[id(o)] = n
        else:
            tmap[id(dst)] = out
    if readout_layer is not None:
        return keras.Model(model.inputs, tmap[id(model.get_layer(readout_layer).output)])
    return keras.Model(model.inputs, [tmap[id(o)] for o in model.outputs])


def bg_mean_map(model, layer, bg_seqs, batch):
    am = keras.Model(model.inputs, model.get_layer(layer).output)
    a = am.predict(model_inputs(model, one_hot(bg_seqs)), batch_size=batch, verbose=0)
    return np.asarray(a, np.float64).mean(axis=0)  # [L, C]


def setup(stem="new", n_bg=100, batch=16):
    cfg = CFG[stem]
    model = load_model_compat(cfg["model"]) if cfg["legacy"] else \
        keras.models.load_model(str(cfg["model"]), custom_objects={"tf": tf}, compile=False)
    bg = read_fasta(cfg["fasta"], n_bg)
    motif = insert_motif(bg)
    bgmap = bg_mean_map(model, cfg["layer"], bg, batch)
    sm = predict_counts(model, motif, batch).mean()
    sb = predict_counts(model, bg, batch).mean()
    return dict(stem=stem, model=model, layer=cfg["layer"], bg=bg, motif=motif,
                bgmap=bgmap, signal_motif=sm, signal_bg=sb, gain=sm - sb, batch=batch)


def frac_removed(ctx, channels):
    """Fraction of the motif-induced OCT4 counts removed by mean-ablating `channels`."""
    if len(channels) == 0:
        return 0.0
    abl = clone_with_ablation(ctx["model"], ctx["layer"], channels, ctx["bgmap"])
    s = predict_counts(abl, ctx["motif"], ctx["batch"]).mean()
    del abl; gc.collect()
    return float((ctx["signal_motif"] - s) / ctx["gain"])


def _window_mean(am, ctx, channel, half):
    a_m = am.predict(model_inputs(ctx["model"], one_hot(ctx["motif"])), batch_size=ctx["batch"], verbose=0)
    a_b = am.predict(model_inputs(ctx["model"], one_hot(ctx["bg"])), batch_size=ctx["batch"], verbose=0)
    L = a_m.shape[1]; c = L // 2; w = slice(max(0, c - half), c + half + 1)
    return float(a_m[:, w, channel].mean() - a_b[:, w, channel].mean())


def deep_response_after_ablation(ctx, ablate_channels, deep_layer=DEEP_LAYER,
                                 deep_channel=DEEP_CHANNEL, half=20):
    """Deep channel's motif response (motif-minus-background window mean) after mean-ablating
    first-layer `ablate_channels`. The readout tensor is taken from the rebuilt (ablated) graph."""
    if not ablate_channels:
        am = keras.Model(ctx["model"].inputs, ctx["model"].get_layer(deep_layer).output)
    else:
        am = clone_with_ablation(ctx["model"], ctx["layer"], ablate_channels, ctx["bgmap"],
                                 readout_layer=deep_layer)
    r = _window_mean(am, ctx, deep_channel, half)
    del am; gc.collect()
    return r
