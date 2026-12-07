#!/usr/bin/env python3
"""Mean-ablation of first-layer channels to their GC-background level.

For each candidate first-layer channel, replace that channel's activation map with
its mean over the GC-background sequences (NOT scrambles), then run the model
forward on OCT4-motif-inserted sequences and measure the predicted OCT4 counts.
The drop in predicted counts (relative to the full motif-induced increase) is the
channel's causal contribution to the OCT4 prediction.

Channels come from `results/partial_motif_detectors/ablation_candidates.csv`
(tagged by discovery method: weight_full/partial, percentile, activation_raw,
layer_norm, bg_zscore, z25_sdnorm_1a).

Runs model inference -> driven by ablate_channels_to_background.ipynb on a GPU node
(or call run_model() directly). Weight-only candidate assembly is a separate step.
"""
from __future__ import annotations
import argparse, csv, gc
from pathlib import Path
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras

from experiment1_common import one_hot
from correlate_oct4_first_layer_filters import load_model_compat

ROOT = Path("/scratch/users/poojaa/interpretability")
MOTIF = "ATGCAAAT"
COUNTS_SELECTOR = 1  # both models: outputs are [profile, counts] / [Oct4 profile, Oct4 counts, ...]

CONFIG = {
    "new": dict(model=ROOT / "models/oct4_encsr392dga/ENCSR392DGA_split000",
                layer="main_conv_0", legacy=False,
                fasta=ROOT / "data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa"),
    "old": dict(model=ROOT / "bpnet.model.h5",
                layer="conv1d_1", legacy=True,
                fasta=ROOT / "data/paired_bpnet_backgrounds/old_bpnet_backgrounds_1000.fa"),
}


def read_fasta(path, n):
    seqs, cur = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur = []
        elif line:
            cur.append(line.upper())
    if cur: seqs.append("".join(cur))
    return seqs[:n]


def insert_motif(seqs, motif):
    out = []
    for s in seqs:
        c = (len(s) - len(motif)) // 2
        out.append(s[:c] + motif + s[c + len(motif):])
    return out


def model_inputs(model, x):
    """Sequence input plus zero-filled bias inputs; dynamic (None) spatial dims are
    filled with the model's profile output length (e.g. old model's bias/*/profile)."""
    x = x.astype(np.float32)
    prof_len = int(model.outputs[0].shape[1])
    z = [x]
    for t in model.inputs[1:]:
        shape = [len(x)] + [int(d) if d is not None else prof_len for d in t.shape[1:]]
        z.append(np.zeros(shape, t.dtype.as_numpy_dtype))
    return z if len(z) > 1 else z[0]


def predict_counts(model, seqs, batch=8):
    x = one_hot(seqs)
    adapted = model_inputs(model, x)
    pred = model.predict(adapted, batch_size=batch, verbose=0)
    out = pred[COUNTS_SELECTOR] if isinstance(pred, (list, tuple)) else pred
    a = np.asarray(out, dtype=np.float64)
    return a.reshape(a.shape[0], -1).sum(axis=1)  # one scalar (summed log-counts) per sequence


class MeanAblate(keras.layers.Wrapper):
    """Replace one channel's feature map with a fixed per-position background mean."""
    def __init__(self, layer, channel, bg_mean_vec, **kw):
        super().__init__(layer, **kw)
        self.channel = int(channel)
        self.bg_mean_vec = tf.constant(np.asarray(bg_mean_vec, np.float32))  # [L]

    def call(self, x, **kw):
        y = self.layer(x, **kw)                       # [B, L, C]
        C = int(y.shape[-1])
        repl = tf.broadcast_to(self.bg_mean_vec[tf.newaxis, :], tf.shape(y)[:2])  # [B, L]
        onehot = tf.one_hot(self.channel, C, dtype=y.dtype)                        # [C]
        return y * (1.0 - onehot) + repl[:, :, tf.newaxis] * onehot               # [B, L, C]


def clone_with_mean_ablation(model, target_layer, channel, bg_mean_vec):
    """Rebuild the functional graph, substituting MeanAblate at the target layer.
    Reuses the original layer objects (weights carry over; no get_config round-trip,
    which the legacy model's Lambda layers do not support)."""
    tmap = {id(inp): inp for inp in model.inputs}
    wrapper = None
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        src = layer.input
        mapped = [tmap[id(t)] for t in src] if isinstance(src, (list, tuple)) else tmap[id(src)]
        if layer.name == target_layer:
            if wrapper is None:
                wrapper = MeanAblate(layer, channel, bg_mean_vec, name=f"{layer.name}_meanabl")
            new_out = wrapper(mapped)
        else:
            new_out = layer(mapped)
        dst = layer.output
        if isinstance(dst, (list, tuple)):
            for o, n in zip(dst, new_out): tmap[id(o)] = n
        else:
            tmap[id(dst)] = new_out
    outs = [tmap[id(o)] for o in model.outputs]
    return keras.Model(model.inputs, outs)


def run_model(stem, n_backgrounds, batch):
    cfg = CONFIG[stem]
    print(f"[{stem}] loading {cfg['model']}")
    model = load_model_compat(cfg["model"]) if cfg["legacy"] else \
        keras.models.load_model(str(cfg["model"]), custom_objects={"tf": tf}, compile=False)
    layer = cfg["layer"]

    bg = read_fasta(cfg["fasta"], n_backgrounds)
    motif_seqs = insert_motif(bg, MOTIF)
    print(f"[{stem}] {len(bg)} backgrounds; layer {layer}; input len {len(bg[0])}")

    # Per-position background mean at the target layer (shape [L, C]).
    act_model = keras.Model(model.inputs, model.get_layer(layer).output)
    bg_act = act_model.predict(model_inputs(model, one_hot(bg)), batch_size=batch, verbose=0)
    bg_mean = np.asarray(bg_act, np.float64).mean(axis=0)  # [L, C]
    print(f"[{stem}] background activation {bg_act.shape} -> mean map {bg_mean.shape}")

    # Baselines (no ablation): predicted OCT4 counts with and without the motif.
    signal_motif = predict_counts(model, motif_seqs, batch)
    signal_bg = predict_counts(model, bg, batch)
    motif_gain = signal_motif.mean() - signal_bg.mean()
    print(f"[{stem}] mean counts  motif={signal_motif.mean():.4f}  bg={signal_bg.mean():.4f}  "
          f"motif_gain={motif_gain:.4f}")

    cands = [r for r in csv.DictReader(open(ROOT / "results/partial_motif_detectors/ablation_candidates.csv"))
             if r["model"] == stem]
    rows = []
    for r in cands:
        ch = int(r["channel"])
        abl = clone_with_mean_ablation(model, layer, ch, bg_mean[:, ch])
        s_abl = predict_counts(abl, motif_seqs, batch)
        drop = signal_motif.mean() - s_abl.mean()
        rows.append(dict(
            model=stem, layer=layer, channel=ch, methods=r["methods"],
            signal_motif=signal_motif.mean(), signal_bg=signal_bg.mean(),
            signal_ablated=s_abl.mean(), abs_drop=drop,
            frac_motif_signal_removed=drop / motif_gain if motif_gain != 0 else np.nan,
        ))
        print(f"[{stem}] ch{ch:>2} ({r['methods']}): drop={drop:+.4f} "
              f"frac_removed={rows[-1]['frac_motif_signal_removed']:+.3f}")
        del abl; gc.collect()

    df = pd.DataFrame(rows).sort_values("frac_motif_signal_removed", ascending=False)
    out = ROOT / f"results/partial_motif_detectors/{stem}_channel_ablation.csv"
    df.to_csv(out, index=False)
    print(f"[{stem}] wrote {out}")
    del model, act_model; keras.backend.clear_session(); gc.collect()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["new", "old"])
    ap.add_argument("--n-backgrounds", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="tiny run: 2 backgrounds")
    args = ap.parse_args()
    n = 2 if args.smoke else args.n_backgrounds
    for stem in args.models:
        run_model(stem, n, args.batch)


if __name__ == "__main__":
    main()
