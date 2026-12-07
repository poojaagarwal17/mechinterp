#!/usr/bin/env python3
"""MYC first-layer committee -> deep-integrator causal tracing.

Tests, for the single-task MYC model, whether the first-layer causal channels
{53,56,46} (from the per-neuron downstream-influence screen) behave like a
*redundant committee* and whether a single deep neuron *integrates* their signal
-- the analog of the OCT4 result (committee ch8/1/63/13 -> ch46 @ main_add_7).

All effects use the same mean-ablation engine as run_block_ablation (replace a
channel's activation with its per-position background mean; rebuild the graph).

Outputs (results/myc_committee_integrator/):
  committee_redundancy.csv  -- every subset of the committee ablated at
      main_conv_0: output effect (counts_frac_removed, profile_frac_removed) and
      the total downstream motif response removed. joint vs sum-of-singles tells
      us redundant (joint ~= max single) vs additive (joint ~= sum).
  integrator_candidates.csv -- per readout-layer channel, the baseline motif
      response (motif-minus-background center-window mean); ranks the deep
      neurons most engaged by the motif.
  conditional_tracing.csv   -- for the top deep integrator candidates, the
      fraction of their motif response that collapses when the whole committee
      (and each member alone) is ablated upstream = the 'inherited' fraction.
"""
from __future__ import annotations
import gc, os
from itertools import combinations
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from run_block_ablation import (load_model, insert_motif, build_readout_model,
                                predict_all, responses, projection_fraction, COGNATE)
from tier2_ablation import read_fasta, model_inputs
from motif_depth_tracing_core import architectural_layers
from experiment1_common import one_hot

MODEL = "models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000"
FASTA = "data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa"
OUT = Path("results/myc_committee_integrator")
COMMITTEE = [53, 56, 46]          # MYC first-layer causal channels
N, BATCH = 100, 16


def total_norm(resp, keep):
    """sqrt(sum of squared motif-response norms) over the kept readouts."""
    return float(np.sqrt(sum(float(np.dot(resp[i], resp[i])) for i in keep)))


def main():
    from tensorflow import keras
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(MODEL)
    readouts = architectural_layers(model)
    nr = len(readouts)
    downstream = [i for i, name in enumerate(readouts) if name != "main_conv_0"]

    backgrounds = read_fasta(FASTA, N)
    motif_seqs = insert_motif(backgrounds, COGNATE["MYC"])

    # ---- baseline ----
    base = build_readout_model(model, None, None, None, readouts)
    prof_m0, cnt_m0, wm_m0 = predict_all(base, model, motif_seqs, BATCH, nr)
    prof_b0, cnt_b0, wm_b0 = predict_all(base, model, backgrounds, BATCH, nr)
    resp_base = responses(wm_m0, wm_b0)                 # list[nr] of [C] (motif-bg)
    counts_gain = float((cnt_m0 - cnt_b0).mean())
    base_total = total_norm(resp_base, downstream)
    del base; keras.backend.clear_session(); gc.collect()
    print(f"loaded; {nr} readouts, counts_gain={counts_gain:.4f}", flush=True)

    # background-mean map for main_conv_0 (shared by every subset)
    wmap = keras.Model(model.inputs, model.get_layer("main_conv_0").output)
    bgmap0 = np.asarray(wmap.predict(model_inputs(model, one_hot(backgrounds)),
                                     batch_size=BATCH, verbose=0), np.float64).mean(0)
    del wmap; keras.backend.clear_session(); gc.collect()

    # ---- ablate every non-empty subset of the committee at main_conv_0 ----
    subsets = [list(c) for r in range(1, len(COMMITTEE) + 1)
               for c in combinations(COMMITTEE, r)]
    rows, resp_by_subset = [], {}
    for S in subsets:
        abl = build_readout_model(model, "main_conv_0", S, bgmap0, readouts)
        prof_a, cnt_a, wm_ma = predict_all(abl, model, motif_seqs, BATCH, nr)
        _, _, wm_ba = predict_all(abl, model, backgrounds, BATCH, nr)
        resp_a = responses(wm_ma, wm_ba)
        resp_by_subset[tuple(S)] = resp_a
        del abl; keras.backend.clear_session(); gc.collect()

        counts_frac = float((cnt_m0 - cnt_a).mean() / counts_gain) if counts_gain else np.nan
        profile_frac = float(np.nanmean(projection_fraction(prof_m0, prof_b0, prof_a)))
        downstream_removed = 1.0 - total_norm(resp_a, downstream) / (base_total + 1e-12)
        rows.append(dict(subset="+".join(map(str, S)), k=len(S),
                         counts_frac_removed=counts_frac,
                         profile_frac_removed=profile_frac,
                         downstream_motif_removed=downstream_removed))
        print(f"  subset {str(S):14s} counts_frac={counts_frac:+.3f} "
              f"downstream_removed={downstream_removed:+.3f}", flush=True)
    red = pd.DataFrame(rows)
    red.to_csv(OUT / "committee_redundancy.csv", index=False)

    # redundancy verdict: joint (triple) vs sum of singles vs biggest single
    singles = red[red.k == 1].set_index("subset")["downstream_motif_removed"]
    triple = float(red[red.k == 3]["downstream_motif_removed"].iloc[0])
    print(f"\nREDUNDANCY  joint={triple:.3f}  sum_of_singles={singles.sum():.3f}  "
          f"max_single={singles.max():.3f} ({singles.idxmax()})", flush=True)

    # ---- integrator candidates: deep channels most engaged by the motif ----
    cand = []
    for i in downstream:
        for c in range(resp_base[i].shape[0]):
            cand.append(dict(layer_index=i, layer=readouts[i], channel=c,
                             baseline_motif_response=float(resp_base[i][c])))
    cand = pd.DataFrame(cand)
    cand["abs_response"] = cand.baseline_motif_response.abs()
    cand = cand.sort_values("abs_response", ascending=False).reset_index(drop=True)
    cand.to_csv(OUT / "integrator_candidates.csv", index=False)

    # ---- conditional tracing on the top deep candidates ----
    top = cand.head(25)
    trace = []
    triple_resp = resp_by_subset[tuple(COMMITTEE)]
    for _, r in top.iterrows():
        i, c = int(r.layer_index), int(r.channel)
        b = resp_base[i][c]
        rec = dict(layer=r.layer, channel=c, baseline_motif_response=b,
                   after_committee=float(triple_resp[i][c]),
                   inherited_frac_committee=float(1 - triple_resp[i][c] / b) if abs(b) > 1e-6 else np.nan)
        for m in COMMITTEE:
            ra = resp_by_subset[(m,)][i][c]
            rec[f"inherited_frac_ch{m}"] = float(1 - ra / b) if abs(b) > 1e-6 else np.nan
        trace.append(rec)
    trace = pd.DataFrame(trace)
    trace.to_csv(OUT / "conditional_tracing.csv", index=False)

    print("\n=== top deep integrator candidates (inherited fraction from committee) ===", flush=True)
    print(trace[["layer", "channel", "baseline_motif_response",
                 "inherited_frac_committee"] + [f"inherited_frac_ch{m}" for m in COMMITTEE]]
          .round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
