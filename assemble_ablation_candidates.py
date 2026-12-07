#!/usr/bin/env python3
"""Assemble first-layer candidate channels per discovery method, both models."""
import csv, json, math
from pathlib import Path
from collections import defaultdict

ROOT = Path("/scratch/users/poojaa/interpretability")
def load(p): return list(csv.DictReader(open(p)))
def topk(rows, col, k=5, absolute=True, finite=True):
    out=[]
    for x in rows:
        v=x.get(col)
        try: fv=float(v)
        except (TypeError,ValueError): continue
        if finite and not math.isfinite(fv): continue
        out.append((abs(fv) if absolute else fv, int(x['channel'])))
    out.sort(reverse=True)
    return [c for _,c in out[:k]]

MODELS = {"new":"main_conv_0", "old":"conv1d_1"}
raw = {m: load(ROOT/f"results/bpnet_raw_effect_controls100_{m}/raw_effect_bootstrap_channel_scores.csv") for m in MODELS}
ln  = load(ROOT/"results/bpnet_layer_normalized_effects_controls100/layer_normalized_channel_scores.csv")
bz  = load(ROOT/"results/bpnet_background_normalized_zscores_controls100/background_normalized_channel_scores.csv")
a1  = load(ROOT/"results/experiment1a_all_positions/channel_map_with_spatial_summary.csv")
def summ(m): return load(ROOT/f"results/partial_motif_detectors/{m}_channel_summary.csv")

methods = defaultdict(lambda: defaultdict(set))  # methods[model][channel] = {method,...}
def add(model, chans, name):
    for c in chans: methods[model][int(c)].add(name)

for m,lay in MODELS.items():
    rr=[x for x in raw[m] if x['layer']==lay]
    add(m, topk(rr,'oct4_percentile_mean',5,absolute=False), "percentile")
    add(m, topk(rr,'raw_oct4_minus_far_mean',5,absolute=False), "activation_raw")
    lnr=[x for x in ln if x['layer']==lay and m in x.get('model','').lower()]
    add(m, topk(lnr,'layer_normalized_oct4_minus_scramble',5,absolute=True), "layer_norm")
    bzr=[x for x in bz if x['layer']==lay and m in x.get('model','').lower()]
    add(m, topk(bzr,'z_unfloored',5,absolute=True,finite=True), "bg_zscore")
    s=summ(m)
    add(m, [r['channel'] for r in s if float(r['full_motif_q'])<=0.05], "weight_full")
    add(m, [r['channel'] for r in s if float(r['best_fragment_q'])<=0.05 and float(r['best_fragment_correlation'])>=0.5 and float(r['full_motif_q'])>0.05], "weight_partial")

# 1a SD-normalized / 25%-z (new model only)
sel=[int(x['channel']) for x in a1 if x['layer']=='main_conv_0' and x.get('selected_for_validation','').lower() in ('true','1')]
add("new", sel, "z25_sdnorm_1a")

rows=[]
for m,lay in MODELS.items():
    for ch in sorted(methods[m]):
        rows.append(dict(model=m, layer=lay, channel=ch, methods=";".join(sorted(methods[m][ch]))))
with open(ROOT/"results/partial_motif_detectors/ablation_candidates.csv","w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=["model","layer","channel","methods"]); w.writeheader(); w.writerows(rows)

for m in MODELS:
    chs=sorted(methods[m])
    print(f"{m} {MODELS[m]}: {len(chs)} union channels -> {chs}")
    for ch in chs:
        print(f"    ch{ch:>2}: {';'.join(sorted(methods[m][ch]))}")
