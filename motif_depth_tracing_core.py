#!/usr/bin/env python3
"""Shared, leakage-safe utilities for the BPNet depth-tracing notebooks.

The module intentionally has no TensorFlow import at module import time.  This
lets manifests, probe tables, and geometry tests run in a light CPU environment;
model extraction and patching import TensorFlow only when called.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


DNA = "ACGT"
DEFAULT_MOTIFS = {
    "OCT4": "ATGCAAAT",
    "SOX2": "CATTGTT",
    "NANOG": "TAATGG",
    "KLF4": "GGGCGG",
}


def read_fasta(path):
    records, name, bases = [], None, []
    with Path(path).open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(bases).upper()))
                name, bases = line[1:].split()[0], []
            else:
                bases.append(line)
    if name is not None:
        records.append((name, "".join(bases).upper()))
    return records


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def distant_scrambles(motif, n=4, seed=20261202, preferred_min_distance=4, strict=True):
    """Composition-matched controls at the best attainable distance.

    Low-complexity motifs (e.g. ``GGGCGG``) have few distinct permutations; with
    ``strict=False`` the result is capped at however many eligible scrambles
    exist instead of raising, so a mixed-complexity panel can be built with a
    single requested count.
    """
    permutations = sorted({"".join(x) for x in itertools.permutations(motif)
                           if "".join(x) != motif})
    maximum = max((hamming(x, motif) for x in permutations), default=0)
    threshold = min(preferred_min_distance, maximum)
    choices = [x for x in permutations if hamming(x, motif) >= threshold]
    if len(choices) < n:
        if strict:
            raise ValueError(f"{motif}: only {len(choices)} eligible scrambles at distance "
                             f">={threshold}; requested {n}")
        n = len(choices)
    # Motif-specific seed makes results stable if motif dictionary order changes.
    digest = int(hashlib.sha256(motif.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + digest)
    return [choices[i] for i in rng.choice(len(choices), n, replace=False)]


def split_for_background(index):
    if not 0 <= index < 100:
        raise ValueError("The pilot expects background indices 0..99")
    return "train" if index < 60 else "validation" if index < 80 else "test"


def make_pilot_manifest(background_fasta, motifs=None, n_scrambles=4,
                        seed=20261202, include_background=True, controls=None):
    """Create the extensible first-milestone stimulus table.

    Conditions are keyed independently of background, so later condition tables
    can be appended and extraction can skip existing ``example_id`` values.
    """
    motifs = dict(DEFAULT_MOTIFS if motifs is None else motifs)
    records = read_fasta(background_fasta)
    if len(records) < 100:
        raise ValueError(f"Expected >=100 backgrounds, found {len(records)}")
    lengths = {len(x[1]) for x in records[:100]}
    if len(lengths) != 1:
        raise ValueError(f"Background lengths differ: {sorted(lengths)}")
    rows = []
    for bi, (background_id, background) in enumerate(records[:100]):
        split = split_for_background(bi)
        center = len(background) // 2
        for motif_name, motif in motifs.items():
            start = center - len(motif) // 2
            if include_background:
                rows.append(dict(example_id=f"b{bi:03d}__{motif_name}__background",
                                 background_index=bi, background_id=background_id, split=split,
                                 condition_id=f"{motif_name}__background",
                                 condition_type="background", motif_name=motif_name,
                                 sequence_variant="", orientation="none", insertion_offset=0,
                                 insertion_start=start, inserted_sequence="",
                                 scramble_hamming=np.nan, is_motif=0))
            conditions = [(f"{motif_name}__motif", "motif", motif, 1)]
            motif_controls = (controls[motif_name][:n_scrambles] if controls and motif_name in controls
                              else distant_scrambles(motif, n_scrambles, seed))
            conditions += [(f"{motif_name}__scramble_{i:03d}", "scramble", x, 0)
                           for i, x in enumerate(motif_controls)]
            for condition_id, kind, inserted, is_motif in conditions:
                rows.append(dict(example_id=f"b{bi:03d}__{condition_id}", background_index=bi,
                                 background_id=background_id, split=split,
                                 condition_id=condition_id, condition_type=kind,
                                 motif_name=motif_name, sequence_variant=inserted,
                                 orientation="forward", insertion_offset=0,
                                 insertion_start=start, inserted_sequence=inserted,
                                 scramble_hamming=(hamming(inserted, motif)
                                                   if kind == "scramble" else np.nan),
                                 is_motif=is_motif))
    result = pd.DataFrame(rows)
    assert result.groupby("background_index").split.nunique().max() == 1
    return result


def materialize_sequence(background, row):
    inserted = row["inserted_sequence"]
    if not inserted:
        return background
    start = int(row["insertion_start"])
    return background[:start] + inserted + background[start + len(inserted):]


def one_hot(sequences):
    lookup = {x: i for i, x in enumerate(DNA)}
    result = np.zeros((len(sequences), len(sequences[0]), 4), np.float32)
    for i, sequence in enumerate(sequences):
        for j, base in enumerate(sequence):
            if base in lookup:
                result[i, j, lookup[base]] = 1
    return result


def model_inputs(model, encoded):
    values = []
    for tensor in model.inputs:
        name = tensor.name.split(":")[0]
        if name == "sequence" or (len(model.inputs) == 1 and not values):
            values.append(encoded)
        else:
            shape = [len(encoded)] + [int(x) for x in tensor.shape[1:]]
            values.append(np.zeros(shape, tensor.dtype.as_numpy_dtype))
    return values[0] if len(values) == 1 else values


def architectural_layers(model):
    """Return conv/add/ReLU states in model order, excluding output wrappers."""
    preferred = ["main_conv_0", "main_conv_0_relu"]
    for i in range(1, 9):
        preferred += [f"main_dil_conv_{i}", f"main_add_{i}", f"main_add_{i}_relu"]
    available = {x.name for x in model.layers}
    if set(preferred).issubset(available):
        return preferred
    names = []
    for layer in model.layers:
        cls = layer.__class__.__name__.lower()
        if any(token in cls for token in ("conv1d", "add", "relu")) and len(layer.output.shape) == 3:
            names.append(layer.name)
    return names


def infer_geometry(model, layer_names, input_length):
    """Infer exact 1D receptive-field geometry from Keras tensor connectivity.

    State is ``(jump, receptive_field, first_center)`` in input coordinates.
    Residual merges must have identical geometry; this assertion catches silent
    crop/padding errors rather than falling back to proportional coordinates.
    """
    states = {id(model.inputs[0]): (1.0, 1.0, 0.0)}
    rows = []
    for layer in model.layers:
        inputs = layer.input if isinstance(layer.input, (list, tuple)) else [layer.input]
        known = [states.get(id(x)) for x in inputs]
        if not known or any(x is None for x in known):
            # Bias inputs and output-only branches do not affect trunk geometry.
            continue
        name = layer.__class__.__name__.lower()
        if "global" in name and "pool" in name:
            # Global pooling collapses the length axis; it and everything after it
            # (counts head) are downstream of the trunk, so trunk geometry stops
            # here. Not registering its output leaves downstream layers untracked.
            continue
        if len(known) > 1:
            # A residual/skip merge must be aligned (same jump and center), but its
            # branches legitimately differ in receptive field: the dilated-conv
            # branch sees wider context than the skip. Require alignment to match
            # (this still catches silent crop/padding errors), and take the merged
            # receptive field as the max over branches.
            jumps = [x[0] for x in known]
            firsts = [x[2] for x in known]
            if not (np.allclose(jumps, jumps[0]) and np.allclose(firsts, firsts[0])):
                raise ValueError(f"Alignment mismatch at merge {layer.name}: {known}")
            state = (jumps[0], max(x[1] for x in known), firsts[0])
        else:
            jump, rf, first = known[0]
            if "conv1d" in name or "pooling1d" in name:
                kernel = int(layer.kernel_size[0] if hasattr(layer, "kernel_size") else layer.pool_size[0])
                dilation = int(layer.dilation_rate[0]) if hasattr(layer, "dilation_rate") else 1
                stride = int(layer.strides[0])
                effective = dilation * (kernel - 1) + 1
                padding = getattr(layer, "padding", "valid").lower()
                if padding == "valid":
                    pad_left = 0
                elif padding == "same":
                    out_len = int(layer.output.shape[1])
                    total = max((out_len - 1) * stride + effective - int(inputs[0].shape[1]), 0)
                    pad_left = total // 2
                elif padding == "causal":
                    pad_left = effective - 1
                else:
                    raise ValueError(f"Unsupported padding {padding} at {layer.name}")
                state = (jump * stride, rf + (effective - 1) * jump,
                         first + ((effective - 1) / 2 - pad_left) * jump)
            elif "cropping1d" in name:
                left = int(layer.cropping[0])
                state = (jump, rf, first + left * jump)
            elif "zeropadding1d" in name:
                left = int(layer.padding[0])
                state = (jump, rf, first - left * jump)
            else:
                state = known[0]
        outputs = layer.output if isinstance(layer.output, (list, tuple)) else [layer.output]
        for output in outputs:
            states[id(output)] = state
        if layer.name in layer_names:
            jump, rf, first = state
            rows.append(dict(layer=layer.name, output_length=int(layer.output.shape[1]),
                             n_channels=int(layer.output.shape[-1]), jump=jump,
                             receptive_field=rf, first_center=first,
                             last_center=first + (int(layer.output.shape[1]) - 1) * jump))
    result = pd.DataFrame(rows)
    missing = set(layer_names) - set(result.layer)
    if missing:
        raise ValueError(f"Could not infer geometry for: {sorted(missing)}")
    return result.set_index("layer").loc[layer_names].reset_index()


def aligned_indices(insertion_start, motif_length, geometry_row, half_width=16):
    midpoint = insertion_start + (motif_length - 1) / 2
    coordinate = (midpoint - geometry_row.first_center) / geometry_row.jump
    anchor = int(np.round(coordinate))
    indices = np.arange(anchor - half_width, anchor + half_width + 1)
    if indices.min() < 0 or indices.max() >= int(geometry_row.output_length):
        raise ValueError(f"Local window falls outside {geometry_row.layer}")
    centers = geometry_row.first_center + indices * geometry_row.jump
    return indices.astype(np.int32), centers


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def participation_ratio(values):
    values = np.asarray(values, float)
    squared = np.square(values)
    return float(squared.sum() ** 2 / (np.square(squared).sum() + 1e-12))


def coefficient_subspace(coef, tolerance=1e-8):
    coef = np.atleast_2d(np.asarray(coef, float)).T
    u, singular, _ = np.linalg.svd(coef, full_matrices=False)
    keep = singular > tolerance * (singular[0] if len(singular) else 1)
    return u[:, keep], singular[keep]


def principal_angle_overlap(a, b):
    """Mean squared canonical cosine; 0=orthogonal, 1=identical subspaces."""
    qa, _ = coefficient_subspace(a)
    qb, _ = coefficient_subspace(b)
    if qa.shape[1] == 0 or qb.shape[1] == 0:
        return np.nan, np.array([])
    cosines = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.mean(np.square(cosines))), np.degrees(np.arccos(np.clip(cosines, 0, 1)))


def channel_support_overlap(a, b, fraction=0.2):
    sa = np.linalg.norm(np.atleast_2d(a), axis=0)
    sb = np.linalg.norm(np.atleast_2d(b), axis=0)
    k = max(1, int(np.ceil(fraction * len(sa))))
    ia = set(np.argpartition(sa, -k)[-k:])
    ib = set(np.argpartition(sb, -k)[-k:])
    return len(ia & ib) / len(ia | ib)


def bootstrap_mean_ci(values, groups, n_bootstrap=2000, seed=20261202):
    frame = pd.DataFrame({"value": values, "group": groups})
    means = frame.groupby("group").value.mean().to_numpy()
    rng = np.random.default_rng(seed)
    samples = means[rng.integers(0, len(means), (n_bootstrap, len(means)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(means.mean()), float(low), float(high)
