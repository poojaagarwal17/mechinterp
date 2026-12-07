import json
from pathlib import Path
from textwrap import dedent


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip().splitlines(True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(text).strip().splitlines(True),
    }


cells = [
md(r"""
# Experiment 0 — Characterizing BPNet's response to the Oct4 motif

This notebook tests whether the single-task Oct4 BPNet distinguishes `ATGCAAAT` from all 839 composition-matched alternatives, and whether that output-level response is robust as the insertion moves across the input.

The two analyses share model loading, genomic backgrounds, sequence insertion, prediction, uncertainty, and plotting helpers. Experiment 0A and 0B use **disjoint genomic backgrounds** so controls selected in 0A are evaluated independently in 0B.

Important conventions:

- Bias inputs are always zero, matching the existing in-silico notebooks in this folder.
- The count head is already on a log-count scale. No second logarithm is applied. If the head has multiple strand/task values, `logsumexp` combines them into one log-total-count value while the original columns are retained.
- Profile logits are converted to probabilities with a softmax over profile position, separately for each output channel.
- Genomic backgrounds—not permutations or positions—are the independent units for bootstrap confidence intervals.
- This is output-level characterization only; it makes no claim about internal channels or layers.
"""),
md(r"""
## Runtime

Run this notebook in a GPU-backed Sherlock Jupyter/Slurm session. The full design is large (roughly 210k sequences in 0A and 200k sequences in 0B with the defaults below). Start with `SMOKE_TEST = True`, then switch it off for the final run.

The environment used by the existing notebooks is Python 3.9 with TensorFlow 2.10. If imports fail, use the same kernel/environment as `new_bpnet.ipynb`.
"""),
code(r"""
import json
import random
from collections import Counter
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import display
from tensorflow import keras
from tqdm.auto import tqdm

SEED = 37
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.set_memory_growth(tf.config.list_physical_devices("GPU")[0], True) if tf.config.list_physical_devices("GPU") else None

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
"""),
md("## Configuration"),
code(r"""
ROOT = Path("/scratch/users/poojaa/interpretability")
MODEL_PATH = ROOT / "models/oct4_encsr392dga/ENCSR392DGA_split000"
REFERENCE_FASTA = Path("/oak/stanford/groups/akundaje/refs/mm10_no_alt_analysis_set_ENCODE.fasta")
BACKGROUND_BED = ROOT / "results/bpnet_gc_background_newmodel/gc_negatives.bed"
OUTDIR = ROOT / "results/experiment0_oct4_output_response"
OUTDIR.mkdir(parents=True, exist_ok=True)

MOTIF = "ATGCAAAT"
BATCH_SIZE = 64
PROFILE_OUTPUT_IS_LOGITS = True
PROFILE_HALF_WINDOW = 100       # output bins on each side of motif center
N_BOOTSTRAP = 2000

# Final design defaults
N_BACKGROUNDS_0A = 40
N_CENTER_POSITIONS_0A = 5
N_BACKGROUNDS_0B = 100
N_POSITIONS_0B = 65
N_CONTROLS_0B = 30

# Full profile output can be several GB. The default records compact per-sequence
# profile summaries plus background-level aligned differences. Set True only if
# the complete raw profile tensor is required and scratch quota is sufficient.
SAVE_FULL_PROFILE_OUTPUTS = False

# Fast end-to-end validation before the final GPU run.
SMOKE_TEST = False
if SMOKE_TEST:
    N_BACKGROUNDS_0A = 3
    N_CENTER_POSITIONS_0A = 1
    N_BACKGROUNDS_0B = 4
    N_POSITIONS_0B = 5
    N_CONTROLS_0B = 4
    N_BOOTSTRAP = 200

assert MODEL_PATH.exists(), MODEL_PATH
assert REFERENCE_FASTA.exists(), REFERENCE_FASTA
assert BACKGROUND_BED.exists(), BACKGROUND_BED
"""),
md("## Shared sequence, model, and statistical helpers"),
code(r"""
DNA_ALPHABET = np.array(list("ACGT"))
BASE_TO_INDEX = {base: i for i, base in enumerate(DNA_ALPHABET)}


def one_hot_encode(sequences):
    "Encode equal-length A/C/G/T strings as float32 [N, L, 4]."
    if not sequences:
        raise ValueError("No sequences supplied")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError(f"Sequences have unequal lengths: {sorted(lengths)}")
    encoded = np.zeros((len(sequences), len(sequences[0]), 4), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        for column, base in enumerate(sequence.upper()):
            if base not in BASE_TO_INDEX:
                raise ValueError(f"Unsupported base {base!r}")
            encoded[row, column, BASE_TO_INDEX[base]] = 1.0
    return encoded


def insert_at_start(background, insert, start):
    end = start + len(insert)
    if start < 0 or end > len(background):
        raise ValueError(f"Insertion [{start}, {end}) does not fit length {len(background)}")
    return background[:start] + insert + background[end:]


def unique_permutations(sequence):
    "All unique mono-nucleotide-composition-matched sequences, sorted."
    return sorted({"".join(chars) for chars in permutations(sequence)})


def hamming_distance(left, right):
    return sum(a != b for a, b in zip(left, right))


def read_bed_intervals(path, expected_length):
    intervals = []
    with open(path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            chrom, start, end = fields[0], int(fields[1]), int(fields[2])
            if end - start != expected_length:
                raise ValueError(
                    f"{path}:{line_number} has length {end-start}; expected {expected_length}"
                )
            intervals.append((chrom, start, end))
    return intervals


def load_disjoint_backgrounds(bed_path, fasta_path, input_length, n_a, n_b, seed):
    "Sample valid backgrounds once, then split into disjoint 0A/0B sets."
    import pysam

    intervals = read_bed_intervals(bed_path, input_length)
    order = np.random.default_rng(seed).permutation(len(intervals))
    sequences, metadata = [], []
    fasta = pysam.FastaFile(str(fasta_path))
    try:
        for index in order:
            chrom, start, end = intervals[int(index)]
            sequence = fasta.fetch(chrom, start, end).upper()
            if len(sequence) != input_length or set(sequence) - set("ACGT"):
                continue
            sequences.append(sequence)
            metadata.append({"chrom": chrom, "start": start, "end": end})
            if len(sequences) == n_a + n_b:
                break
    finally:
        fasta.close()
    if len(sequences) < n_a + n_b:
        raise ValueError(f"Found {len(sequences)} valid backgrounds; need {n_a+n_b}")
    return (sequences[:n_a], metadata[:n_a]), (sequences[n_a:], metadata[n_a:])


def save_background_metadata(metadata, path, experiment):
    with open(path, "w") as handle:
        json.dump({"experiment": experiment, "backgrounds": metadata}, handle, indent=2)
"""),
code(r"""
def model_inputs_for_sequences(model, one_hot):
    "Sequence plus neutral zero bias inputs, following existing project notebooks."
    inputs = [one_hot.astype(np.float32)]
    for model_input in model.inputs[1:]:
        shape = [len(one_hot)] + [int(dim) for dim in model_input.shape[1:]]
        inputs.append(np.zeros(shape, dtype=model_input.dtype.as_numpy_dtype))
    return inputs[0] if len(inputs) == 1 else inputs


def identify_prediction_heads(model, prediction):
    "Return (profile, logcounts) without relying only on output order."
    if isinstance(prediction, dict):
        lowered = {str(key).lower(): value for key, value in prediction.items()}
        profile = next(value for key, value in lowered.items() if "profile" in key)
        logcounts = next(value for key, value in lowered.items() if "count" in key)
        return np.asarray(profile), np.asarray(logcounts)

    values = list(prediction) if isinstance(prediction, (list, tuple)) else [prediction]
    arrays = [np.asarray(value) for value in values]
    profile_candidates = [array for array in arrays if array.ndim >= 3]
    count_candidates = [array for array in arrays if array.ndim <= 2]
    if len(profile_candidates) != 1 or len(count_candidates) != 1:
        shapes = [array.shape for array in arrays]
        raise ValueError(f"Could not uniquely identify profile/count heads from {shapes}")
    return profile_candidates[0], count_candidates[0]


def positional_softmax(values):
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def profile_probabilities(profile_output):
    profile_output = np.asarray(profile_output)
    if profile_output.ndim == 2:
        profile_output = profile_output[..., None]
    return positional_softmax(profile_output) if PROFILE_OUTPUT_IS_LOGITS else profile_output


def combined_logcount(logcounts):
    "Combine strand-level log-counts as log(sum(exp(x))); never re-log a count head."
    values = np.asarray(logcounts).reshape(len(logcounts), -1)
    maximum = values.max(axis=1, keepdims=True)
    return (maximum[:, 0] + np.log(np.exp(values - maximum).sum(axis=1))).astype(np.float32)


def predict_sequences(model, sequences, batch_size=BATCH_SIZE):
    one_hot = one_hot_encode(sequences)
    prediction = model.predict(model_inputs_for_sequences(model, one_hot), batch_size=batch_size, verbose=0)
    profile_raw, logcounts = identify_prediction_heads(model, prediction)
    return profile_probabilities(profile_raw).astype(np.float32), np.asarray(logcounts, dtype=np.float32)


def input_to_output_center(insert_start, motif_length, input_length, output_length):
    "Map an input motif center to a valid-convolution output coordinate."
    crop_left = (input_length - output_length) / 2
    return int(round(insert_start + (motif_length - 1) / 2 - crop_left))


def centered_profile_window(profile, output_center, half_window, pad_value=np.nan):
    "Extract [N, 2*half_window+1, C], padding unavailable boundary bins."
    width = 2 * half_window + 1
    result = np.full((len(profile), width, profile.shape[-1]), pad_value, dtype=np.float32)
    source_lo = max(0, output_center - half_window)
    source_hi = min(profile.shape[1], output_center + half_window + 1)
    target_lo = source_lo - (output_center - half_window)
    target_hi = target_lo + (source_hi - source_lo)
    if source_hi > source_lo:
        result[:, target_lo:target_hi] = profile[:, source_lo:source_hi]
    return result


def bootstrap_mean_ci(background_by_feature, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    "Bootstrap rows (genomic backgrounds), retaining repeated measures within rows."
    values = np.asarray(background_by_feature)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    means = np.nanmean(values[indices], axis=1)
    return np.nanquantile(means, [0.025, 0.975], axis=0)
"""),
md("## Load and inspect the Oct4 model"),
code(r"""
model = keras.models.load_model(str(MODEL_PATH), custom_objects={"tf": tf}, compile=False)
input_length = int(model.inputs[0].shape[1])

# One small prediction verifies output identification and geometry.
dummy = ["A" * input_length]
dummy_prediction = model.predict(
    model_inputs_for_sequences(model, one_hot_encode(dummy)), verbose=0
)
dummy_profile, dummy_logcounts = identify_prediction_heads(model, dummy_prediction)
profile_length = int(dummy_profile.shape[1])
profile_channels = int(dummy_profile.shape[2]) if dummy_profile.ndim == 3 else 1

print("Model:", model.name)
print("Inputs:", [(tensor.name, tuple(tensor.shape)) for tensor in model.inputs])
print("Outputs:", [(tensor.name, tuple(tensor.shape)) for tensor in model.outputs])
print("Input length:", input_length)
print("Profile length/channels:", profile_length, profile_channels)
print("Log-count shape:", dummy_logcounts.shape)
"""),
md("## Backgrounds and design geometry"),
code(r"""
(backgrounds_a, metadata_a), (backgrounds_b, metadata_b) = load_disjoint_backgrounds(
    BACKGROUND_BED, REFERENCE_FASTA, input_length,
    N_BACKGROUNDS_0A, N_BACKGROUNDS_0B, SEED,
)
save_background_metadata(metadata_a, OUTDIR / "backgrounds_0A.json", "0A")
save_background_metadata(metadata_b, OUTDIR / "backgrounds_0B.json", "0B")

all_permutations = unique_permutations(MOTIF)
assert len(all_permutations) == 840
assert Counter(MOTIF) == Counter(all_permutations[0])

center_start = (input_length - len(MOTIF)) // 2
center_offsets = np.arange(N_CENTER_POSITIONS_0A) - (N_CENTER_POSITIONS_0A - 1) / 2
positions_a = np.unique(np.rint(center_start + center_offsets).astype(int))
positions_b = np.unique(np.append(
    np.linspace(0, input_length - len(MOTIF), N_POSITIONS_0B, dtype=int), center_start
))

print(f"0A: {len(backgrounds_a)} backgrounds × {len(positions_a)} positions × 840 permutations")
print(f"0B: {len(backgrounds_b)} backgrounds × {len(positions_b)} positions × (1 + controls)")
print("0A insertion starts:", positions_a)
print("0B includes center:", center_start in positions_b)
"""),
md(r"""
## Experiment 0A — exhaustive composition-matched permutations

For each central position, a single prediction block contains every `(background, permutation)` pair. This avoids duplicated prediction code and keeps memory bounded. The compact table stores the original count-head values, combined log-total-count, centered profile mass, and profile peak. Optional raw profiles are written to one compressed HDF5 file rather than thousands of small files.
"""),
code(r"""
def run_experiment_0a(model, backgrounds, permutations_, insertion_starts, outdir):
    rows = []
    h5 = None
    if SAVE_FULL_PROFILE_OUTPUTS:
        import h5py
        h5 = h5py.File(outdir / "experiment_0A_full_profiles.h5", "w")

    try:
        for position_index, insert_start in enumerate(tqdm(insertion_starts, desc="0A positions")):
            sequences = [
                insert_at_start(background, sequence, int(insert_start))
                for background in backgrounds
                for sequence in permutations_
            ]
            profiles, logcounts = predict_sequences(model, sequences)
            output_center = input_to_output_center(
                int(insert_start), len(MOTIF), input_length, profiles.shape[1]
            )
            aligned = centered_profile_window(profiles, output_center, PROFILE_HALF_WINDOW)
            profile_mass = np.nansum(aligned, axis=(1, 2))
            profile_peak = np.nanmax(aligned, axis=(1, 2))
            combined = combined_logcount(logcounts)
            flat_counts = logcounts.reshape(len(logcounts), -1)

            for sequence_index, sequence in enumerate(permutations_):
                for background_index in range(len(backgrounds)):
                    flat_index = background_index * len(permutations_) + sequence_index
                    row = {
                        "background_id": background_index,
                        "position_index": position_index,
                        "insert_start": int(insert_start),
                        "sequence": sequence,
                        "is_oct4": sequence == MOTIF,
                        "logcount_total": float(combined[flat_index]),
                        "profile_center_mass": float(profile_mass[flat_index]),
                        "profile_center_peak": float(profile_peak[flat_index]),
                    }
                    row.update({f"logcount_head_{j}": float(value) for j, value in enumerate(flat_counts[flat_index])})
                    rows.append(row)

            if h5 is not None:
                h5.create_dataset(
                    f"position_{position_index:02d}", data=profiles,
                    compression="gzip", chunks=(1, profiles.shape[1], profiles.shape[2]),
                )
    finally:
        if h5 is not None:
            h5.close()

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "experiment_0A_predictions.csv.gz", index=False)
    return table


results_a = run_experiment_0a(model, backgrounds_a, all_permutations, positions_a, OUTDIR)
display(results_a.head())
"""),
md("### 0A summaries, percentile ranks, and motif-negative control selection"),
code(r"""
def percentile_rank(values, target):
    "Mid-rank percentile, so ties receive half credit."
    values = np.asarray(values)
    return 100 * (np.sum(values < target) + 0.5 * np.sum(values == target)) / len(values)


def summarize_0a(table):
    replicate = (
        table.groupby(["background_id", "sequence"], as_index=False)
        [["logcount_total", "profile_center_mass", "profile_center_peak"]].mean()
    )
    percentile_rows = []
    for background_id, group in replicate.groupby("background_id"):
        oct4_score = group.loc[group.sequence == MOTIF, "logcount_total"].iloc[0]
        percentile_rows.append({
            "background_id": background_id,
            "oct4_logcount_total": oct4_score,
            "oct4_percentile": percentile_rank(group.logcount_total, oct4_score),
        })
    percentiles = pd.DataFrame(percentile_rows)
    sequence_summary = (
        replicate.groupby("sequence", as_index=False)
        .agg(mean_logcount_total=("logcount_total", "mean"),
             sd_across_backgrounds=("logcount_total", "std"),
             mean_profile_center_mass=("profile_center_mass", "mean"))
        .sort_values("mean_logcount_total", ascending=False)
    )
    return replicate, percentiles, sequence_summary


replicate_a, percentile_a, sequence_summary_a = summarize_0a(results_a)
replicate_a.to_csv(OUTDIR / "experiment_0A_background_sequence_means.csv.gz", index=False)
percentile_a.to_csv(OUTDIR / "experiment_0A_oct4_percentiles.csv", index=False)
sequence_summary_a.to_csv(OUTDIR / "experiment_0A_sequence_ranking.csv", index=False)


def select_negative_controls(sequence_summary, n_controls, min_hamming=3, max_quantile=0.40):
    "Select evenly across the low-scoring 0A tail, excluding close Oct4 variants."
    candidates = sequence_summary[
        (sequence_summary.sequence != MOTIF)
        & (sequence_summary.sequence.map(lambda value: hamming_distance(value, MOTIF)) >= min_hamming)
    ].sort_values("mean_logcount_total")
    cutoff = candidates.mean_logcount_total.quantile(max_quantile)
    candidates = candidates[candidates.mean_logcount_total <= cutoff].reset_index(drop=True)
    indices = np.unique(np.linspace(0, len(candidates) - 1, n_controls, dtype=int))
    if len(indices) != n_controls:
        raise ValueError("Not enough distinct candidate controls")
    return candidates.iloc[indices].copy()


selected_controls = select_negative_controls(sequence_summary_a, N_CONTROLS_0B)
controls_b = selected_controls.sequence.tolist()
selected_controls.to_csv(OUTDIR / "experiment_0B_selected_controls.csv", index=False)
display(sequence_summary_a.head(15))
display(percentile_a.describe())
display(selected_controls)
"""),
md("### Figures 1–2: exhaustive response distribution and Oct4 percentile consistency"),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

oct4_mean = sequence_summary_a.loc[
    sequence_summary_a.sequence == MOTIF, "mean_logcount_total"
].iloc[0]
axes[0].hist(sequence_summary_a.mean_logcount_total, bins=45, color="0.55", edgecolor="white")
axes[0].axvline(oct4_mean, color="#d62728", lw=2.5, label=f"Oct4 ({oct4_mean:.3f})")
axes[0].set(xlabel="Mean predicted log-total-count", ylabel="Number of permutations",
            title="All 840 composition-matched permutations")
axes[0].legend()

axes[1].scatter(percentile_a.background_id, percentile_a.oct4_percentile, s=30, alpha=0.8)
axes[1].axhline(50, color="0.6", ls="--", lw=1)
axes[1].set(xlabel="Genomic background", ylabel="Oct4 percentile among 840",
            ylim=(0, 100), title="Oct4 specificity across sequence contexts")

fig.tight_layout()
fig.savefig(OUTDIR / "fig_0A_permutation_distribution_and_percentiles.png", dpi=200)
plt.show()
"""),
md(r"""
## Experiment 0B — positional robustness on independent backgrounds

At each insertion position, the prediction block is ordered as background × condition (`Oct4`, then the fixed controls). The paired effect is computed within each background:

\[
\Delta_{count}(b,p)=f_{logcount}(x^{Oct4}_{b,p})-
\frac{1}{K}\sum_k f_{logcount}(x^{control_k}_{b,p}).
\]

The same pairing is used for motif-aligned profile probabilities. Boundary positions retain count results, while unavailable profile-window bins are `NaN` and excluded only from the corresponding aggregate bin.
"""),
code(r"""
def run_experiment_0b(model, backgrounds, controls, insertion_starts, outdir):
    conditions = [MOTIF] + list(controls)
    count_effect = np.full((len(backgrounds), len(insertion_starts)), np.nan, np.float32)
    profile_effect = np.full(
        (len(backgrounds), len(insertion_starts), 2 * PROFILE_HALF_WINDOW + 1, profile_channels),
        np.nan, np.float32,
    )
    rows = []
    h5 = None
    if SAVE_FULL_PROFILE_OUTPUTS:
        import h5py
        h5 = h5py.File(outdir / "experiment_0B_full_profiles.h5", "w")

    try:
        for position_index, insert_start in enumerate(tqdm(insertion_starts, desc="0B positions")):
            sequences = [
                insert_at_start(background, condition, int(insert_start))
                for background in backgrounds
                for condition in conditions
            ]
            profiles, logcounts = predict_sequences(model, sequences)
            output_center = input_to_output_center(
                int(insert_start), len(MOTIF), input_length, profiles.shape[1]
            )
            aligned = centered_profile_window(profiles, output_center, PROFILE_HALF_WINDOW)
            grouped_profiles = aligned.reshape(len(backgrounds), len(conditions), *aligned.shape[1:])
            grouped_counts = combined_logcount(logcounts).reshape(len(backgrounds), len(conditions))
            count_effect[:, position_index] = grouped_counts[:, 0] - grouped_counts[:, 1:].mean(axis=1)
            profile_effect[:, position_index] = grouped_profiles[:, 0] - grouped_profiles[:, 1:].mean(axis=1)

            flat_counts = logcounts.reshape(len(logcounts), -1)
            profile_mass = np.nansum(aligned, axis=(1, 2))
            for background_index in range(len(backgrounds)):
                for condition_index, sequence in enumerate(conditions):
                    flat_index = background_index * len(conditions) + condition_index
                    row = {
                        "background_id": background_index,
                        "position_index": position_index,
                        "insert_start": int(insert_start),
                        "condition_index": condition_index,
                        "sequence": sequence,
                        "is_oct4": condition_index == 0,
                        "logcount_total": float(grouped_counts[background_index, condition_index]),
                        "profile_center_mass": float(profile_mass[flat_index]),
                    }
                    row.update({f"logcount_head_{j}": float(value) for j, value in enumerate(flat_counts[flat_index])})
                    rows.append(row)

            if h5 is not None:
                h5.create_dataset(
                    f"position_{position_index:02d}", data=profiles,
                    compression="gzip", chunks=(1, profiles.shape[1], profiles.shape[2]),
                )
    finally:
        if h5 is not None:
            h5.close()

    table = pd.DataFrame(rows)
    table.to_csv(outdir / "experiment_0B_predictions.csv.gz", index=False)
    np.savez_compressed(
        outdir / "experiment_0B_paired_effects.npz",
        insertion_starts=np.asarray(insertion_starts),
        relative_starts=np.asarray(insertion_starts) - center_start,
        count_effect=count_effect,
        profile_effect=profile_effect,
        profile_offsets=np.arange(-PROFILE_HALF_WINDOW, PROFILE_HALF_WINDOW + 1),
        controls=np.asarray(controls),
    )
    return table, count_effect, profile_effect


results_b, count_effect_b, profile_effect_b = run_experiment_0b(
    model, backgrounds_b, controls_b, positions_b, OUTDIR
)
display(results_b.head())
"""),
md("### Figures 3–5: positional count effect, aligned profile response, and context dependence"),
code(r"""
relative_positions = positions_b - center_start
count_ci = bootstrap_mean_ci(count_effect_b, seed=SEED + 1)
mean_count_effect = np.nanmean(count_effect_b, axis=0)

# Average strands/output channels only for visualization; channel-resolved data
# remain in experiment_0B_paired_effects.npz.
mean_profile_effect = np.nanmean(profile_effect_b, axis=(0, 3)).T
profile_offsets = np.arange(-PROFILE_HALF_WINDOW, PROFILE_HALF_WINDOW + 1)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(relative_positions, mean_count_effect, color="#1f77b4", lw=2)
ax.fill_between(relative_positions, count_ci[0], count_ci[1], color="#1f77b4", alpha=0.25,
                label="95% background bootstrap CI")
ax.axhline(0, color="black", lw=1)
ax.axvline(0, color="0.5", ls="--", lw=1)
ax.set(xlabel="Insertion start relative to centered insertion (bp)",
       ylabel="Oct4 − mean control predicted log-total-count",
       title="Oct4 count effect across insertion positions")
ax.legend()
fig.tight_layout()
fig.savefig(OUTDIR / "fig_0B_logcount_effect_vs_position.png", dpi=200)
plt.show()

fig, ax = plt.subplots(figsize=(11, 5.5))
finite = np.abs(mean_profile_effect[np.isfinite(mean_profile_effect)])
limit = np.quantile(finite, 0.99) if len(finite) else 1
image = ax.imshow(mean_profile_effect, aspect="auto", origin="lower", cmap="coolwarm",
                  vmin=-limit, vmax=limit,
                  extent=[relative_positions[0], relative_positions[-1],
                          profile_offsets[0], profile_offsets[-1]])
fig.colorbar(image, ax=ax, label="Oct4 − mean control profile probability")
ax.set(xlabel="Insertion start relative to center (bp)",
       ylabel="Profile bin relative to motif center",
       title="Motif-aligned predicted profile difference")
fig.tight_layout()
fig.savefig(OUTDIR / "fig_0B_aligned_profile_difference.png", dpi=200)
plt.show()

# Each background contributes one value after averaging its repeated positions.
background_effect = np.nanmean(count_effect_b, axis=1)
background_ci = bootstrap_mean_ci(background_effect[:, None], seed=SEED + 2)[:, 0]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(background_effect, bins=min(25, max(5, len(background_effect) // 3)),
        color="#9467bd", edgecolor="white")
ax.axvline(background_effect.mean(), color="black", lw=2,
           label=f"mean={background_effect.mean():.3f}\n95% CI [{background_ci[0]:.3f}, {background_ci[1]:.3f}]")
ax.axvline(0, color="0.5", ls="--", lw=1)
ax.set(xlabel="Background-mean Oct4 count effect", ylabel="Genomic backgrounds",
       title="Context dependence of the Oct4 response")
ax.legend()
fig.tight_layout()
fig.savefig(OUTDIR / "fig_0B_background_effect_distribution.png", dpi=200)
plt.show()
"""),
md("## Reproducibility summary and reusable dataset manifest"),
code(r"""
summary = {
    "seed": SEED,
    "model_path": str(MODEL_PATH),
    "reference_fasta": str(REFERENCE_FASTA),
    "background_bed": str(BACKGROUND_BED),
    "motif": MOTIF,
    "input_length": input_length,
    "profile_length": profile_length,
    "profile_channels": profile_channels,
    "profile_output_is_logits": PROFILE_OUTPUT_IS_LOGITS,
    "bias_inputs": "zeros",
    "n_permutations_0A": len(all_permutations),
    "n_backgrounds_0A": len(backgrounds_a),
    "positions_0A": positions_a.tolist(),
    "n_backgrounds_0B": len(backgrounds_b),
    "positions_0B": positions_b.tolist(),
    "controls_0B": controls_b,
    "control_selection": "<=40th percentile of 0A mean logcount; Hamming distance >=3; evenly sampled",
    "background_sets_disjoint": True,
    "bootstrap_unit": "genomic background",
    "n_bootstrap": N_BOOTSTRAP,
    "save_full_profile_outputs": SAVE_FULL_PROFILE_OUTPUTS,
    "smoke_test": SMOKE_TEST,
}
with open(OUTDIR / "experiment0_manifest.json", "w") as handle:
    json.dump(summary, handle, indent=2)

print(json.dumps(summary, indent=2))
print("\nOutputs written to", OUTDIR)
"""),
md(r"""
## Interpretation checklist

Use the output figures and tables to report:

1. Oct4's mean rank and distribution of background-specific percentile ranks—not merely whether it ranks first.
2. The range and sign of matched log-count effects across insertion positions, with background-bootstrap intervals.
3. Whether the profile-difference ridge follows the inserted motif and where boundary truncation begins.
4. The spread of background-level effects as evidence for or against context dependence.
5. Any high-scoring non-Oct4 permutations for a separate motif-similarity analysis. This notebook ranks them but intentionally does not label known motifs without an explicit motif database/scanner.

The saved backgrounds, controls, predictions, paired effects, and manifest form the validated dataset for later activation experiments.
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

Path("experiment0_oct4_output_response.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")
