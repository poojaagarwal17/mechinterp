import json
from pathlib import Path


def lines(text):
    return [line + "\n" for line in text.strip("\n").split("\n")]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines(text),
    }


cells = [
markdown(r'''
# Experiment 1A — Identifying Oct4-associated channels and layers in BPNet

This notebook asks which **post-ReLU internal channels** respond selectively when the canonical Oct4 sequence `ATGCAAAT` replaces a composition-matched 8-mer.

It deliberately reuses Experiment 0A:

- the same single-task Oct4 BPNet model and zero-valued bias inputs;
- the same 40 genomic backgrounds and five central insertion positions;
- all 840 unique permutations (Oct4 + 839 alternatives);
- the same seed and sequence/insertion conventions.

The 40 backgrounds are divided once into **30 discovery backgrounds** and **10 held-out validation backgrounds**. Discovery data select a motif-relative peak offset separately for each layer/channel. That offset and its response direction are then frozen before validation is summarized. Genomic backgrounds—not permutations or positions—are the bootstrap units.

This is an observational screen. A motif-associated channel is a candidate representation, not evidence that the channel causally drives BPNet's prediction.
'''),
markdown(r'''
## Runtime and memory notes

Run this notebook in a Sherlock GPU allocation, not on a login node. The implementation reduces every activation to a small motif-centered window immediately and saves aggregate arrays rather than full layer tensors. `SMOKE_TEST=True` is useful for checking the full workflow first.

The notebook uses only packages already used by the project notebooks; it does not install packages at runtime.
'''),
code(r'''
import gc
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
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

print("TensorFlow:", tf.__version__)
print("GPUs:", gpus)
'''),
markdown("## Configuration"),
code(r'''
ROOT = Path("/scratch/users/poojaa/interpretability")
MODEL_PATH = ROOT / "models/oct4_encsr392dga/ENCSR392DGA_split000"
REFERENCE_FASTA = Path("/oak/stanford/groups/akundaje/refs/mm10_no_alt_analysis_set_ENCODE.fasta")
EXPERIMENT0_DIR = ROOT / "results/experiment0_oct4_output_response"
EXPERIMENT0_MANIFEST = EXPERIMENT0_DIR / "experiment0_manifest.json"
BACKGROUND_METADATA = EXPERIMENT0_DIR / "backgrounds_0A.json"
OUTDIR = ROOT / "results/experiment1a_oct4_channels"
OUTDIR.mkdir(parents=True, exist_ok=True)

MOTIF = "ATGCAAAT"
POST_RELU_LAYERS = ["main_conv_0_relu"] + [f"main_add_{i}_relu" for i in range(1, 9)]

# Thirty backgrounds select offsets/candidates; ten never influence those choices.
N_DISCOVERY_BACKGROUNDS = 30
N_VALIDATION_BACKGROUNDS = 10
BATCH_SIZE = 32
OFFSET_SEARCH_HALF_WINDOW = 12
SUMMARY_HALF_WINDOW = 6
N_BOOTSTRAP = 2000
TOP_PER_DIRECTION_PER_LAYER = 10

# Restart controls. Completed pass files are reused unless explicitly overwritten.
OVERWRITE_DISCOVERY = False
OVERWRITE_METRICS = False
SMOKE_TEST = False
if SMOKE_TEST:
    N_DISCOVERY_BACKGROUNDS = 2
    N_VALIDATION_BACKGROUNDS = 1
    N_BOOTSTRAP = 200

for required in [MODEL_PATH, REFERENCE_FASTA, EXPERIMENT0_MANIFEST, BACKGROUND_METADATA]:
    assert required.exists(), required
assert SUMMARY_HALF_WINDOW <= OFFSET_SEARCH_HALF_WINDOW
'''),
markdown(r'''
## Shared Experiment 0 sequence and model helpers

These helpers follow the same paths, exact background intervals, sorted permutation order, insertion semantics, and zero-bias convention as Experiment 0. No backgrounds are resampled.
'''),
code(r'''
DNA_ALPHABET = np.array(list("ACGT"))
BASE_TO_INDEX = {base: i for i, base in enumerate(DNA_ALPHABET)}


def one_hot_encode(sequences):
    """Encode equal-length A/C/G/T strings as float32 [N, L, 4]."""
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
    return sorted({"".join(chars) for chars in permutations(sequence)})


def model_inputs_for_sequences(model, one_hot):
    """Sequence plus neutral zero bias inputs, matching Experiment 0."""
    inputs = [one_hot.astype(np.float32)]
    for model_input in model.inputs[1:]:
        shape = [len(one_hot)] + [int(dim) for dim in model_input.shape[1:]]
        inputs.append(np.zeros(shape, dtype=model_input.dtype.as_numpy_dtype))
    return inputs[0] if len(inputs) == 1 else inputs


def load_exact_backgrounds(metadata_path, fasta_path, expected_length):
    """Fetch the exact intervals saved by Experiment 0A, preserving their order."""
    import pysam

    payload = json.loads(Path(metadata_path).read_text())
    metadata = payload["backgrounds"]
    sequences = []
    fasta = pysam.FastaFile(str(fasta_path))
    try:
        for item in metadata:
            sequence = fasta.fetch(item["chrom"], int(item["start"]), int(item["end"])).upper()
            if len(sequence) != expected_length or set(sequence) - set("ACGT"):
                raise ValueError(f"Invalid saved background interval: {item}")
            sequences.append(sequence)
    finally:
        fasta.close()
    return sequences, metadata
'''),
markdown("## Activation geometry and compact extraction"),
code(r'''
def tensor_length(tensor):
    return int(tensor.shape[1])


def layer_geometry(model, layer_names, input_length):
    """Geometry convention used by the earlier Oct4 activation notebooks."""
    rows = []
    layer_set = {layer.name for layer in model.layers}
    missing = [name for name in layer_names if name not in layer_set]
    if missing:
        raise ValueError(f"Layers absent from model: {missing}")
    for name in layer_names:
        output_length = tensor_length(model.get_layer(name).output)
        receptive_field = input_length - output_length + 1
        rows.append({
            "layer": name,
            "output_length": output_length,
            "n_channels": int(model.get_layer(name).output.shape[-1]),
            "receptive_field": receptive_field,
            "left_offset": (receptive_field - 1) / 2,
        })
    return pd.DataFrame(rows)


def motif_output_coordinate(insert_start, motif_length, receptive_field):
    motif_midpoint = insert_start + (motif_length - 1) / 2
    return motif_midpoint - (receptive_field - 1) / 2


def local_indices(insert_start, motif_length, receptive_field, output_length, half_window):
    """Integer output indices representing offsets [-half_window, +half_window]."""
    center = motif_output_coordinate(insert_start, motif_length, receptive_field)
    center_index = int(round(center))
    indices = np.arange(center_index - half_window, center_index + half_window + 1)
    if indices.min() < 0 or indices.max() >= output_length:
        raise ValueError(
            f"Motif window is outside layer output: center={center:.2f}, length={output_length}"
        )
    return indices.astype(np.int32)


def build_local_activation_model(model, layer_names, geometry_by_layer, insert_start, half_window):
    """Return only small motif-aligned windows, not full intermediate tensors."""
    outputs, indices_by_layer = [], {}
    for name in layer_names:
        info = geometry_by_layer[name]
        indices = local_indices(
            insert_start, len(MOTIF), int(info["receptive_field"]),
            int(info["output_length"]), half_window,
        )
        indices_by_layer[name] = indices
        # The slice is part of the Keras graph, so only the local window is copied to host memory.
        outputs.append(tf.gather(model.get_layer(name).output, indices, axis=1))
    return keras.Model(model.inputs, outputs), indices_by_layer


def predict_local_activations(local_model, full_model, sequences, batch_size=BATCH_SIZE):
    """Predict local windows and concatenate batches as {layer: [N,W,C]}."""
    collected = {name: [] for name in POST_RELU_LAYERS}
    for batch_start in range(0, len(sequences), batch_size):
        batch_sequences = sequences[batch_start:batch_start + batch_size]
        one_hot = one_hot_encode(batch_sequences)
        outputs = local_model(model_inputs_for_sequences(full_model, one_hot), training=False)
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        for name, output in zip(POST_RELU_LAYERS, outputs):
            collected[name].append(np.asarray(output, dtype=np.float32))
    return {name: np.concatenate(parts, axis=0) for name, parts in collected.items()}
'''),
markdown("## Load model and reconstruct the exact Experiment 0A design"),
code(r'''
manifest0 = json.loads(EXPERIMENT0_MANIFEST.read_text())
assert manifest0["motif"] == MOTIF
assert manifest0["bias_inputs"] == "zeros"

model = keras.models.load_model(str(MODEL_PATH), custom_objects={"tf": tf}, compile=False)
input_length = int(model.inputs[0].shape[1])
assert input_length == int(manifest0["input_length"])

geometry = layer_geometry(model, POST_RELU_LAYERS, input_length)
geometry_by_layer = geometry.set_index("layer").to_dict("index")
geometry.to_csv(OUTDIR / "layer_geometry.csv", index=False)

backgrounds, background_metadata = load_exact_backgrounds(
    BACKGROUND_METADATA, REFERENCE_FASTA, input_length
)
all_permutations = unique_permutations(MOTIF)
assert len(all_permutations) == 840
assert Counter(MOTIF) == Counter(all_permutations[0])
oct4_index = all_permutations.index(MOTIF)

positions = np.asarray(manifest0["positions_0A"], dtype=int)
required_backgrounds = N_DISCOVERY_BACKGROUNDS + N_VALIDATION_BACKGROUNDS
if len(backgrounds) < required_backgrounds:
    raise ValueError(f"Experiment 0A saved {len(backgrounds)} backgrounds; need {required_backgrounds}")
backgrounds = backgrounds[:required_backgrounds]
background_metadata = background_metadata[:required_backgrounds]
discovery_ids = np.arange(N_DISCOVERY_BACKGROUNDS)
validation_ids = np.arange(N_DISCOVERY_BACKGROUNDS, required_backgrounds)

if SMOKE_TEST:
    # Use a small composition-matched subset while retaining Oct4.
    selected = np.unique(np.linspace(0, len(all_permutations) - 1, 23, dtype=int)).tolist()
    selected.append(oct4_index)
    all_permutations = sorted({unique_permutations(MOTIF)[i] for i in selected})
    oct4_index = all_permutations.index(MOTIF)
    positions = positions[:1]

print("Model:", model.name)
display(geometry)
print("Conditions:", len(all_permutations), "(Oct4 +", len(all_permutations) - 1, "alternatives)")
print("Positions:", positions.tolist())
print("Discovery background IDs:", discovery_ids.tolist())
print("Validation background IDs:", validation_ids.tolist())
'''),
markdown(r'''
## Pass 1 — select channel offsets on discovery backgrounds only

For each layer/channel, this pass averages the full motif-minus-alternative activation profile over discovery backgrounds and central insertion positions. The frozen offset is the location within ±12 bins having the largest absolute mean difference. Its sign defines whether the candidate is Oct4-activated or Oct4-suppressed.

No held-out background is accessed in this pass.
'''),
code(r'''
DISCOVERY_PROFILE_PATH = OUTDIR / "discovery_mean_difference_profiles.npz"
FROZEN_OFFSETS_PATH = OUTDIR / "frozen_channel_offsets.csv"


def discover_offsets(model, backgrounds, background_ids, conditions, insertion_starts):
    window_width = 2 * OFFSET_SEARCH_HALF_WINDOW + 1
    sums = {
        name: np.zeros((window_width, int(geometry_by_layer[name]["n_channels"])), dtype=np.float64)
        for name in POST_RELU_LAYERS
    }
    n_pairs = 0
    for insert_start in tqdm(insertion_starts, desc="Discovery positions"):
        local_model, _ = build_local_activation_model(
            model, POST_RELU_LAYERS, geometry_by_layer, int(insert_start), OFFSET_SEARCH_HALF_WINDOW
        )
        for background_id in tqdm(background_ids, desc=f"backgrounds @ {insert_start}", leave=False):
            sequences = [
                insert_at_start(backgrounds[int(background_id)], condition, int(insert_start))
                for condition in conditions
            ]
            activations = predict_local_activations(local_model, model, sequences)
            for name, values in activations.items():
                control_mask = np.arange(len(conditions)) != oct4_index
                sums[name] += values[oct4_index] - values[control_mask].mean(axis=0)
            n_pairs += 1
            del activations, sequences
        del local_model
        gc.collect()

    means = {name: (values / n_pairs).astype(np.float32) for name, values in sums.items()}
    np.savez_compressed(
        DISCOVERY_PROFILE_PATH,
        offsets=np.arange(-OFFSET_SEARCH_HALF_WINDOW, OFFSET_SEARCH_HALF_WINDOW + 1),
        n_background_position_pairs=np.asarray(n_pairs),
        **{f"mean_delta__{name}": value for name, value in means.items()},
    )
    return means


if DISCOVERY_PROFILE_PATH.exists() and not OVERWRITE_DISCOVERY:
    saved_discovery = np.load(DISCOVERY_PROFILE_PATH)
    discovery_profiles = {
        name: saved_discovery[f"mean_delta__{name}"] for name in POST_RELU_LAYERS
    }
    print("Reused", DISCOVERY_PROFILE_PATH)
else:
    discovery_profiles = discover_offsets(
        model, backgrounds, discovery_ids, all_permutations, positions
    )

offset_axis = np.arange(-OFFSET_SEARCH_HALF_WINDOW, OFFSET_SEARCH_HALF_WINDOW + 1)
offset_rows = []
for name in POST_RELU_LAYERS:
    profile = discovery_profiles[name]
    best_indices = np.argmax(np.abs(profile), axis=0)
    for channel, offset_index in enumerate(best_indices):
        discovery_delta = float(profile[offset_index, channel])
        offset_rows.append({
            "layer": name,
            "channel": channel,
            "selected_offset": int(offset_axis[offset_index]),
            "discovery_profile_delta_at_offset": discovery_delta,
            "frozen_direction": 1 if discovery_delta >= 0 else -1,
        })

frozen_offsets = pd.DataFrame(offset_rows)
frozen_offsets.to_csv(FROZEN_OFFSETS_PATH, index=False)
display(frozen_offsets.head())
'''),
markdown(r'''
## Pass 2 — compute frozen summaries for discovery and validation

Four activation summaries are calculated:

1. `selected_offset`: activation at the discovery-selected, channel-specific offset (primary screen);
2. `center_mean`: mean of the two output bins flanking the exact motif midpoint;
3. `local_max`: maximum activation in the predefined ±6-bin window;
4. `integrated`: sum of activation in that same window.

For every background/position/channel, the saved compact arrays contain the paired difference, Oct4's percentile among all conditions, and a matched AUROC. Matched AUROC is the probability that Oct4 beats a randomly chosen alternative in the frozen discovery direction; it respects the paired background/position design.
'''),
code(r'''
METRICS_PATH = OUTDIR / "paired_channel_metrics.npz"
SUMMARY_NAMES = ["selected_offset", "center_mean", "local_max", "integrated"]


def summarize_local(values, selected_offsets):
    """Return four [condition, channel] summaries from [condition, window, channel]."""
    n_conditions, width, n_channels = values.shape
    center = OFFSET_SEARCH_HALF_WINDOW
    local_slice = slice(
        center - SUMMARY_HALF_WINDOW,
        center + SUMMARY_HALF_WINDOW + 1,
    )
    channel_indices = np.arange(n_channels)
    selected_indices = selected_offsets + center
    return {
        "selected_offset": values[:, selected_indices, channel_indices],
        "center_mean": values[:, [center, center + 1], :].mean(axis=1),
        "local_max": values[:, local_slice, :].max(axis=1),
        "integrated": values[:, local_slice, :].sum(axis=1),
    }


def allocate_metric_arrays(n_backgrounds, n_positions):
    arrays = {}
    for name in POST_RELU_LAYERS:
        n_channels = int(geometry_by_layer[name]["n_channels"])
        for summary_name in SUMMARY_NAMES:
            for statistic in ["paired_delta", "percentile", "matched_auroc"]:
                arrays[(statistic, summary_name, name)] = np.full(
                    (n_backgrounds, n_positions, n_channels), np.nan, dtype=np.float32
                )
    return arrays


def measure_frozen_summaries(model, backgrounds, conditions, insertion_starts, frozen_offsets):
    arrays = allocate_metric_arrays(len(backgrounds), len(insertion_starts))
    moments = {}
    control_mask = np.arange(len(conditions)) != oct4_index

    offsets_by_layer = {
        name: frozen_offsets.loc[frozen_offsets.layer == name]
        .sort_values("channel").selected_offset.to_numpy(dtype=int)
        for name in POST_RELU_LAYERS
    }
    direction_by_layer = {
        name: frozen_offsets.loc[frozen_offsets.layer == name]
        .sort_values("channel").frozen_direction.to_numpy(dtype=np.float64)
        for name in POST_RELU_LAYERS
    }

    for position_index, insert_start in enumerate(tqdm(insertion_starts, desc="Metric positions")):
        local_model, _ = build_local_activation_model(
            model, POST_RELU_LAYERS, geometry_by_layer, int(insert_start), OFFSET_SEARCH_HALF_WINDOW
        )
        for background_index, background in enumerate(
            tqdm(backgrounds, desc=f"backgrounds @ {insert_start}", leave=False)
        ):
            sequences = [insert_at_start(background, condition, int(insert_start)) for condition in conditions]
            activations = predict_local_activations(local_model, model, sequences)
            for name, values in activations.items():
                summaries = summarize_local(values, offsets_by_layer[name])
                frozen_direction = direction_by_layer[name]
                for summary_name, summary_values in summaries.items():
                    motif_values = summary_values[oct4_index]
                    control_values = summary_values[control_mask]
                    arrays[("paired_delta", summary_name, name)][background_index, position_index] = (
                        motif_values - control_values.mean(axis=0)
                    )
                    arrays[("percentile", summary_name, name)][background_index, position_index] = 100 * (
                        (summary_values < motif_values).sum(axis=0)
                        + 0.5 * (summary_values == motif_values).sum(axis=0)
                    ) / len(summary_values)

                    directed_motif = motif_values * frozen_direction
                    directed_controls = control_values * frozen_direction
                    arrays[("matched_auroc", summary_name, name)][background_index, position_index] = (
                        (directed_controls < directed_motif).sum(axis=0)
                        + 0.5 * (directed_controls == directed_motif).sum(axis=0)
                    ) / len(directed_controls)

                    split_name = (
                        "discovery" if background_index < N_DISCOVERY_BACKGROUNDS else "validation"
                    )
                    key = (split_name, summary_name, name)
                    if key not in moments:
                        n_channels = summary_values.shape[1]
                        moments[key] = {
                            "motif_n": 0,
                            "motif_sum": np.zeros(n_channels, dtype=np.float64),
                            "motif_sumsq": np.zeros(n_channels, dtype=np.float64),
                            "control_n": 0,
                            "control_sum": np.zeros(n_channels, dtype=np.float64),
                            "control_sumsq": np.zeros(n_channels, dtype=np.float64),
                        }
                    item = moments[key]
                    item["motif_n"] += 1
                    item["motif_sum"] += motif_values
                    item["motif_sumsq"] += np.square(motif_values)
                    item["control_n"] += len(control_values)
                    item["control_sum"] += control_values.sum(axis=0)
                    item["control_sumsq"] += np.square(control_values).sum(axis=0)
            del activations, sequences
        del local_model
        gc.collect()
    return arrays, moments


if METRICS_PATH.exists() and not OVERWRITE_METRICS:
    saved_metrics = np.load(METRICS_PATH)
    metric_arrays = {
        tuple(key.split("__", 2)): saved_metrics[key]
        for key in saved_metrics.files
        if key.count("__") == 2
    }
    moment_payload = json.loads((OUTDIR / "activation_moments.json").read_text())
    moments = {}
    for key, item in moment_payload.items():
        split_name, summary_name, name = key.split("__", 2)
        moments[(split_name, summary_name, name)] = {
            field: (np.asarray(value) if isinstance(value, list) else value)
            for field, value in item.items()
        }
    print("Reused", METRICS_PATH)
else:
    metric_arrays, moments = measure_frozen_summaries(
        model, backgrounds, all_permutations, positions, frozen_offsets
    )
    np.savez_compressed(
        METRICS_PATH,
        **{"__".join(key): value for key, value in metric_arrays.items()},
    )
    serializable_moments = {
        "__".join(key): {
            field: (value.tolist() if isinstance(value, np.ndarray) else value)
            for field, value in item.items()
        }
        for key, item in moments.items()
    }
    (OUTDIR / "activation_moments.json").write_text(json.dumps(serializable_moments))

print("Compact metric arrays:", METRICS_PATH)
'''),
markdown("## Statistical summaries and background-level confidence intervals"),
code(r'''
def point_biserial_from_moments(item):
    """Point-biserial correlation from motif/control counts and moments."""
    n1, n0 = item["motif_n"], item["control_n"]
    sum1, sum0 = item["motif_sum"], item["control_sum"]
    sumsq = item["motif_sumsq"] + item["control_sumsq"]
    total_n = n1 + n0
    overall_mean = (sum1 + sum0) / total_n
    variance = np.maximum(sumsq / total_n - np.square(overall_mean), 0)
    sd = np.sqrt(variance)
    difference = sum1 / n1 - sum0 / n0
    scale = np.sqrt(n1 * n0) / total_n
    return np.divide(difference * scale, sd, out=np.full_like(sd, np.nan), where=sd > 0)


def bootstrap_background_ci(background_values, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    """Bootstrap background rows after averaging repeated insertion positions."""
    values = np.asarray(background_values)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    return np.nanquantile(np.nanmean(values[indices], axis=1), [0.025, 0.975], axis=0)


def summarize_split(split_name, background_ids):
    rows = []
    for layer_index, name in enumerate(POST_RELU_LAYERS):
        offset_table = frozen_offsets.loc[frozen_offsets.layer == name].sort_values("channel")
        frozen_direction = offset_table.frozen_direction.to_numpy()
        selected_offsets = offset_table.selected_offset.to_numpy()
        for summary_name in SUMMARY_NAMES:
            delta = metric_arrays[("paired_delta", summary_name, name)][background_ids]
            percentile = metric_arrays[("percentile", summary_name, name)][background_ids]
            matched_auroc = metric_arrays[("matched_auroc", summary_name, name)][background_ids]
            background_delta = np.nanmean(delta, axis=1)
            ci = bootstrap_background_ci(
                background_delta, seed=SEED + 100 * layer_index + 7 * SUMMARY_NAMES.index(summary_name)
            )
            point_biserial = point_biserial_from_moments(
                moments[(split_name, summary_name, name)]
            )

            for channel in range(delta.shape[-1]):
                direction = int(frozen_direction[channel])
                rows.append({
                    "split": split_name,
                    "layer": name,
                    "channel": channel,
                    "summary": summary_name,
                    "selected_offset": int(selected_offsets[channel]),
                    "frozen_direction": direction,
                    "mean_paired_delta": float(np.nanmean(background_delta[:, channel])),
                    "delta_ci_low": float(ci[0, channel]),
                    "delta_ci_high": float(ci[1, channel]),
                    "fraction_backgrounds_in_frozen_direction": float(
                        np.nanmean(background_delta[:, channel] * direction > 0)
                    ),
                    "mean_oct4_percentile": float(np.nanmean(percentile[:, :, channel])),
                    "mean_matched_auroc": float(np.nanmean(matched_auroc[:, :, channel])),
                    # This pooled descriptive statistic is reported, but not used as an independent-replicate test.
                    "point_biserial_all_observations": float(point_biserial[channel]),
                    "n_backgrounds": len(background_ids),
                    "n_positions": delta.shape[1],
                })
    return pd.DataFrame(rows)


discovery_stats = summarize_split("discovery", discovery_ids)
validation_stats = summarize_split("validation", validation_ids)
all_stats = pd.concat([discovery_stats, validation_stats], ignore_index=True)
all_stats.to_csv(OUTDIR / "channel_statistics_all_summaries.csv", index=False)

primary = (
    discovery_stats.query("summary == 'selected_offset'")
    .drop(columns=["split"])
    .merge(
        validation_stats.query("summary == 'selected_offset'").drop(
            columns=["split", "selected_offset", "frozen_direction"]
        ),
        on=["layer", "channel", "summary"],
        suffixes=("_discovery", "_validation"),
        validate="one_to_one",
    )
)

# Candidate ordering is determined only by discovery performance. Positive and negative
# candidates are retained separately within each layer.
primary["discovery_directional_effect"] = (
    primary.mean_paired_delta_discovery * primary.frozen_direction
)
primary["validated_same_direction"] = (
    primary.mean_paired_delta_validation * primary.frozen_direction > 0
)
primary["discovery_rank"] = primary.groupby(["layer", "frozen_direction"])[
    "mean_matched_auroc_discovery"
].rank(method="first", ascending=False)
primary["is_candidate"] = primary.discovery_rank <= TOP_PER_DIRECTION_PER_LAYER
primary = primary.sort_values(
    ["is_candidate", "mean_matched_auroc_discovery", "discovery_directional_effect"],
    ascending=[False, False, False],
)
primary.to_csv(OUTDIR / "ranked_channel_candidates.csv", index=False)

print("Top discovery-selected candidates with held-out validation:")
display(primary.loc[primary.is_candidate].head(40))
'''),
markdown("## Diagnostic figures"),
code(r'''
layer_order = {name: index for index, name in enumerate(POST_RELU_LAYERS)}
plot_table = primary.sort_values(["layer", "channel"], key=lambda col: col.map(layer_order) if col.name == "layer" else col)

fig, axes = plt.subplots(3, 3, figsize=(16, 13), sharex=True, sharey=True)
for ax, name in zip(axes.flat, POST_RELU_LAYERS):
    layer_data = primary[primary.layer == name]
    colors = np.where(layer_data.frozen_direction > 0, "#d62728", "#1f77b4")
    ax.scatter(
        layer_data.mean_matched_auroc_discovery,
        layer_data.mean_matched_auroc_validation,
        c=colors, s=24, alpha=0.75,
    )
    candidates = layer_data[layer_data.is_candidate]
    for row in candidates.itertuples():
        ax.annotate(str(row.channel), (row.mean_matched_auroc_discovery, row.mean_matched_auroc_validation),
                    xytext=(2, 2), textcoords="offset points", fontsize=7)
    ax.axhline(0.5, color="0.6", lw=0.8)
    ax.axvline(0.5, color="0.6", lw=0.8)
    ax.plot([0, 1], [0, 1], color="0.8", lw=0.8)
    ax.set_title(name)
    ax.set_xlabel("Discovery matched AUROC")
    ax.set_ylabel("Held-out matched AUROC")
fig.suptitle("Oct4-selective channels: discovery versus held-out validation", y=1.01)
fig.tight_layout()
fig.savefig(OUTDIR / "fig_discovery_vs_validation_auroc.png", dpi=200, bbox_inches="tight")
plt.show()

candidate_table = primary[primary.is_candidate].copy()
candidate_table["label"] = candidate_table.layer + ":" + candidate_table.channel.astype(str)
candidate_table = candidate_table.nlargest(min(40, len(candidate_table)), "mean_matched_auroc_discovery")

fig, ax = plt.subplots(figsize=(10, max(5, 0.25 * len(candidate_table))))
y = np.arange(len(candidate_table))
ax.scatter(candidate_table.mean_paired_delta_discovery, y, label="discovery", color="#4c78a8")
ax.scatter(candidate_table.mean_paired_delta_validation, y, label="held-out validation", color="#f58518")
for index, row in enumerate(candidate_table.itertuples()):
    ax.plot([row.mean_paired_delta_discovery, row.mean_paired_delta_validation], [index, index],
            color="0.75", lw=1)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels(candidate_table.label)
ax.invert_yaxis()
ax.set_xlabel("Mean paired activation difference (Oct4 − mean alternative)")
ax.set_title("Discovery-selected candidates and held-out effects")
ax.legend()
fig.tight_layout()
fig.savefig(OUTDIR / "fig_candidate_effect_validation.png", dpi=200)
plt.show()
'''),
markdown("## Inspect discovery profiles for top candidates"),
code(r'''
top_candidates = primary[primary.is_candidate].head(12)
fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
for ax, row in zip(axes.flat, top_candidates.itertuples()):
    profile = discovery_profiles[row.layer][:, row.channel]
    ax.plot(offset_axis, profile, color="#4c78a8")
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(row.selected_offset, color="#d62728", ls="--", lw=1)
    ax.set_title(f"{row.layer}:{row.channel}")
    ax.set_xlabel("Activation bin relative to motif center")
    ax.set_ylabel("Oct4 − alternatives")
for ax in axes.flat[len(top_candidates):]:
    ax.axis("off")
fig.suptitle("Discovery-set motif-aligned response profiles", y=1.01)
fig.tight_layout()
fig.savefig(OUTDIR / "fig_top_candidate_discovery_profiles.png", dpi=200, bbox_inches="tight")
plt.show()
'''),
markdown("## Reproducibility manifest and interpretation checklist"),
code(r'''
manifest1 = {
    "experiment": "1A",
    "seed": SEED,
    "model_path": str(MODEL_PATH),
    "experiment0_manifest": str(EXPERIMENT0_MANIFEST),
    "experiment0_background_metadata": str(BACKGROUND_METADATA),
    "motif": MOTIF,
    "layers": POST_RELU_LAYERS,
    "bias_inputs": "zeros",
    "n_conditions": len(all_permutations),
    "n_alternative_permutations": len(all_permutations) - 1,
    "positions": positions.tolist(),
    "discovery_background_ids": discovery_ids.tolist(),
    "validation_background_ids": validation_ids.tolist(),
    "offset_search_half_window": OFFSET_SEARCH_HALF_WINDOW,
    "summary_half_window": SUMMARY_HALF_WINDOW,
    "primary_summary": "activation at discovery-selected per-channel offset",
    "candidate_selection": "top directional matched AUROC within layer and frozen direction, discovery only",
    "bootstrap_unit": "genomic background after averaging insertion positions",
    "n_bootstrap": N_BOOTSTRAP,
    "smoke_test": SMOKE_TEST,
}
(OUTDIR / "experiment1a_manifest.json").write_text(json.dumps(manifest1, indent=2))
print(json.dumps(manifest1, indent=2))
print("\nOutputs written to", OUTDIR)
'''),
markdown(r'''
### How to read the outputs

- Start with `ranked_channel_candidates.csv`. Candidate ordering is based only on discovery matched AUROC; validation columns show whether the effect survives in unseen genomic contexts.
- A matched AUROC near 1 means Oct4 reliably produces a more extreme response than alternatives in the discovery-defined direction. Values near 0.5 indicate weak separation.
- Positive and negative channels are both retained. `frozen_direction = -1` denotes an Oct4-suppressed channel.
- Require more than a high AUROC: inspect the background bootstrap CI, the fraction of backgrounds responding in the frozen direction, the held-out effect, and the motif-aligned response profile.
- `channel_statistics_all_summaries.csv` lets you compare the discovery-selected offset with the predefined center, local-maximum, and integrated summaries.
- Oct4 percentile is computed within each matched background/position among all evaluated composition-matched sequences, then averaged. Permutations are never treated as independent biological replicates.
- These associations nominate channels for later sequence-preference and causal-ablation experiments; they do not establish necessity or sufficiency.
'''),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output = Path("experiment1a_oct4_channel_discovery.ipynb")
output.write_text(json.dumps(notebook, indent=1))
print(output.resolve())
