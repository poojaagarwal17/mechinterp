#!/usr/bin/env python3
"""Plot actual aligned first-layer filter weights for selected OCT4 channels."""
import argparse
import gc
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from tensorflow import keras
from correlate_oct4_first_layer_filters import (
    BASES, BASE_TO_INDEX, DEFAULT_MOTIF, DEFAULT_NEW_CHANNELS,
    DEFAULT_OLD_CHANNELS, best_contiguous_scan, extract_kernel,
    reverse_complement,
)

def best_alignment(weights, motif):
    rows = []
    for orientation, sequence in (
        ("forward", motif),
        ("reverse_complement", reverse_complement(motif)),
    ):
        rows.append({"orientation": orientation, "sequence": sequence,
                     **best_contiguous_scan(weights, sequence)})
    return max(rows, key=lambda row: row["centered_cosine"])

def plot_model(model_name, layer_name, kernel, channels, motif, out):
    aligned, table_rows = [], []
    for channel in channels:
        match = best_alignment(kernel[:, :, channel], motif)
        offset = int(match["best_offset"])
        sequence = match["sequence"]
        matrix = kernel[offset:offset + len(sequence), :, channel].T
        aligned.append((channel, match, matrix))
        for base_index, base in enumerate(BASES):
            for position in range(len(sequence)):
                table_rows.append({
                    "model": model_name, "layer": layer_name, "channel": channel,
                    "orientation": match["orientation"], "oriented_motif": sequence,
                    "filter_offset": offset, "motif_position_1based": position + 1,
                    "base": base, "raw_filter_weight": matrix[base_index, position],
                    "is_aligned_motif_base": base == sequence[position],
                })
    stem = model_name.lower().replace(" ", "_") + "_aligned_raw_filter_weights"
    pd.DataFrame(table_rows).to_csv(out / f"{stem}.csv", index=False)
    limit = max(float(np.max(np.abs(matrix))) for _, _, matrix in aligned)
    cmap = LinearSegmentedColormap.from_list(
        "blue_black_orange",
        ["#2166AC", "#67A9CF", "#000000", "#EF8A62", "#B2182B"],
    )
    fig, axes = plt.subplots(
        len(aligned), 1, figsize=(13, 2.8 * len(aligned)), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    image = None
    for ax, (channel, match, matrix) in zip(axes, aligned):
        sequence = match["sequence"]
        image = ax.imshow(
            matrix, aspect="auto", interpolation="nearest",
            cmap=cmap, vmin=-limit, vmax=limit
        )
        for base_index, base in enumerate(BASES):
            for position in range(len(sequence)):
                ax.text(position, base_index, f"{matrix[base_index, position]:.3f}",
                        ha="center", va="center", color="white", fontsize=9)
        for position, base in enumerate(sequence):
            ax.add_patch(Rectangle(
                (position - 0.5, BASE_TO_INDEX[base] - 0.5), 1, 1,
                fill=False, edgecolor="white", linewidth=3.2
            ))
        ax.set_xticks(range(len(sequence)),
                      [f"{i + 1}\n{base}" for i, base in enumerate(sequence)])
        ax.set_yticks(range(4), list(BASES))
        ax.tick_params(colors="white")
        ax.set_ylabel("base", color="white")
        ax.set_title(
            f"{layer_name} channel {channel} | {match['orientation']}: {sequence} | "
            f"offset {match['best_offset']} | cosine {match['centered_cosine']:.3f}",
            color="white", fontsize=12, weight="bold"
        )
        ax.set_facecolor("black")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_color("white")
    axes[-1].set_xlabel("aligned OCT4 position and base", color="white")
    colorbar = fig.colorbar(image, ax=axes, pad=0.015, shrink=0.75)
    colorbar.set_label("raw convolutional-filter weight", color="white")
    colorbar.ax.tick_params(colors="white")
    colorbar.outline.set_edgecolor("white")
    fig.patch.set_alpha(0)
    fig.savefig(out / f"{stem}.png", dpi=400, bbox_inches="tight", transparent=True)
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-model", type=Path, default=Path("bpnet.model.h5"))
    parser.add_argument("--new-model", type=Path,
                        default=Path("models/oct4_encsr392dga/ENCSR392DGA_split000"))
    parser.add_argument("--out", type=Path,
                        default=Path("results/oct4_selected_filter_correlations"))
    parser.add_argument("--motif", default=DEFAULT_MOTIF)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for model_name, path, layer, channels in (
        ("old BPNet", args.old_model, "conv1d_1", DEFAULT_OLD_CHANNELS),
        ("new BPNet", args.new_model, "main_conv_0", DEFAULT_NEW_CHANNELS),
    ):
        kernel = extract_kernel(path, layer)
        plot_model(model_name, layer, kernel, channels, args.motif.upper(), args.out)
        del kernel
        keras.backend.clear_session()
        gc.collect()
    print(f"Wrote aligned raw-weight figures to {args.out}")

if __name__ == "__main__":
    main()
