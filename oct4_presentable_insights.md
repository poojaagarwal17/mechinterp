# OCT4 representations in BPNet: presentation-ready synthesis

## Executive story

BPNet detects OCT4 sequence features in the first convolution, but it does not preserve a single, unique “OCT4 neuron” throughout the network. In the newer single-task model, early filters 1, 8, 13, 18, 57, and 63 are reproducibly OCT4-associated; several directly resemble the complete `ATGCAAAT` motif. Residual processing then redistributes and amplifies the signal, with channel 46 becoming especially prominent across middle residual blocks. The motif-aligned response remains recognizable across all 65 tested insertion positions, although later layers are more sensitive to local sequence context. Ablating the strongest channels reduces OCT4 output selectivity, but substantial residual signal often remains: the code is causal and distributed rather than localized to one indispensable channel.

## Important language correction

Most analyses here measure **condition contrasts**, not correlation:

- OCT4 specificity: activation(OCT4) − mean activation(composition-matched permutations)
- generic replacement response: mean activation(permutations) − activation(unmodified background)
- total OCT4 insertion response: activation(OCT4) − activation(unmodified background)

Use “OCT4-associated,” “selective response,” or “activation contrast” in the presentation. Reserve “correlation” for the explicit filter-weight/PWM analysis and profile-shape comparisons.

## 1. Which layers and channels distinguish OCT4, controls, and background?

### New BPNet: strongest evidence

The exhaustive, held-out analysis provides the cleanest answer. It used 40 genomic backgrounds split into 30 discovery and 10 validation backgrounds, five central insertion positions, and all 839 composition-matched permutations of `ATGCAAAT`.

Early validated OCT4-associated channels include:

| tensor | notable channels | interpretation |
|---|---:|---|
| `main_conv_0` | 1, 8, 13, 57, 63 | signed first-layer DNA-filter responses; highly localized |
| `main_conv_0_relu` | 1, 13, 18, 40, 57 | the subset retained or revealed after thresholding |
| `main_add_1` | 46 (strongest selected-offset candidate), plus 1, 8, 13, 63 in the all-position screen | early residual integration |
| middle residual blocks | channel 46 repeatedly prominent; e.g. `main_add_2:46` and `main_add_4:46` | signal consolidation/amplification, not necessarily a new DNA detector |
| late blocks | multiple channels, including 6, 11, 28, 33, 35, 43, 55 | broader distributed/context-dependent representation |

Examples from the frozen-offset discovery/validation screen:

- `main_add_1:46`: validation matched AUROC 0.984; mean OCT4−control effect 0.508; OCT4−background 0.723; controls−background 0.215.
- `main_add_4:52`: validation matched AUROC 0.961; OCT4−control effect 0.671; OCT4−background 0.714; controls−background 0.043.
- `main_add_4:7`: validation matched AUROC 0.975; OCT4−control effect 0.526; OCT4−background 0.650; controls−background 0.125.
- `main_dil_conv_7:14`: validation matched AUROC 0.954; OCT4−control effect 0.992; OCT4−background 0.946, while controls−background was −0.046.

These examples separate two phenomena:

- A channel such as `main_add_1:46` responds to generic sequence replacement and has an additional, larger OCT4-specific component.
- A channel such as `main_dil_conv_7:14` is dominated by OCT4 specificity rather than a generic replacement effect.

The complete-profile analysis should be the main figure because it avoids selecting a convenient motif-centered activation bin. The frozen-offset table is useful for compact numerical examples.

### Old versus new BPNet

The architectures and training objectives differ: old BPNet is a joint four-task model with a 1,000-bp input; new BPNet uses independent single-task models with a 2,114-bp input. Raw activation magnitudes and literal layer indices are therefore not comparable. Compare relative depth, standardized contrasts, and ablation fractions.

The existing matched scan shows different organizational patterns:

- **Old model:** OCT4 contrast is already strong in `conv1d_1:17` (motif−scramble delta 0.177; background-standardized z 4.64) and the same channel remains the largest residual-add contrast through `add_8` (approximately 0.25). This looks like persistent reuse of an early channel identity.
- **New model:** the largest raw contrast is not concentrated in the first convolution. It shifts into the residual trunk, particularly channel 46: `main_add_2:46` 0.244, `main_add_3:46` 0.517, `main_add_4:46` 0.805, `main_add_5:46` 1.181, `main_add_6:46` 1.549, and `main_add_7:46` 1.761. This looks like progressive integration/amplification.
- In the scale-corrected comparison, the strongest OCT4 layer occurs earlier in old BPNet (relative depth 0.167; ratio of means 0.620) than in new BPNet (relative depth 0.688; ratio of means 0.900).

This comparison is suggestive, not a controlled architecture experiment. The detailed exhaustive-permutation, discovery/validation analysis currently exists for the new model only. The old/new scan largely uses the original scramble design, although 10-scramble robustness outputs are available.

Recommended claim: **old BPNet appears to preserve a strong early OCT4-associated channel, whereas new BPNet builds a stronger distributed OCT4 contrast deeper in the residual trunk.**

## 2. How does insertion position affect the important channels?

The revised positional experiment evaluates 130 discovery-selected layer/channel candidates at 65 insertion positions from −400 to +400 bp on 100 genomic backgrounds. Candidate identities and spatial templates were frozen before this experiment.

Main result:

- All 130 candidates pass the notebook's implemented projection, shape, control-separation, and position-variability thresholds.
- Median frozen-template cosine similarity is 0.781 across candidates; the median empirical control percentile is 0.995.
- The strongest shape preservation occurs in the first convolution: `main_conv_0:1`, `:63`, and `:8` have mean cosine similarities of approximately 0.991, 0.989, and 0.987.
- First-layer pre-ReLU filters are effectively translation-equivariant in this interior-position sweep: selected filters have zero measured projection variability and zero mean absolute peak displacement.
- Position dependence grows later. The highest projection coefficients of variation are about 0.08–0.09 in late convolution/add/ReLU candidates such as `main_add_7_relu:55`, `main_dil_conv_8:35`, and `main_add_8:33`. Their response remains OCT4-like, but its amplitude depends more on the local genomic context.

Recommended claim: **position changes the strength of later OCT4 representations more than their identity; early filters track the motif almost perfectly, while deeper channels preserve the motif-aligned pattern with increasing context-dependent gain and spatial spread.**

Caveat: all candidates passing all thresholds means the thresholds are not useful for discriminating winners in this dataset. Present continuous quantities—projection CV, cosine similarity, and peak displacement—rather than the binary pass/fail label.

## 3. Which convolutional filters match OCT4 or parts of OCT4?

Only `main_conv_0` can be directly compared with a DNA PWM because deeper convolutions operate on hidden channels. The filter analysis searches both strands, every alignment in the 21-bp filter, and all contiguous/gapped subsets of OCT4. Each score is calibrated against all 839 composition-matched permutations searched in exactly the same way.

| filter | selected by activation screen | full-motif correlation | empirical percentile | interpretation |
|---:|---|---:|---:|---|
| 1 | pre- and post-ReLU | 0.751 | 100.0 | strongest complete-motif evidence |
| 63 | pre-ReLU | 0.752 | 100.0 | strongest complete-motif evidence |
| 18 | post-ReLU | 0.642 | 99.64 | convincing full-motif match |
| 57 | pre- and post-ReLU | 0.525 | 98.93 | weaker correlation but unusually OCT4-like versus permutations |
| 8 | pre-ReLU | 0.600 | 98.33 | convincing full-motif match |
| 13 | pre- and post-ReLU | 0.641 | 96.66 | moderate full-motif evidence |
| 40 | post-ReLU | 0.413 | 59.95 | activation-associated, but little sequence-weight evidence for complete OCT4 |

The flexible fragment search often finds very high raw correlations to short patterns, but these are usually not exceptional after correcting with the composition-matched empirical null. Examples include `AT`, `AA`, `AAT`, and spaced two-base patterns. These should be framed as possible low-level features, not independent proof of OCT4 recognition.

Recommended claim: **filters 1 and 63 are the clearest complete OCT4-like first-layer filters; filters 8, 13, 18, and 57 provide additional full-motif evidence, whereas filter 40 is likely an indirect or context-dependent responder.**

## 4. Does OCT4 output survive channel ablation?

Yes, but the answer depends strongly on depth and model.

### Old BPNet

Baseline OCT4 motif−scramble output selectivity is 0.237.

- Ablating the top five `conv1d_1` channels reduces it to −0.004: approximately 0% remains.
- Ablating top-five `add_1` or `add_2` channels similarly removes nearly all selectivity.
- Ablating `add_3` leaves 0.121, or 51%.
- Ablating top-five channels from `add_4` onward usually leaves more than 92%.

Interpretation: the early old-model representation is highly necessary under this intervention; later top-five sets are not individually sufficient to capture the distributed signal.

### New BPNet

Baseline OCT4 motif−scramble output selectivity is 0.183.

- `main_conv_0` top-five ablation leaves 0.144, or 79%.
- `main_add_1` leaves 0.093, or 51%.
- `main_add_2` has the strongest effect: 0.025 remains, or 14%.
- `main_add_3` and `main_add_4` leave 35% and 40%.
- `main_add_5` through `main_add_8` leave approximately 69%, 61%, 78%, and 92%.

Interpretation: the newer model's causal bottleneck is not the first DNA convolution. It emerges after early residual integration, especially around `main_add_2`, and becomes distributed again at later depths.

Recommended claim: **OCT4 signal survives most five-channel ablations, but early/middle residual states are causally important. Old BPNet is much more dependent on its earliest selected channels; new BPNet is most vulnerable after the second residual addition.**

Do not say that a particular channel is individually necessary: these interventions ablate a selected set of five channels. Single-channel and matched random-channel ablations would be needed for that claim.

## Suggested presentation sequence

1. **Question and contrasts.** Diagram OCT4, composition-matched controls, and unmodified genomic background. Define the three contrasts above.
2. **Where OCT4 information appears.** Use the new model complete-profile heatmap and highlight early filters plus channel 46's residual trajectory.
3. **Old versus new architecture.** Show `results/comparison_old_vs_new/depth_trend_comparison.png`; emphasize relative depth and training-objective caveats.
4. **Position robustness.** Show `results/experiment1c_oct4_positional_robustness_revised/position_curves_template_projection_ci.png` and `profile_similarity_heatmap.png`.
5. **DNA features in filters.** Show `results/experiment1b_filter_fragment_spacing/experiment1a_candidate_filter_patterns.png`; emphasize filters 1 and 63.
6. **Causal test.** Show old/new layerwise ablation curves side by side. Lead with the distinct bottlenecks: old first layer versus new `main_add_2`.
7. **Mechanistic model.** Early sequence detectors → residual integration/amplification → distributed context-sensitive code → OCT4 output.
8. **Limits and next experiment.** Single-channel ablations, matched random-channel controls, exhaustive-permutation old-model rerun, and multiple model seeds.

## Best existing figures

- Activation association: `results/experiment1a_all_positions/top_channel_complete_profiles_validation.png`
- Discovery/validation replication: `results/experiment1a_all_positions/discovery_validation_replication.png`
- Old/new depth: `results/comparison_old_vs_new/depth_trend_comparison.png`
- Old/new ablation: `results/comparison_old_vs_new/ablation_depth_comparison.png` (use cautiously; direct OCT4 tables above are more transparent)
- Position response: `results/experiment1c_oct4_positional_robustness_revised/position_curves_template_projection_ci.png`
- Position shape: `results/experiment1c_oct4_positional_robustness_revised/profile_similarity_heatmap.png`
- Filter identity: `results/experiment1b_filter_fragment_spacing/experiment1a_candidate_filter_patterns.png`
- Direct causal tables: `results/bpnet_motif_scan/layerwise_ablation.csv` and `results/bpnet_motif_scan_newmodel/layerwise_ablation.csv`

## Bottom line

The strongest defensible conclusion is not “we found the OCT4 channel.” It is: **BPNet begins with several OCT4-like DNA filters, integrates those features into a stronger residual representation, preserves that representation across motif positions with context-dependent modulation, and uses a distributed subset of channels to generate OCT4 output. The old and new models implement this computation differently: old BPNet relies heavily on an early persistent channel family, whereas new BPNet develops its strongest causal bottleneck after early residual integration.**
