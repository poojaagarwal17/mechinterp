# FINDINGS — BPNet mechanistic interpretability

One entry per finding. Entries are never deleted, only marked `superseded`.
Status values: `supported` | `negative` | `inconclusive` | `pending run` | `superseded`.
`pending run` = the analysis exists and may have outputs, but I have not yet read the
executed cells/figures, so the numbers are not yet quoted as established.

Conventions (see CLAUDE.md): one-hot `ACGT`; input 2114 bp (old OCT4 model = 1000 bp);
profile output = 1000 bp × 2 strands + scalar logcounts. Each entry states which head
(profile/counts) and the reverse-complement handling used. Models:
- **MYC** single-task, ENCODE `ENCSR000DLZ` fold_0, GRCh38 (motif `CACGTG`).
- **new OCT4** single-task, `ENCSR392DGA` split000, mm10 (motif `ATGCAAAT`).
- **old OCT4** = legacy OSKN multitask `bpnet.model.h5`, 1000-bp input.

Incomplete follow-ups flagged below (`pending run` / `caveats`) are tracked in `TODO.md`.

---

## Old OCT4 model (legacy OSKN multitask `bpnet.model.h5`)

_Includes the old-vs-new OCT4 comparisons (F-007/008/009) and the cross-cutting OCT4 methods (F-012 metric-vs-causal, F-013 tier-2), which anchor the old-model circuit work._

### F-007 — The old multitask model concentrates OCT4 detection in two full-motif first-layer filters, whereas the new single-task model spreads it across four full-motif plus five partial-motif filters.
- **TL;DR:** old = 2 full detectors (`conv1d_1` ch17, ch23); new = 4 full (`main_conv_0` ch1/18/30/63) + 5 partial (ch22 `TTGCAT`, ch48 `ATTGCAT`, ch57 `ATGCAAT`, ch3 `ATGCAAA`, ch9 `AGCT`).
- status: supported
- date: 2026-11-09
- model/head/fold: old OSKN multitask (`conv1d_1`) vs new OCT4 (`main_conv_0`); first-layer weights
- method + citation: weight-only scan of all 64 first-layer kernels vs 840 composition-matched permutations; normal-tail p (empirical p floors at 1/840); fragment lengths k3–k7; BH across 64 channels. citation needed
- evidence: old = 2 full detectors (ch17, ch23), 0 partial-only. new = 4 full (ch1/18/30/63) + 5 partial-only (ch22 `TTGCAT` RC half-site, ch48 `ATTGCAT`, ch57 `ATGCAAT`, ch3 `ATGCAAA`, ch9 `AGCT`). `results/partial_motif_detectors/`, `compare_old_new_partial_motif_detectors.ipynb`
- controls: composition-matched null; BH-FDR
- builds on: —
- caveats: weight-only, not causal; old = multitask 1000-bp model, raw magnitudes not comparable to new

### F-008 — Ablating the top early-layer channels abolishes OCT4 output in the old model, but in the new model the causal bottleneck is the second residual block rather than the first convolution.
- **TL;DR:** old bottleneck = top-5 of `conv1d_1`/`add_1`/`add_2` (~0% retained); new bottleneck = `main_add_2` (14% retained), not `main_conv_0` (79%).
- status: supported
- date: 2026-10-28
- model/head/fold: old (motif−scramble output selectivity, baseline 0.237) vs new (baseline 0.183); counts/output selectivity
- method + citation: ablation of each layer's top-5 selected channels; percent of baseline selectivity retained
- evidence: old — `conv1d_1`/`add_1`/`add_2` top-5 → ~0% retained; `add_4`+ → >92% retained. new — bottleneck `main_add_2` (14% retained), `main_conv_0` 79%, late blocks 60–92%. `results/bpnet_motif_scan/layerwise_ablation.csv`, `results/bpnet_motif_scan_newmodel/layerwise_ablation.csv`, `results/comparison_old_vs_new/`
- controls: per-model baseline selectivity
- builds on: F-002, F-007
- caveats: ablates a SET of 5 channels, not single channels; matched-random-set control still needed

### F-009 — The old model's strongest OCT4 representation sits early in the trunk and the new model's sits deep, but different tasks and input lengths confound this as an architecture claim.
- **TL;DR:** old's strongest OCT4 layer at relative depth 0.167 (ratio 0.62), new's at 0.688 (ratio 0.90) — but task/input-length confound makes this suggestive only.
- status: inconclusive
- date: 2026-10-29
- model/head/fold: old vs new; scale-corrected trunk contrast
- method + citation: ratio-of-means / relative-depth standardization across the trunk; scramble design (10-scramble robustness available)
- evidence: old strongest layer at relative depth 0.167 (ratio 0.620); new at 0.688 (ratio 0.900). `results/comparison_old_vs_new/depth_trend_comparison.png`, `results/bpnet_raw_effect_controls100_comparison/`
- controls: scramble controls; 10-scramble robustness outputs
- builds on: F-007, F-008
- caveats: suggestive, not a controlled architecture experiment; exhaustive discovery/validation exists for the NEW model only; old vs new differ in task count and input length

### F-011 — In the old model, a single first-layer detector (ch17) propagates through the residual stream and is recoded into a late channel (ch50 at add_9) that drives the output.
- **TL;DR:** old `conv1d_1` ch17 (wt 0.79) tops `add_1`–`add_8` and is recoded into ch50 @ `add_9`; ablating ch17 collapses add_9:ch50 ~85%.
- status: supported
- date: 2026-11-11
- model/head/fold: old OSKN; OCT4 counts; GC-background mean-ablation
- method + citation: GC-background mean-ablation + source tracing through the residual stream
- evidence: ch17 (`conv1d_1`, wt 0.79, spec 99) tops `add_1`–`add_8`; recoded into ch50 @ `add_9`; ablating ch17 collapses `add_7:ch17` ~100% and `add_9:ch50` ~85%. ch8/ch33 minor; ch23 is a weight look-alike (spec ~55, weakly causal). `results/tier2/old_all64_causal.csv`, `tier2_old_1..2` notebooks
- controls: all-64 causal scan; ch23 as negative control
- builds on: F-007
- caveats: legacy checkpoint (loaded via `load_model_compat`)

### F-012 — Weight-matching and activation-specificity flag channels that turn out to be causally irrelevant, so only ablation identifies the true OCT4 circuit.
- **TL;DR:** ch57 scores high on every static metric (consensus/weight/specificity) yet is causally dead; the real linchpin ch8 (wt 0.60) is missed by weights and caught only by activation/z-score.
- status: supported (cross-cutting methodological finding)
- date: 2026-11-11
- model/head/fold: new + old OCT4
- method + citation: compare 6-method consensus / weight-match / specificity rankings against causal ablation
- evidence: ch57 (6-method consensus, 88th-pct specific, weight rank 7/8) has zero causal effect even conditionally; ch8 (the causal linchpin) is under-rated by weights (wt 0.60, not an FDR detector) and caught only by activation/z-score. `frac_removed` can exceed 1 because the net motif gain is small and channels oppose each other (non-additive). `results/oct4_channel_metric_consensus/`, `results/tier2/`
- controls: consensus/weight channels used as negative causal controls
- builds on: F-010, F-011
- caveats: —

### F-013 — Tier-2 ablations characterize how OCT4 channels combine — joint vs additive effects, pairwise redundancy, conditional necessity, detect-then-integrate, and suppressive channels — beyond single-channel effects.
- **TL;DR:** multi-channel joint/conditional/redundancy/suppressor ablations of the OCT4 committee — specific per-channel numbers pending my read of executed cells.
- status: pending run (executed cells not yet read for numeric takeaways)
- date: 2026-11-11
- model/head/fold: new (+ old) OCT4; counts
- method + citation: multi-channel joint/conditional GC-background mean-ablation (`tier2_ablation.py`)
- evidence: `results/tier2/` — `t2_1_joint_vs_additive.png`, `t2_2_pairwise_redundancy.png`, `t2_3_conditional_necessity.png`, `t2_4_detect_then_integrate.png`, `t3_suppressors_scatter.png`; notebooks `tier2_1..4`, `tier2_old_1..2`, `tier2_suppressive_channels`, `tier2_repressor_conditionality`
- controls: additive baseline; pairwise vs single
- builds on: F-010, F-011
- caveats: per-notebook numeric claims pending my read of executed cells

### F-028 — In the old OCT4 model, ablating first-layer ch17 abolishes motif-vs-scramble specificity on both heads, confirming ch17 is THE OCT4 detector.
- **TL;DR:** fully-crossed 100×100 — counts selectivity 0.271→−0.008 (−3% retained), profile 0.049→0.001 (2%); ch23 ablation retains 87%/94%; ch17+ch23 ≈ ch17 alone.
- status: supported
- date: 2026-12-10
- model/head/fold: old OSKN multitask (`bpnet.model.h5`, `conv1d_1`); Oct4 counts + profile heads; GC-background mean-ablation; single legacy checkpoint (no folds)
- method + citation: per-background paired motif−scramble selectivity ± SEM; 100 backgrounds × 100 composition-matched far-scrambles (Hamming>3), fully crossed; `tier2_ablation.py` MultiMeanAblate. citation needed
- evidence: counts sel +0.271±0.028 (before) → −0.008±0.004 (ch17); profile +0.049±0.003 → +0.001±0.0004. `oct4_ch17_ch23_motif_vs_scramble_fullcross.ipynb`, `figures/oct4_ch17_ablation/ch17_ch23_motif_vs_scramble_fullcross.{png,svg}`, `..._fullcross_table.csv`, cache `cache/oct4_ch17_ablation/fullcross_res.npz`; GPU job 55430225. Paired-design cross-check agrees (`oct4_ch17_ablation_motif_vs_scramble.ipynb`).
- controls: 100 composition-matched far-scrambles; ch23 (weak) + ch17+ch23 as comparison conditions; scramble counts ≈ background (5.78 vs 5.79)
- builds on: F-008, F-011, F-012
- caveats: single checkpoint; counts scalar is log-scale; bg_mean reference; `frac_removed`>1 at counts is the F-012 saturation artifact (profile readout bounded ~1 is the trustworthy one)

### F-029 — Old-model ch23 is a weak, non-substituting contributor subsumed by ch17, NOT a backup detector; no compensation when ch17 is removed, reference-robust.
- **TL;DR:** conditional ch23|ch17 (+0.23) < marginal ch23 (+0.56); INT −0.33 (sub-additive); the backup signature (conditional > marginal) is absent across bg-mean/zero/shuffled references; ch23 ~0 on profile. Refines F-011/F-012 wording ("ch23 causally dead" → "redundant/subsumed, not a backup; ~0.56 on counts, ~0 on the ch50 carrier").
- status: supported
- date: 2026-12-10
- model/head/fold: old OSKN; Oct4 counts + profile + `add_9:ch50` carrier readout; GC-background mean-ablation
- method + citation: conditional/joint single-channel mean-ablation + reference sweep (bg-mean/zero/shuffled-background mean); motivated by the multiple-mediators critique (arXiv:2606.27510, *The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching*, Vaidyanathan et al., NeurIPS 2026)
- evidence: counts cond ch23|ch17 = 0.23/0.30/0.24 across refs (vs marginal 0.56–0.57); INT −0.33/−0.27/−0.33; `add_9:ch50` collapse ch17 84%, ch23 ~0; profile frac ch23 +0.04 vs ch17 +1.02. `tier2_old_3_ch17_ch23_conditional.ipynb`
- controls: three ablation references (distance-dependence check); ch17 as positive, carrier readout
- builds on: F-007, F-011, F-012
- caveats: 100 backgrounds, single seed/checkpoint; counts saturation (frac>1); "subsumed" is relative to the GC-background reference

### F-030 — Old-model ch8 is a gain/amplifier, not an OCT4 detector: it has a large single-channel causal effect yet preserves motif-vs-scramble selectivity.
- **TL;DR:** ablating ch8 lowers motif (−0.464) and scramble (−0.439) ~equally → selectivity retained 91% (counts)/101% (profile); no OCT4 weight match (full cosine 0.31, no 4–8 bp core, no RC); independent of ch17 (keeps 82%) and bypasses the ch50 carrier. Explains its outsized `frac_removed` (1.75) vs weak specificity (pctile 60.6).
- status: supported
- date: 2026-12-10
- model/head/fold: old OSKN; Oct4 counts + profile; `conv1d_1`; GC-background mean-ablation
- method + citation: fully-crossed (100×100) motif-vs-scramble selectivity ablation (detector = selectivity collapses; amplifier = both drop, gap kept); conditional ch8|ch17; weight centered-cosine + submotif-by-length + factor-motif cosine. citation needed
- evidence: `oct4_ch8_motif_vs_scramble_fullcross.ipynb` (table `figures/oct4_ch8_investigation/ch8_motif_vs_scramble_fullcross_table.csv`, figure `ch8_detector_vs_amplifier.png`, GPU job 55446315); conditional in `tier2_old_4_ch8_ch17_conditional.ipynb`; weights in `oct4_ch8_what_is_it.ipynb` (`ch8_ch17_ch23_ch33_ch60_filter_weights.png`). First-layer specificity 60.6 = parallel channel to ch17 (cannot amplify ch17 at its own layer).
- controls: ch17 (detector, collapses to −3%) and the three inert deep channels as reference; log-scale note (multiplicative gain = additive log shift preserves selectivity)
- builds on: F-011, F-012
- caveats: "amplifier" operationally = ablation lowers motif and scramble together; a full mechanistic confirmation (multiplicative gain / what ch8 reads) needs ISM; weak diffuse weights make the feature unnameable from weights

### F-031 — The old model's high-specificity conv1d_1 channels are a mix of roles, not detectors: ch33 ≈ a Sox2 (cross-factor) detector and ch60 ≈ an apparent suppressor; only ch17 reads the OCT4 motif.
- **TL;DR:** ch33 best motif match Sox2 0.785 (preferred core `CATTG`), causal +0.93; ch60 negative causal −0.24 (ablation RAISES OCT4 output) with arrangement-sensitive specificity (pctile 80, not pure composition) and weak non-OCT4 weights. ch13 chance-specific + dead. Demonstrates F-012 at scale (amplifier/look-alike/other-factor/suppressor all score high statically).
- status: inconclusive (weight-only feature reads + single-channel causal; behavioral roles not yet confirmed by selectivity ablation)
- date: 2026-12-10
- model/head/fold: old OSKN; Oct4 counts; `conv1d_1`; weights + `old_all64_causal.csv`
- method + citation: centered-cosine of each filter to the four factor motifs (Oct4/Sox2/Nanog/Klf4) + submotif-by-length + argmax preferred sequence; cross-referenced with single-channel causal `frac` and OCT4 percentile. citation needed
- evidence: ch33 OCT4 0.46 / Sox2 0.785 / Nanog 0.62, causal +0.93, spec 82; ch60 OCT4 0.34 / Sox2 0.58, causal −0.24, spec 80; ch8 OCT4 0.31/Sox2 0.55 (amplifier, F-030). `oct4_ch8_what_is_it.ipynb`, figure `ch8_ch17_ch23_ch33_ch60_filter_weights.png`
- controls: ch17 (true detector, OCT4 0.79 consistent across submotif lengths) and ch23 as weight references; composition-matched scrambles isolate arrangement (pctile>50 ⇒ not a composition detector)
- builds on: F-007, F-012
- caveats: feature reads are weight-only and unreliable for weak/diffuse filters (argmax "GC/CpG" retracted for ch60); ISM needed to name features; ch33=Sox-composite and ch60=suppressor need behavioral confirmation (selectivity ablation; Sox2/composite insertion)

### F-032 — Genuine OCT4 computation exists past the first conv (conv1d_4:ch18), but most heatmap-salient deep channels are residual carry-through, not computation.
- **TL;DR:** per-channel ablation at conv layers (which the F-008 scan skipped) — conv1d_4:ch18 frac +0.46, motif drop 0.122 vs scramble 0.045 (sel kept 72%) = real nonzero effect; conv1d_4:ch6, conv1d_5:ch46, conv1d_5:ch6 all ~0 (inert). add_* "importance" is partly pass-through (x in x+f(x)); the conv output isolates new computation.
- status: supported (ch18 has a real nonzero causal effect, clearly separated from the inert channels); detector-vs-amplifier CHARACTER is pending (0.077 selectivity gap within a few SEM)
- date: 2026-12-10
- model/head/fold: old OSKN; Oct4 counts; `conv1d_4`/`conv1d_5` channel mean-ablation to per-layer background mean
- method + citation: single-channel mean-ablation at post-first conv layers; motif vs 100 paired composition-matched far-scrambles; frac_removed + motif/scramble drop decomposition (shared drop = amplifier, extra motif drop = detector). citation needed
- evidence: conv1d_4:ch18 motif 6.056→5.934, scramble 5.782→5.737, frac +0.463, sel kept 72%; others frac −0.004/−0.014/+0.000, sel kept ~100%. `oct4_deep_conv_channel_ablation.ipynb`, `figures/oct4_ch8_investigation/deep_conv_channel_ablation.csv`, strips `deep_conv_channel_ablation_strips.png`, per-seq cache `deep_conv_perseq.npz`; GPU jobs 55451875/55454132. ch18 is the residual dim F-008 repeatedly flagged in its add_3–9 top-5 sets.
- controls: three inert conv channels as negative controls; dotted background line in the strip figure
- builds on: F-008, F-011, F-012
- caveats: 100 paired far-scrambles (NOT fully crossed), single-channel, single checkpoint; the 72% "detector" split rests on a 0.077-count mean gap that is only ~2–3× SEM and not visually convincing → run fully-crossed + SEM before claiming ch18 is a detector vs a weak amplifier; only 4 candidate channels tested (not the full conv1d_2..10 × 64 scan)

---

## New OCT4 model (single-task, ENCSR392DGA)

### F-001 — Inserting the OCT4 motif into background sequences raises the model's predicted OCT4 binding above composition-matched control insertions.
- **TL;DR:** inserting `ATGCAAAT` at the center raises predicted OCT4 binding above 839 shuffled-motif controls on both heads.
- status: supported
- date: 2026-10-24
- model/head/fold: new OCT4 ENCSR392DGA split000; counts + profile heads; motif inserted at center, forward strand
- method + citation: GIA-style motif insertion at 5 central positions; three contrasts defined (OCT4−control, control−background, OCT4−background) vs 839 composition-matched permutations of `ATGCAAAT`. citation needed (GIA / Avsec et al. BPNet, Nat Genet 2021)
- evidence: `results/experiment0_oct4_output_response/` — `experiment_0A_oct4_percentiles.csv`, `fig_0A_permutation_distribution_and_percentiles.png`, `fig_0B_aligned_profile_difference.png`
- controls: 839 composition-matched permutations; unmodified genomic background
- builds on: —
- caveats: insertion-based effect, not a genomic-occupancy claim

### F-002 — A reproducible set of first-layer filters in the new OCT4 model responds selectively to the OCT4 motif, and the selection replicates on held-out backgrounds.
- **TL;DR:** `main_conv_0` channels 1/8/13/57/63 (pre-ReLU) fire selectively on OCT4; selection replicates on held-out backgrounds (matched AUROC up to 0.98).
- status: supported
- date: 2026-10-25
- model/head/fold: new OCT4; `main_conv_0` activations
- method + citation: 30 discovery / 10 validation backgrounds; matched AUROC on held-out backgrounds; all 839 permutations. citation needed
- evidence: `main_conv_0` ch {1,8,13,57,63} pre-ReLU, {1,13,18,40,57} post-ReLU; held-out matched AUROC e.g. `main_add_1:46`=0.984, `main_dil_conv_7:14`=0.954. `results/experiment1a_oct4_channels/`, `results/experiment1a_all_positions/` (`discovery_validation_replication.png`)
- controls: discovery/validation split; composition-matched permutations
- builds on: F-001
- caveats: activation-association, not causal (causal test = F-010)

### F-003 — First-layer filters 1 and 63 match the complete OCT4 motif most strongly, while filter 40 activates on OCT4 yet carries no sequence-weight evidence for it.
- **TL;DR:** `main_conv_0` ch1 & ch63 match the full `ATGCAAAT` best (corr ≈ 0.75, 100th pct); ch40 fires on OCT4 but has no motif in its weights (0.41, 60th pct).
- status: supported
- date: 2026-10-26
- model/head/fold: new OCT4; `main_conv_0` weights (only conv_0 is PWM-comparable)
- method + citation: filter-vs-PWM correlation over both strands, all alignments, contiguous/gapped subsets, calibrated against 839 composition-matched permutations. citation needed
- evidence: corr (empirical percentile): ch1 0.751 (100), ch63 0.752 (100), ch18 0.642 (99.6), ch13 0.641 (96.7), ch8 0.600 (98.3), ch57 0.525 (98.9), ch40 0.413 (60 = NOT supported). `results/experiment1b_filter_fragment_spacing/`, `results/experiment1b_percentile_effect_v2/`
- controls: composition-matched empirical null applied to the fragment search too
- builds on: F-002
- caveats: short-fragment hits (AT/AA/AAT) are not exceptional after null correction — frame as low-level features, not OCT4 proof

### F-004 — In the new OCT4 model, channel 46 is not a DNA detector but a residual integrator whose OCT4 response grows block by block through the trunk.
- **TL;DR:** residual channel 46 is no DNA detector; its OCT4 contrast climbs from `add_2` 0.24 to `add_7` 1.76.
- status: supported
- date: 2026-10-26
- model/head/fold: new OCT4; residual-add activations
- method + citation: raw OCT4 activation-contrast trajectory tracked per residual block
- evidence: ch46 OCT4 contrast climbs `add_2` 0.244 → `add_3` 0.517 → `add_4` 0.805 → `add_5` 1.181 → `add_6` 1.549 → `add_7` 1.761. `results/experiment1a_all_positions/`
- controls: composition-matched permutations
- builds on: F-002
- caveats: correlational magnitude; causal confirmation = F-010

### F-005 — First-layer filters read the OCT4 motif the same way regardless of where it is inserted, but deeper channels' response strength becomes increasingly dependent on local sequence context.
- **TL;DR:** `main_conv_0` ch1/63/8 read the motif identically at any position (cosine ≈ 0.99); late channels (`main_add_7_relu:55`, `main_dil_conv_8:35`, `main_add_8:33`) grow context-dependent (projection CV ≈ 0.08–0.09).
- status: supported
- date: 2026-10-26
- model/head/fold: new OCT4; `main_conv_0`..`main_add_8` activations
- method + citation: 65 insertion positions (−400..+400 bp), 100 backgrounds, 130 frozen candidates; frozen-template projection + cosine similarity + peak displacement
- evidence: conv_0 pre-ReLU effectively translation-equivariant (zero projection variability; ch1/63/8 cosine ≈ 0.99); late candidates (`main_add_7_relu:55`, `main_dil_conv_8:35`, `main_add_8:33`) projection CV ≈ 0.08–0.09. `results/experiment1c_oct4_positional_robustness_revised/`
- controls: frozen templates; empirical control percentiles
- builds on: F-002
- caveats: all 130 candidates pass all pass/fail thresholds → thresholds non-discriminative; report continuous quantities (CV, cosine, displacement)

### F-006 — Individual OCT4-responsive channels have identifiable preferred input sequences, measured by saturation mutagenesis and high-activating permutation families.
- **TL;DR:** per-channel preferred sequences via saturation mutagenesis + top-activating permutation families — specific neurons/bases pending my read of executed figures.
- status: pending run (executed outputs not yet read)
- date: 2026-10-26
- model/head/fold: new OCT4; per-layer/channel
- method + citation: high-activating composition-matched permutation families + per-position saturation mutagenesis. citation needed
- evidence: `results/experiment2_sequence_preferences/` — `saturation_*`, `preference_top_channels_all_channel_discovery.csv`, `figures/`
- controls: permutation background summaries
- builds on: F-002, F-003
- caveats: numeric takeaway pending my read of executed figures

### F-010 — In the new OCT4 model, a redundant committee of first-layer channels is integrated into a single deep channel (46 at add_7) that inherits ~90% of its OCT4 response and feeds the output.
- **TL;DR:** `main_conv_0` committee ch8 (hub)/1/63/13 → deep ch46 @ `main_add_7` (no motif weights of its own, inherits ~90%) → counts.
- status: supported
- date: 2026-11-11
- model/head/fold: new OCT4; counts head; GC-background mean-ablation
- method + citation: GC-background mean-ablation, predicted OCT4 counts (`tier2_ablation.py` MultiMeanAblate). citation needed
- evidence: committee ch8/1/63/13 @ `main_conv_0` (ch8 = hub, redundant/overlapping) → ch46 @ `main_add_7` (no OCT4 weights of its own; ~90% of its OCT4 response inherited from the committee) → counts. `results/tier2/new_all64_causal.csv`, `ablate_channels_to_background.ipynb`, `tier2_1..4` notebooks
- controls: all-64 single-channel causal scan; consensus channel ch57 as negative control (F-012)
- builds on: F-002, F-004
- caveats: counts is a small saturated scalar; internal-response readout preferred for the carrier search (see TODO / F-019)

---

## New MYC model (single-task, ENCSR000DLZ fold_0)

### F-014 — In the MYC model the first convolution encodes only input sequence and the deepest blocks encode almost entirely the output profile, with the population handing off around block 3–4.
- **TL;DR:** `main_conv_0` = 64/64 sequence neurons, `main_dil_conv_8` = 64/64 profile neurons; the population flips to profile-majority around `main_add_3_relu` (32 profile / 23 seq).
- status: supported
- date: 2026-12-03
- model/head/fold: MYC fold_0; internal activations
- method + citation: per-neuron partial-RSA — each channel's RDM (over ~200k random locus pairs across 2000 MYC peaks) is compared by partial Spearman to the sequence-RDM and profile-RDM; classify neuron profile/sequence/neither by larger partial (>0.05). Partialling essential (the two reference RDMs are correlated). citation needed (RSA, Kriegeskorte 2008)
- evidence: `main_conv_0` 64/64 sequence; `main_add_3_relu` 32 profile vs 23 seq; `main_dil_conv_8` 64/64 profile. Mean profile-score 0.05 → 0.50 (peak dil_conv_7/8), dips to 0.29 at `main_add_8_relu`. `analyze_neuron_attribution.py`, `results/profile_mining_myc/neuron_attribution.csv`, `neuron_attribution_by_layer.csv`, `neuron_attribution.png`
- controls: partialled correlated RDMs; neither-class threshold 0.05
- builds on: F-015
- caveats: correlational; a deep "profile neuron" may carry inherited residual signal → causal ablation partially done in F-026 (TODO); sequence-score magnitudes modest (seq RDM is very high-dim). CITABLE SOURCE for the per-layer counts/crossover numbers = F-025 (`myc_05`), which supersedes the figures quoted here from the `analyze_neuron_attribution.py` run

### F-015 — Different MYC sequences that the model maps to the same predicted profile have the most similar internal activations around block 7, locating where the output profile is represented.
- **TL;DR:** same-profile/different-sequence activations converge most at block 7 (`main_dil_conv_7`), where profile|sequence partial-RSA peaks at 0.25.
- status: supported
- date: 2026-12-03
- model/head/fold: MYC fold_0; profile head; central 1 kb cropped, 20 spatial bins × 64 channels
- method + citation: invariance mining — find different genomic sequences mapped to the same predicted profile (profile-shape corr ≥ 0.95), measure where their activations agree; plus RSA vs sequence-RDM and profile-RDM. citation needed
- evidence: mined same-profile/diff-seq pairs converge with depth (activation RDM 1.05 → 0.87, min at block 7) while diff-profile control stays ~1.1; profile|sequence partial-RSA peaks at `main_dil_conv_7` (0.25); rsa_seq falls 0.48→0.24, rsa_profile rises 0.04→0.23 but never exceeds sequence within the trunk. Agrees with block ablation (F-016) and the old OCT4 integrator depth (F-010). `run_profile_mining.py`, `results/profile_mining_myc/{mined_convergence,rsa_by_depth,readable_subspace_convergence}.csv`, `profile_emergence.png`, `same_profile_activation_convergence.png`
- controls: seq-matched diff-profile control pairs (n=40,505 vs 40,506 test pairs)
- builds on: F-024 (establishes the same-profile/different-sequence invariance this exploits)
- caveats: correlational (needs causal profile-subspace patch at block 7 — TODO; note F-026 shows the block-7 *write* is not causal); absolute RSA modest (~0.25); coarse 20-bin × channel representation. CITABLE SOURCE for the depth/RSA-peak numbers = F-025 (`myc_05`); the pair-count and faithfulness numbers = F-024 (`myc_04`)

### F-016 — Ablating individual residual writes shows the MYC profile is assembled in the early-to-middle blocks and is essentially complete (nothing left to remove) by block 8.
- **TL;DR:** profile_frac_removed peaks at `main_dil_conv_1`–`2` (~1.36–1.42) and falls to −0.01 by `main_dil_conv_8`; OCT4 shows the same shape (0.99 → 0.13).
- status: supported
- date: 2026-12-03
- model/head/fold: MYC fold_0 (+ new OCT4); profile + counts; per-write GC-mean ablation
- method + citation: per-write (`main_conv_0`, `main_dil_conv_1..8`) mean-ablation with per-background bootstrap CIs (`run_block_ablation.py`)
- evidence: MYC profile_frac_removed peaks `dil_conv_1`–`2` (~1.36–1.42), falls to −0.01 at `dil_conv_8`; counts_frac_removed CIs span 0 (saturated scalar). OCT4 similar shape (profile 0.99 @ conv_0 → 0.13 @ dil_conv_8). `results/block_ablation_myc/block_ablation_summary.csv`, `results/block_ablation_oct4_new/block_ablation_summary.csv`
- controls: per-background bootstrap 95% CIs
- builds on: F-015
- caveats: counts readout too saturated to interpret (frac can exceed 1 = overshoot); whole-write ablation, not per-channel

### F-017 — Across depth the MYC and OCT4 models keep detecting motif presence perfectly but progressively tolerate single-base mismatches, marking the leading edge of motif-to-signal transduction.
- **TL;DR:** presence & cross-motif AUROC stay ~1.0 at every layer, but mutant-rejection AUROC declines with depth (MYC 1.0 → 0.88–0.92; OCT4 0.91 → 0.765 @ `main_add_8_relu`); ReLU sheds tuning and sparsifies.
- status: supported
- date: 2026-12-02
- model/head/fold: MYC fold_0 + new OCT4; all 26 trunk layers; internal activations via GIA insertions
- method + citation: Axis 1 = cognate vs single-bp mutants (sharp tuning); Axis 2 = cognate vs unrelated-motif battery (GATA/AP1/SP1/CRE + other model's motif); scrambles train each layer's detection direction. citation needed
- evidence: mutant-rejection AUROC declines with depth (MYC 1.0 → 0.88–0.92; OCT4 0.91 early, 0.765 @ `main_add_8_relu`). Presence AUROC and cross-motif selectivity saturate ~1.0 at every layer (perm ~0.4–0.6). ReLU sheds tuning and sparsifies (MYC participation ratio 5.8 vs 15.2; OCT4 2.7 vs 16.0). Cognate-vs-battery AUROC ≥ 0.98 all depths (GATA most confusable). `run_motif_localization.py`, `results/motif_localization_myc/`, `results/motif_localization_oct4_new/`
- controls: 1-bp mutants, unrelated-motif battery, scrambles, permutation baseline
- builds on: —
- caveats: presence/selectivity readout too expressive to localize a transition (v2: pooled/capped-dimensionality readout — TODO); spatial spread censored at 33 bp because the local window is ±16 while the receptive field grows to 1041 bp (v2: wider window — TODO)

### F-018 — [SUPERSEDED] The myc_01–06 notebook series assembles the end-to-end MYC motif-to-profile story.
- status: superseded (split into F-020..F-026 after reading executed cells, 2026-12-07)
- date: 2026-12-04
- model/head/fold: MYC fold_0
- method + citation: notebook series `myc_01`..`myc_06` (+ `myc_02b`)
- evidence: see F-020..F-026
- controls: see F-020..F-026
- builds on: F-014, F-015, F-016
- caveats: superseded by the per-notebook split below

### F-019 — Planned: a prior-free causal search for which channel groups carry the motif signal at each layer, and whether the carrier set relays or persists across depth.
- **TL;DR:** planned prior-free forward-selection channel-group ablation per layer (readout = internal motif response at `main_add_8_relu`) — not yet run.
- status: pending run
- date: 2026-12-07
- model/head/fold: MYC fold_0 + new OCT4; readout = internal motif response surviving to `main_add_8_relu` (NOT the saturated counts scalar)
- method + citation: forward-selection channel-group ablation until destruction saturates (~95%), with whole-layer ablation as the redundancy upper bound; report the saturation curve. Same engine as `run_block_ablation` / `tier2_ablation.py`
- evidence: plan only (memory `carrier-group-investigation-plan`); supersedes the committee-prior run `run_myc_committee_integrator.py` / `results/myc_committee_integrator/`, which assumed the committee = {53,56,46}
- controls: whole-layer ablation; per-layer single-channel scan
- builds on: F-010, F-014
- caveats: greedy forward selection can overcount a truly-minimal set under heavy redundancy (true minimal = combinatorial)

### F-020 — Apart from the first convolution, the MYC motif is represented redundantly across many channels and blocks, so removing any single one barely dents it.
- **TL;DR:** only `main_conv_0` ablation collapses all 26 readouts; per-neuron max influence is small and decays (conv_0 +0.52 → dil_conv_6+ ≤0.14, layer mean ≈ +0.01).
- status: supported
- date: 2026-12-04
- model/head/fold: MYC fold_0; internal motif response (motif−scramble), measured at all 26 readouts; `main_conv_0`..`main_dil_conv_8` writes
- method + citation: (a) per-block write mean-ablation → `downstream_influence`; (b) channel-spread metrics `k95` + participation ratio; (c) per-neuron (one channel at a time) write ablation; (d) per-neuron impact on the actual output (profile-shape change + |Δ log-counts|), 9×64=576 neurons. Source: `myc_01_motifs_are_spread_out.ipynb`
- evidence: downstream influence decays smoothly 1.000 (`main_conv_0`) → 0.733 → 0.702 → … → 0.124 (`main_dil_conv_8`); only `main_conv_0` fully collapses all 26 readouts (others collapse ≤5). Per-neuron max influence small and decaying (conv_0 +0.518, dil_conv_1 +0.451, … dil_conv_6 and later ≤0.14; layer mean ≈ +0.01). `results/block_ablation_myc/downstream_influence.csv`, `neuron_output_impact.csv`, `neuron_downstream_influence.npz`
- controls: whole-block vs single-neuron comparison; the first conv as the one genuine bottleneck
- builds on: F-016
- caveats: internal motif-response readout; counts-based output impact unreliable under mean-ablation (see F-026)

### F-021 — MYC motif detection is front-loaded: the first convolution is the only DNA entry point and the sole across-the-board bottleneck, and only the first ~3 blocks are individually critical.
- **TL;DR:** ablating `main_conv_0` collapses all 26 readouts (64/64 sequence neurons, 0 profile); `main_dil_conv_1` collapses only 5, `dil_conv_2`+ only 1 each.
- status: supported
- date: 2026-12-04
- model/head/fold: MYC fold_0; internal activations + per-block ablation
- method + citation: presence AUROC + mutant-rejection AUROC per layer; per-block collapse count; per-neuron attribution at conv_0. Source: `myc_02_early_layers_identify_motifs.ipynb`
- evidence: ablating `main_conv_0` collapses the motif signal at all 26 downstream readouts; `main_dil_conv_1` collapses 5, `dil_conv_2`+ only 1 each. conv_0 is 64/64 sequence neurons (0 profile). Detection sharp early then relaxes: mutant-rejection AUROC 1.000 @ conv_0, dropping/oscillating with depth (0.920 @ conv_0_relu, ~0.97–0.99 through add_3). `results/block_ablation_myc/`, `results/motif_localization_myc/`, `results/profile_mining_myc/neuron_attribution_by_layer.csv`
- controls: 1-bp mutants; per-block vs single-layer
- builds on: F-014, F-017
- caveats: overlaps F-017 (tuning erosion) and F-014 (conv_0 all-sequence); this entry is the MYC per-block "entry point" framing

### F-022 — The MYC first layer holds a mix of full-E-box and partial-motif detectors (16 full, 21 partial, 27 weak), making distributed partial-motif detection a measured MYC result, and sequence-coding channels are a broader set than motif detectors.
- **TL;DR:** `main_conv_0` = 16 full-E-box + 21 partial + 27 weak; top full-`CACGTG` filters ch54 (0.74)/53/3/41/14; top RSA sequence neurons (ch30/21/36/16) are NOT E-box filters.
- status: supported
- date: 2026-12-04
- model/head/fold: MYC fold_0; `main_conv_0` weights (64 filters, width 21)
- method + citation: match each filter to the E-box `CACGTG` (and RC) at every contiguous sub-k-mer via row-centered cosine; classify full / partial / weak. Source: `myc_02b_first_layer_full_vs_partial.ipynb`
- evidence: 16 full_motif, 21 partial_motif, 27 weak. Top full-6 cosines: ch54 0.740, ch53 0.724, ch3 0.699, ch41 0.694, ch14 0.649. Several top RSA "sequence neurons" (ch30 weak 0.513, ch21 0.320, ch36 0.270, ch16 0.182) are NOT E-box filters → motif detectors are a subset of sequence-coding channels. (`results/myc_first_layer_filters/` if cached)
- controls: full6 vs best4 vs best3 sub-k-mer cosines; cross-check against RSA sequence neurons
- builds on: F-003 (OCT4 analog), F-007, F-014
- caveats: cosine-to-PWM is weight-only, not causal; no composition-matched null here (unlike F-007) → thresholds are descriptive

### F-023 — Each residual block actively re-writes and amplifies the MYC motif rather than passively relaying it, with mid-blocks removing 40–77% of the downstream motif response when ablated.
- **TL;DR:** per-write downstream influence: `main_dil_conv_1` 0.73 → `_5` 0.51 → `_8` 0.12 (vs ~0 for a passive relay) — each mid write actively amplifies.
- status: supported
- date: 2026-12-03
- model/head/fold: MYC fold_0; internal motif response at downstream readouts; per-write ablation
- method + citation: ablate each write, measure fraction of downstream motif response removed (`mean_downstream_influence`). Source: `myc_03_writes_amplify_motifs.ipynb`
- evidence: `main_dil_conv_1` 0.733, `_2` 0.702, `_3` 0.648, `_4` 0.642, `_5` 0.513, `_6` 0.405, `_7` 0.340, `_8` 0.124 (`main_conv_0` 1.000). Each mid write actively contributes → amplification/re-identification, not pure relay. `results/block_ablation_myc/downstream_influence.csv`, `downstream_influence.png`
- controls: contrast with the passive-relay null (would give ~0)
- builds on: F-020
- caveats: deep writes read previous-layer features, not DNA — "re-identify" = transform an extracted feature, not re-detect the k-mer; same `downstream_influence` table as F-020, different framing

### F-024 — The MYC model maps genuinely different sequences — sometimes with no E-box at all — onto nearly identical predicted profiles, and these are real IDR peaks whose predicted shapes are locus-faithful.
- **TL;DR:** 110 locus pairs (of ~2M) have profile-shape corr ≥0.95 but up to 78% sequence-different — e.g. one locus has a central `CACGTG`, its match has no E-box, yet near-identical predicted profile.
- status: supported
- date: 2026-12-07
- model/head/fold: MYC fold_0; profile head; 2000 real MYC peaks
- method + citation: mine locus pairs with high predicted profile-shape correlation but maximally different sequence; validate observed-vs-predicted profile. Source: `myc_04_profiles_from_different_sequences.ipynb`
- evidence: pairs with profile-shape corr ≥0.8 = 120,836; ≥0.9 = 13,471; ≥0.95 = 110 (of 1,999,000). Example: chr16 vs chr15, corr 0.951, 78% sequence-different — one locus has a central `CACGTG`, the matched one has no E-box near center, yet near-identical predicted profile. Observed-vs-predicted matched r=0.22 vs shuffled 0.12 (stronger at high-signal peaks). `results/profile_mining_myc/{loci,mined_convergence}.csv`, `observed_vs_predicted_examples.png`
- controls: shuffled observed-vs-predicted baseline (r 0.22 vs 0.12)
- builds on: —
- caveats: this establishes the invariance that F-015 exploits; faithfulness r modest (0.22), driven by high-signal peaks

### F-025 — In the MYC model, alignment to the output profile rises monotonically with depth and peaks at blocks 7–8, while the per-neuron population flips to profile-majority at block ~3–4 and becomes nearly all-profile by block 7.
- **TL;DR:** rsa_profile_partial rises 0.074 (`main_conv_0`) → 0.251 (`main_dil_conv_7`) as rsa_sequence falls 0.481 → 0.244; profile neurons become majority first at `main_add_3_relu` (32/23), reaching 62–64/64 by `main_dil_conv_7`/`_8`.
- status: supported
- date: 2026-12-04
- model/head/fold: MYC fold_0; partial RSA + per-neuron attribution
- method + citation: partial RSA of each layer vs input-sequence and output-profile geometry; per-neuron sequence/profile classification by layer. Source: `myc_05_profile_signal_by_depth.ipynb`
- evidence: rsa_profile_partial rises 0.074 (conv_0) → peak 0.251 (`main_dil_conv_7`, tied `main_add_7_relu`) while rsa_sequence falls 0.481 → 0.244. Profile-neuron count becomes majority first at `main_add_3_relu` (32 profile / 23 seq), reaching 62–64/64 by `main_dil_conv_7`/`_8`. `results/profile_mining_myc/{rsa_by_depth,neuron_attribution_by_layer}.csv`, `profile_emergence.png`
- controls: partialled correlated RDMs; sequence-RDM as the complementary axis
- builds on: F-014, F-015, F-024
- caveats: correlational "present/decodable," which F-026 shows is NOT where the profile is causally used; supersedes the rougher numbers quoted in F-014/F-015

### F-026 — The MYC profile is causally read in the final block (main_add_8_relu), not at the block-7 peak of its representation: ablating the top-5 profile neurons there moves the output profile ~10× more than random, while ablating the block-7 write does nothing.
- **TL;DR:** top-5 profile neurons @ `main_add_8_relu` → profile change 0.293 (~10× random 0.029) vs 0.007 ≈ random @ `main_dil_conv_7`; conv_0 top-5 sequence neurons → motif change 0.279 (~3–4× random).
- status: supported
- date: 2026-12-04
- model/head/fold: MYC fold_0; profile + counts; causal mean-ablation of neuron groups
- method + citation: mean-ablate top-5 / bottom-5 / random-5 profile neurons at `main_dil_conv_7` and `main_add_8_relu`, measure `profile_shape_change = 1 − corr`; also ablate top-5 conv_0 sequence neurons for the motif output. Source: `myc_06_causal_consolidated_block8.ipynb`
- evidence: at `main_add_8_relu` top5 → 0.2925 vs random5 0.0294 vs bottom5 0.0011 (~10×/~270×); at `main_dil_conv_7` top5 → 0.0068 ≈ random5 0.0116 (not read there). conv_0 top-5 sequence neurons → motif_profile_change 0.279 vs random 0.085 vs bottom 0.061 (~3–4×). `results/profile_mining_myc/` (causal group table)
- controls: bottom-5 and random-5 neuron groups at each layer; block-7 vs block-8 contrast
- builds on: F-014, F-025
- caveats: decodability ≠ usage — representation peak (block 7) ≠ causal readout (block 8); counts_removed_frac unreliable under mean-ablation (read profile change); partially completes the TODO "causal ablation of F-014 neurons" (done at add_8_relu + conv_0; the block-7 profile-subspace patch in TODO is still open)

### F-027 — A per-neuron within-pair invariance screen identifies individual MYC neurons that are sequence-invariant but profile-sensitive, independently corroborating the F-014 "profile neurons" and shortlisting channels for the causal test.
- **TL;DR:** per-neuron invariance score rises `main_conv_0` +0.053 → `main_dil_conv_7` +0.213 (all 64 channels positive); `main_add_8_relu` bimodal — specific FDR-significant neurons pending my read of the full null/FDR run.
- status: pending run (notebook built + helper smoke-tested; full run with permutation null/FDR and figures not yet read)
- date: 2026-12-07
- model/head/fold: MYC fold_0; profile head (mined predicted-profile shape); no new inference — reads `mining_cache.npz` only
- method + citation: on the F-015 mined pair sets (same-profile/different-sequence TEST vs sequence-distance-matched different-profile CONTROL), score each neuron (layer×channel, 20-bin z-scored activation) by `d_control − d_same` where `d = mean_bins|z_a − z_b|`; label-permutation null (1000 perms, 10k-pair subsample/set) + BH-FDR over 26×64=1664 neurons; cross-check vs F-014 partial-RSA profile_score. citation needed (representational-invariance / RSA, Kriegeskorte 2008)
- evidence: `myc_07_within_pair_invariance_screen.ipynb`; outputs → `results/profile_mining_myc/within_pair_invariance.csv` (+ `_by_layer.csv`, `_meta.json`), `figures/myc_07_within_pair_invariance/`. SMOKE-TEST PREVIEW (helpers, all pairs, no null yet): control is clean (test/control sequence-distance identical 1.0125/1.0125; profile-distance 0.135 vs 0.973); mean invariance score `main_conv_0` +0.053 (low baseline) → `main_dil_conv_7` +0.213 (all 64 channels positive, max +0.346) → `main_add_8_relu` bimodal (max +0.338, min −0.210). Numeric takeaway pending my read of the executed null/FDR/overlap cells.
- controls: built-in sequence-distance-matched control pairs; `main_conv_0` as low baseline; label-permutation null + BH-FDR
- builds on: F-014, F-015, F-024, F-025, F-026
- caveats: correlational (invariance ≠ causal use); feeds the single-channel causal ablation follow-up (TODO); preview numbers are from a helper smoke test, not the full notebook
