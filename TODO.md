# TODO — open / incomplete directions

Future work flagged from FINDINGS.md. Each item names the finding it extends and why
it is still open. Ordered roughly by how directly it advances the core question
(where motif representations become profile representations, and whether an SAE can
disentangle them there).

## Core causal confirmations (highest priority)

- [~] **Per-neuron within-pair invariance screen on the mined same-profile MYC pairs.**
  NOTEBOOK BUILT (`myc_07_within_pair_invariance_screen.ipynb`, F-027), helpers smoke-tested,
  AWAITING FULL RUN. Reads `mining_cache.npz` only (no new inference): per neuron,
  `score = d_control − d_same` where `d = mean_bins|z_a − z_b|` over the F-015 mined pairs;
  label-permutation null + BH-FDR; cross-check vs F-014 profile neurons; shortlist for the
  causal test. STILL OPEN: run the notebook, read null/FDR/overlap cells, promote F-027, then
  **causally test** the shortlisted `main_dil_conv_7` / `main_add_8_relu` neurons (new inference,
  separate notebook). (Extends F-014, F-015; feeds F-026.)

- [~] **Causal ablation of the F-014 isolated neurons.** PARTIALLY DONE in F-026
  (`myc_06`): top-5 profile neurons at `main_add_8_relu` move the profile ~10× more than
  random (0.29 vs 0.03), and the block-7 write profile neurons do nothing — so the profile
  is causally read at the final block, not block 7. conv_0 top-5 sequence neurons change the
  motif output ~3–4×. What is done is GROUP-level (top-5 neurons ablated together); what is
  open is SINGLE-channel. STILL OPEN: confirm the specific `main_dil_conv_7` profile channels
  (50/55/10/49/19) and the conv_0 sequence channels (16/21/2/60/30) individually (not as a
  top-5 group), and test sequence-neuron motif-decodability (not just output change).
  (Extends F-014, F-026.)

- [ ] **Causal profile-subspace patch at block 7.** F-026 shows block-7 *write* ablation
  doesn't move the output — so the open question sharpens: does block 7 have ANY causal role
  (patch the profile-readable *subspace* at `main_dil_conv_7`, not just its write), or is the
  block-7 representation peak purely propagated signal that is only read at block 8? Converts
  F-015/F-025 from correlational to causal. (Extends F-015, F-025, F-026.)

- [ ] **F-019 — prior-free causal carrier-group search (MYC + new OCT4).** Forward-selection
  channel-group sufficiency/necessity on the internal motif response surviving to
  `main_add_8_relu` (not saturated counts), with whole-layer ablation as the redundancy
  upper bound; report the saturation curve per layer and whether the carrier set relays
  (changes) or persists across depth. Supersedes the committee-prior
  `run_myc_committee_integrator.py` run. (New; builds on F-010, F-014.)

## Read / split existing executed work (needed before those entries are `supported`)

- [x] **Open and split the myc_01–06 notebook outputs (F-018).** DONE 2026-12-07: read the
  executed cells and split into F-020 (distributed/redundant), F-021 (front-loaded detection),
  F-022 (full vs partial first-layer filters), F-023 (writes amplify), F-024 (same profile /
  different sequence), F-025 (profile rises, peaks block 7–8), F-026 (causal readout at block 8).
  F-018 marked superseded.
- [ ] **Read experiment2 executed outputs (F-006).** State the numeric takeaway for
  per-channel sequence preference / saturation mutagenesis; promote from `pending run`.
- [ ] **Read tier2 executed cells (F-013).** Quote joint-vs-additive, pairwise-redundancy,
  conditional-necessity, detect-then-integrate, and suppressor numbers; promote from `pending run`.

## Measurement-method fixes (v2)

- [ ] **Weaker/pooled readout for motif presence & selectivity (F-017).** The full
  33×64 local-tensor readout saturates presence/selectivity at ~1.0 at every layer and so
  cannot localize a transition. Use a pooled or capped-dimensionality readout.
- [ ] **Wider spatial window for motif localization (F-017).** Spatial spread is censored at
  33 bp because the local window is ±16 positions while the receptive field grows to 1041 bp.
  Re-cache a wider window.

## Controls to strengthen the OCT4 old-vs-new comparison

- [ ] **Single-channel + matched-random-channel ablations (F-008).** Current layerwise
  ablation removes a *set* of 5 channels; add single-channel ablations and matched-random-set
  controls before any individual-necessity claim.
- [ ] **Exhaustive-permutation, discovery/validation rerun on the OLD model (F-009).** The
  exhaustive analysis currently exists for the new model only; the old/new comparison stays
  `inconclusive` until the old model gets the same treatment.
- [ ] **Multiple model seeds / folds (F-009).** Channel IDs are not assumed to align across
  independently trained folds; replicate key circuits across folds/seeds.

## New targets / extensions

- [ ] **Profile mining on OCT4 (F-015 on the new OCT4 model).** Needs its own ENCODE OCT4
  peak set; repeat the invariance-mining depth analysis.
- [ ] **SAE at the transition layer.** The project's end goal: train a sparse autoencoder at
  the motif→profile transition (~block 7) and test whether it separates causally selective
  motif vs profile features better than the raw neurons. Only attempt after the causal
  confirmations above. (From the depth-tracing objective; builds on F-014/F-015/F-019.)
- [ ] **CTCF analysis (deferred).** `ENCSR000DMA` CTCF model is downloaded but deferred; do
  not pick an arbitrary CTCF consensus without documenting the PWM→insertion-sequence choice.
