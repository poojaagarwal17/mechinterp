# Research plan: tracing motif information into profile representations

## Central objective

Identify where BPNet transforms relatively explicit sequence-motif representations into distributed representations of output-profile shape and total signal, and determine whether multiple motif and profile features become mixed within the same activation dimensions.

The purpose of this work is to select a scientifically justified layer for sparse-autoencoder analysis. The SAE should target a representation where feature mixing has been demonstrated, rather than simply a layer with strong motif responsiveness.

## Current evidence

### OCT4

The existing paired-insertion experiments identify specific first-layer filters that distinguish OCT4 from 100 composition-matched, Hamming-distance greater than 3 scrambles.

- Old multitask BPNet has a particularly dominant first-layer OCT4 candidate: `conv1d_1`, channel 17.
- New BPNet distributes early OCT4 responsiveness across several filters, including channels 57, 36, 8, 13, and 29, depending on whether raw effect or scramble specificity is emphasized.
- Filter-weight comparisons indicate that some first-layer filters resemble the full motif or reverse complement, whereas others may encode partial or spacing-preserving motif features.

This establishes plausible motif entry points. It does not establish where OCT4 becomes profile information.

### MYC

The ENCSR000DLZ MYC BPNet fold-0 screen used the canonical `CACGTG` E-box, 100 paired backgrounds, and 100 unique composition-matched scrambles.

- Strong early detectors include `main_conv_0` channels 41 and 58 and `main_conv_0_relu` channel 56.
- The strongest four-metric consensus responses occur later, especially around residual blocks 5–8.
- Examples include `main_add_5_relu` channels 4 and 23, `main_add_7` channel 57, `main_dil_conv_7` channel 46, and `main_add_8_relu` channel 42.

This pattern is consistent with early motif detection followed by downstream integration or amplification. It does not yet distinguish motif identity, profile shape, signal magnitude, or generic activation amplification.

## Scientific questions

The depth-tracing experiments must answer the following questions.

### 1. Where does motif identity first become decodable?

- Which first-layer filters respond to the intact motif rather than nucleotide composition or common submotifs?
- Does motif identity appear before or after the first ReLU?
- Is the representation localized to one or two filters, or distributed across several channels?
- Do the same detectors generalize across backgrounds, motif positions, and orientations?

### 2. How does motif information change with depth?

- Does held-out motif decoding remain high, decline, or become more distributed?
- Does the representation become invariant to motif position and orientation?
- Are full motifs distinguished from partial or disrupted motifs?
- Does motif information persist in the same activation subspace, or rotate into new directions?
- Are apparent increases in raw activation simply caused by changing layer scales?

### 3. What do the strong middle and late responses encode?

For the MYC candidates in blocks 5–8, and analogous OCT4 candidates:

- Do they still distinguish the real motif from matched scrambles?
- Can they distinguish MYC from other motifs?
- Are they primarily correlated with predicted total counts?
- Are they correlated with particular profile shapes, such as strand asymmetry, peak width, displacement, shoulders, or bimodality?
- Do they respond to motifs that produce similar output profiles even when the motif identities differ?
- Do they respond to motif pairs or spacing configurations more strongly than isolated motifs?

### 4. Where does profile information emerge?

- At what layer can normalized output-profile shape be predicted above baseline?
- Does count information emerge earlier or later than profile-shape information?
- Which profile principal components become decodable first?
- Does the motif identity curve decline or plateau as profile prediction rises?
- Is there a short transition interval, or a gradual change across several residual blocks?

### 5. Are motif and profile features actually mixed?

- Are motif and profile probe coefficients supported by the same channels?
- Do their coefficient subspaces have unusually small principal angles compared with random controls?
- Can more separable biological features be decoded than there are apparently dedicated activation directions?
- Does ablating a motif-responsive channel damage several distinct motif or profile outputs?
- Can different motifs be separated within a shared responsive channel subset?
- Does mixing increase with depth even when overall activation scale is controlled?

### 6. Is the mixed representation causally used?

- Does patching motif activations with matched-scramble activations remove the expected output profile?
- Does the reverse patch restore the profile?
- Does removing the motif-probe subspace selectively remove motif identity or also disrupt profile shape?
- Does removing the profile subspace preserve motif decoding while changing the output profile?
- Are these effects stronger than dimension- and norm-matched random subspace interventions?

### 7. Would an SAE improve the representation?

- Does the SAE recover reproducible sparse features across random seeds?
- Are the sparse features purer for motif identity, orientation, spacing, count, or profile shape than raw neurons or PCA directions?
- Can one sparse feature be intervened on without damaging unrelated motif/profile outputs?
- Does replacing the original activation with its SAE reconstruction preserve model performance?
- Does the SAE reveal separable features inside activation dimensions that previously produced coupled ablation effects?

## Experimental design

## Phase 1: Controlled factorial sequence panel

Use paired genomic backgrounds so every intervention is compared within the same sequence context.

The initial old-multitask-model panel should contain:

- OCT4, SOX2, NANOG, and KLF4 motifs.
- Their reverse complements.
- Composition-matched distant scrambles.
- Predetermined motif-disrupting variants.
- Several insertion positions around the center.
- A later extension containing motif pairs with controlled spacing and orientation.

For the single-task MYC model, include:

- Canonical MYC E-box `CACGTG`.
- Composition-matched distant scrambles.
- Single-base disruptions at each position.
- Alternative E-boxes and related motifs.
- Forward and reverse orientations.
- Several positions.
- MYC motif pairs and selected partner motifs as a later extension.

Split by genomic background, not by derived sequence. A reasonable fixed split is:

```text
60 training backgrounds
20 validation backgrounds
20 final test backgrounds
```

All variants, positions, and motifs derived from a background must remain in its assigned split.

## Phase 2: Position-resolved activation extraction

Extract representations from all relevant architectural states:

```text
first convolution
post-ReLU
dilated convolution
residual addition
post-ReLU
...
profile head and counts head
```

For each state, preserve:

- The local position-by-channel tensor around the insertion.
- A wider context tensor covering the effective receptive field.
- A globally pooled channel vector.
- Exact input-to-activation coordinate mapping.
- Receptive-field size.
- Model-predicted profile and total counts.

Do not rely only on motif-window means. A narrow motif detector, spatial displacement, and an emerging profile shape can be erased by premature averaging.

## Phase 3: Depth-wise motif probes

At every layer, fit regularized linear probes for:

- Motif versus matched scramble.
- Multiclass motif identity.
- Orientation.
- Insertion position.
- Intact versus partial/disrupted motif.
- Motif-pair spacing and orientation when that panel is added.

Fit feature standardization and probes only on the training backgrounds. Choose regularization on validation backgrounds and report the final test performance once.

Report:

- AUROC and average precision for binary tasks.
- Macro one-versus-rest AUROC and balanced accuracy for motif identity.
- Cross-generalization to unseen positions and orientations.
- Label-permutation baselines.
- Dimensionality-matched random-projection baselines.

Use linear probes as the primary measurement. Nonlinear probes may be included as a secondary diagnostic of information that is present but not linearly accessible.

## Phase 4: Depth-wise profile probes

For every inserted sequence, calculate paired output changes:

```text
inserted-sequence output − unmodified-background output
```

Separate:

- Total log-count change.
- Profile shape normalized to constant total signal.

Fit PCA to training-set profile-shape differences only. Retain enough components to explain approximately 90–95% of training variance. Interpret components when possible, but do not require every component to have a simple visual label.

At each layer, fit ridge probes for:

- Log-count difference.
- Each profile principal-component score.
- The complete normalized profile.

Report held-out R-squared, correlation, profile correlation, and normalized reconstruction error.

## Phase 5: Identify the motif-to-profile transition

Create a single depth-wise summary figure containing:

- Motif-identity decoding.
- Orientation and position decoding.
- Count prediction.
- Profile-shape prediction.
- Effective dimensionality of motif information.
- Effective dimensionality of profile information.

Align different model architectures by receptive-field size and architectural stage rather than only by layer number.

A candidate transition layer should satisfy a predefined rule:

1. Motif identity remains clearly above held-out baselines.
2. Profile-shape prediction has risen substantially.
3. Motif and profile information is distributed across multiple dimensions.
4. Motif and profile subspaces overlap beyond random controls.

Do not select a transition layer solely because it has the largest raw motif response.

## Phase 6: Quantify mixing and superposition

For each layer, construct probe subspaces for motif and profile targets and calculate:

- Overlap among high-weight channels.
- Cosine similarity between compatible probe directions.
- Principal angles between motif and profile subspaces.
- Effective rank and participation ratio.
- Number of separable targets decoded above baseline.

Keep motif information, profile information, and subspace overlap visible separately. A composite mixing score may be used secondarily:

```text
mixing score = motif information × profile information × subspace overlap
```

At the channel level, construct a response fingerprint across motifs, mutations, positions, orientations, profile components, and counts. Candidate mixed channels should respond reproducibly to multiple separable targets after controlling for total activation magnitude.

## Phase 7: Causal transition-layer tests

For the top one or two transition layers:

1. Run paired motif and scramble sequences.
2. Patch motif activations with scramble activations.
3. Patch scramble activations with motif activations.
4. Patch or remove the motif-probe subspace.
5. Patch or remove the profile-probe subspace.
6. Compare with random subspaces matched for dimension and activation norm.

Measure paired changes in:

- Motif-specific output profiles.
- Profile principal components.
- Strand-specific shape.
- Total counts.
- Unrelated task outputs in the multitask model.

Bootstrap genomic backgrounds to obtain confidence intervals.

## Phase 8: SAE experiment

Train the SAE only after a transition layer has passed the decoding, overlap, and causal tests.

Train on either:

- The complete activation vector of the transition layer, or
- A prespecified mixed subspace/channel subset.

Do not train an SAE independently on a single scalar neuron.

Compare the SAE with:

- Raw neurons.
- PCA.
- ICA or another linear sparse baseline.
- Random directions.

Evaluate:

- Activation reconstruction.
- Preservation of downstream model predictions.
- Feature sparsity and stability.
- Motif/profile feature purity.
- Causal selectivity of feature activation and ablation.

## Initial implementation milestone

Begin with an end-to-end pilot that is small enough to debug:

- Old multitask BPNet.
- OCT4, SOX2, NANOG, KLF4, and their matched scrambles.
- Forward orientation.
- Central insertion only.
- 100 backgrounds split 60/20/20.
- Residual-add and post-ReLU states.
- Multiclass motif-identity probe.
- Count probe.
- Profile-PCA probes.

The milestone output is a depth-wise plot of motif identity, count information, and profile-shape information with held-out baselines.

After validating the pipeline, add orientations, positions, mutations, and motif pairs without recomputing completed conditions.

## Decision points

Before moving to an SAE, answer these questions explicitly:

1. Which layer interval shows the clearest motif-to-profile transition?
2. Does the result replicate across background splits and model folds?
3. Is the transition based on profile shape rather than only total counts?
4. Are motif and profile directions genuinely overlapping rather than merely coexisting in separate channel groups?
5. Does causal patching confirm that the candidate layer mediates the output transformation?
6. Are raw-neuron interventions insufficiently selective in a way that an SAE could plausibly improve?

If the answers to questions 4–6 are negative, there is not yet a demonstrated superposition problem for an SAE to fix.

