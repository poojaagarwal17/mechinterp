LAUDE.md: BPNet mechanistic interpretability

## Project
- Models (ACTIVE, recent work):
  - `models/encode_bpnet/ENCSR000DLZ_ENCSR490UCL/extracted/fold_0/saved_model/ENCSR000DLZ_split000` | MYC ChIP-seq, ENCODE ENCSR000DLZ (annot ENCSR490UCL), human | fold_0 — SavedModel, 733K, 2023-03-30. Primary single-task model for all Dec notebooks.
  - `bpnet.model.h5` | OCT4, "old" / legacy BPNet (conv1d_1 naming, 1000-bp input) | fold UNVERIFIED — 1.7M, 2025-10-07. Used as `--old-model` in old-vs-new comparisons.
  - `models/oct4_encsr392dga/ENCSR392DGA_split000` | OCT4, "new" ENCODE BPNet, mm10 | split000 — SavedModel, 733K, 2023-04-11.
- Models (present, less used): `models/encode_bpnet/ENCSR000DMA_ENCSR951XAM/.../ENCSR000DMA_split000` | MYC, ENCODE ENCSR000DMA (annot ENCSR951XAM) | folds 0–4 available (fold_0 SavedModel + all folds as .h5/.tar). `models/nanog_encsr779czg/ENCSR779CZG_split000` | NANOG, mm10 | split000 (733K, 2023-04-11). `models/ctcf_encsr362vnf/ENCSR362VNF_split000` | CTCF, mm10 | split000 (733K, 2023-04-11). Both DLZ and DMA MYC experiments ship all 5 chrom folds under `extracted/fold_{0..4}/`; scripts use fold_0 only.
- Data:
  - Genome: MYC → `/oak/stanford/groups/akundaje/projects/variant-scorer-test/GRCh38_no_alt_analysis_set_GCA_000001405.15.fasta` (GRCh38, symlink, exists). Mouse TF models → `/oak/stanford/groups/akundaje/refs/mm10_no_alt_analysis_set_ENCODE.fasta` (2.6G, exists).
  - MYC peaks: `data/ENCSR000DLZ_MYC_IDR_peaks.bed.gz` (260K, 2026-12-03); ENCODE narrowPeak IDR-optimal.
  - MYC bigwigs: `data/encode_myc_profiles/{ENCFF074HJC,ENCFF126WHZ,ENCFF450WIV,ENCFF761ZYP}.bigWig` (64–100M each, 2026-12-03).
  - Mouse nexus peaks: `data/GSM407277{6,7,8,9}_mesc_{oct4,sox2,nanog,klf4}_nexus.idr-optimal-set.narrowPeak(.gz)`; `data/ENCSR362VNF_ctcf_peaks.bed`.
  - Backgrounds (GIA matched pairs): `data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa` (new/2114-bp) + `old_bpnet_backgrounds_1000.fa` (old/1000-bp crops, same centers), mm10-derived; `paired_loci.tsv`, `manifest.json`.
  - Splits: no genomic train/valid/test chrom files in-repo; ENCODE models are pretrained with built-in 5-fold chrom splits (fold_0). Analysis "splits" are background-identity 60/20/20 (discovery/validation/eval) defined in notebooks, not sequence folds.
- Env: ACTIVE = module `py-tensorflow/2.10.0_py39` on `python/3.9.0` + venv `/home/users/poojaa/venvs/bpnet` (TF 2.10, Py 3.9); every recent `.sbatch` uses this (e.g. `run_encode_myc_bpnet.sbatch:16-17`). LEGACY = conda env `/home/groups/akundaje/poojaa/envs/bpnet` (Py 3.7, `kundajelab/bpnet`, Jupyter kernel "BPNet (Python 3.7)") for `bpnet-gc-background` tooling (`install_bpnet_env.sbatch`).
- Conventions:
  - One-hot: `ACGT` (A=0,C=1,G=2,T=3); `BASES="ACGT"` (analyze_encode_myc_bpnet.py:23) and README.txt.
  - Lengths: input 2114 bp, profile output 1000 bp × 2 strands + scalar logcounts (README.txt; run_profile_mining.py:41). Old BPNet uses 1000-bp input.
  - Model inputs (ENCODE SavedModel): `sequence` + `counts_bias_input_0` (N,2) + `profile_bias_input_0` (N,1000,2); biases passed as zeros (README.txt).
  - Genome build: MYC = GRCh38/hg38; OCT4/NANOG/SOX2/KLF4/CTCF = mm10.
  - Coordinates: peaks are 0-based BED/narrowPeak; motif inserted at center — index 1057 in 2114-bp input, 500 in 1000-bp input (paired_bpnet_backgrounds/README.md).
  - Standard chroms for peak sampling: chr1–22, chrX, chrY (run_profile_mining.py:40).

Start each session by reading `HANDOFF.md`, then `FINDINGS.md`.

## Rules
1. **Notebooks, not scripts.** Name them `notebooks/NN_topic.ipynb`. Cell order: header (question, model, findings it builds on) → setup → one helper cell (helpers shared across notebooks go in `src/`) → small finding sections. Each finding section has: question, method, citation, and expected result → compute → plot → "Result:" markdown.
2. **Clear figures.** The title states the takeaway. Label axes with units, show n, and say what the error bars are. Plot the control next to the effect. Use colorblind-safe colors, and give each motif one color in every notebook (`src/style.py`). Save PNG+PDF to `figures/NN_topic/`.
3. **Evidence only.** Never assume. Build only on findings already in FINDINGS.md, cited by ID. You can't see output until I run the notebook, so a result stays `pending run` until you've read the executed output. Every claim needs a control (shuffled sequences, random directions, randomized-weights model, other folds). Report effect size and uncertainty. Flag contradictions with earlier findings.
4. **Compute in the notebook, cache, don't repeat.** No separate compute scripts, unless loading another notebook's cache. Cache to `cache/NN_topic/` with load-if-exists, plus a sidecar `.json` (model, params, inputs, source notebook). Check `cache/` before recomputing. Fix seeds.
5. **Jobs.** By default, write the notebook and I'll run it. Only submit heavy jobs, with `sbatch -p akundaje,owners`. `owners` is preemptible, so checkpoint and use `--requeue`. Log job IDs in HANDOFF.md.
6. **FINDINGS.md.** Log every finding, negative or inconclusive ones included. Fields: ID (F-NNN), claim, status (supported/negative/inconclusive/pending run/superseded), date, model + head (profile/counts) + fold, method + citation, evidence (the numbers, plus paths to notebook/figure/cache), controls, builds on, caveats. Never remove an entry: mark it superseded instead.
7. **HANDOFF.md.** Keep it under ~100 lines: current state (one line per finding), in progress (notebooks waiting to run, job IDs), next steps, dead ends, gotchas, cache index. Update it after each chunk of work.
8. **Never delete without permission, even in auto mode.** No rm, no overwriting files or cells, no destructive git, no scancel. Write a `_v2` or ask instead.
9. **Defensible methods.** Use established methods, and cite the paper that introduced each in FINDINGS.md. Never invent a citation: write `citation needed`. Explain each method in plain language, including what it can't show. Attributions are hypotheses, so back mechanistic claims with interventions (ablation, patching, motif insertion). Always say which head and which reverse-complement handling you used.
10. If unsure, ask. Commit after each notebook or finding.
