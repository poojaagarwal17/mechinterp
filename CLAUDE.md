LAUDE.md: BPNet mechanistic interpretability

## Project
- Models: <!-- path | TF/assay | fold -->
- Data: <!-- genome, peaks, bigwigs, splits -->
- Env: <!-- conda env -->
- Conventions: <!-- one-hot order, input/output length, genome build, coordinate base -->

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
