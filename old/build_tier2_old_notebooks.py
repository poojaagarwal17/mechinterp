#!/usr/bin/env python3
"""Old-model extension of the Tier-2 circuit analysis (run each on a GPU node)."""
import nbformat as nbf

HEADER = r"""
import tier2_ablation as t2
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from IPython.display import Image, display
OUT = Path("/scratch/users/poojaa/interpretability/results/tier2"); OUT.mkdir(parents=True, exist_ok=True)
ctx = t2.setup("old", n_bg=100, batch=16)
print(f"old BPNet: motif_gain={ctx['gain']:.4f} (predicted OCT4 counts, motif - background)")
"""


def nb(cells):
    n = nbf.v4.new_notebook(); n["cells"] = cells
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n
def md(t): return nbf.v4.new_markdown_cell(t.strip("\n"))
def code(t): return nbf.v4.new_code_cell(t.strip("\n"))

# ---- OLD 1: additivity ----
old1 = nb([
    md(r"""
# Tier 2 (old) .1 — Is the old-model OCT4 committee additive?

**One question.** The weight view said old = one filter (ch17). But *causally* several channels
scored positive (ch17, 8, 33, 25, 38). Is OCT4 really concentrated in ch17, or do these share the
work? Ablate `{17,8,33,25,38}` singly vs jointly. Run on a GPU node.
"""),
    code(HEADER),
    code(r"""
C = [17, 8, 33, 25, 38]
singles = {c: t2.frac_removed(ctx, [c]) for c in C}
order = sorted(C, key=lambda c: -singles[c])
cumulative = [t2.frac_removed(ctx, order[:k]) for k in range(1, len(order) + 1)]
sum_singles, joint = sum(singles.values()), cumulative[-1]
print("single effects:", {c: round(v, 3) for c, v in singles.items()})
print(f"sum of singles = {sum_singles:.3f}   joint = {joint:.3f}")
"""),
    code(r"""
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.bar(["sum of\nsingles", "joint"], [sum_singles, joint], color=["#88aadd", "#cc6677"])
a.axhline(1.0, color="grey", ls=":"); a.set_ylabel("fraction of OCT4 signal removed"); a.set_title("additive?")
a.bar([0], [singles[17]], color="#aa3355", width=0.0)  # keep layout
b.plot(range(1, len(order) + 1), cumulative, "o-", color="#cc6677")
b.axhline(1.0, color="grey", ls=":")
b.set_xticks(range(1, len(order) + 1)); b.set_xticklabels([f"+ch{c}" for c in order])
b.set_xlabel("channels ablated (strongest first)"); b.set_ylabel("cumulative fraction"); b.set_title("cumulative coverage")
fig.tight_layout(); fig.savefig(OUT / "t2_old_1_additivity.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t2_old_1_additivity.png")))
"""),
    md(r"""
**Read.** If ch17's single bar alone ≈ the joint, the old model really is ch17-dominated (supporting
cast redundant). If the cumulative keeps climbing past ch17, the old model also recruits a committee —
just anchored by one dominant filter, unlike the new model's flat committee.
"""),
])

# ---- OLD 2: source tracing (residual carry vs integration) ----
old2 = nb([
    md(r"""
# Tier 2 (old) .2 — Where do the old model's deep OCT4 carriers come from?

**One question.** In the new model a *non-detector* deep channel (ch46) integrates a distributed
first-layer committee. The old model's deep OCT4 signal sits in **ch17 of the residual stream**
(add_1–add_8) and then **recodes to ch50 at the final add_9**. Do both deep carriers trace back to a
single first-layer source (ch17 — residual carry), or do they integrate several first-layer channels
like the new model? Ablate each first-layer detector and watch the two deep carriers. Run on a GPU node.
"""),
    code(HEADER),
    code(r"""
FEEDERS = [17, 8, 33, 60]                 # candidate first-layer sources
READOUTS = [("add_7", 17), ("add_9", 50)] # residual-carried ch17; late-emergent ch50
rows = []
for dl, dc in READOUTS:
    base = t2.deep_response_after_ablation(ctx, [], deep_layer=dl, deep_channel=dc)
    r = {"deep": f"{dl}:ch{dc}", "baseline": base}
    for f in FEEDERS:
        r[f"-ch{f}"] = t2.deep_response_after_ablation(ctx, [f], deep_layer=dl, deep_channel=dc)
    r["-[17,8,33]"] = t2.deep_response_after_ablation(ctx, [17, 8, 33], deep_layer=dl, deep_channel=dc)
    rows.append(r)
df = pd.DataFrame(rows).set_index("deep")
display(df.round(3))
print("fraction of each deep carrier's OCT4 response remaining after single-feeder ablation:")
display((df.div(df.baseline, axis=0)).round(2))
"""),
    code(r"""
fig, ax = plt.subplots(figsize=(10, 4))
conds = ["baseline"] + [f"-ch{f}" for f in [17, 8, 33, 60]] + ["-[17,8,33]"]
x = np.arange(len(conds)); w = 0.38
for i, dl in enumerate(df.index):
    ax.bar(x + (i - 0.5) * w, [df.loc[dl, c] for c in conds], w, label=dl)
ax.set_xticks(x); ax.set_xticklabels(conds)
ax.set_ylabel("deep OCT4 response (motif - background, window mean)")
ax.set_title("old BPNet: do the deep OCT4 carriers trace to a single first-layer source?")
ax.legend(); fig.tight_layout()
fig.savefig(OUT / "t2_old_2_source_tracing.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t2_old_2_source_tracing.png")))
"""),
    md(r"""
**Read.** If ablating **ch17 alone** collapses both deep carriers (add_7:ch17 and add_9:ch50) to ≈0
while ch8/ch33/ch60 barely move them, the old model is a **single-source, residual-carry + recode**
circuit: ch17 detects OCT4 and its signal is propagated and relabelled downstream. Contrast with the
new model, where no single first-layer channel dominates the deep integrator (ch46) — that is the
concrete old-vs-new architectural difference.
"""),
])

for name, n in [("tier2_old_1_additivity", old1), ("tier2_old_2_source_tracing", old2)]:
    with open(f"{name}.ipynb", "w") as f:
        nbf.write(n, f)
    print("wrote", f"{name}.ipynb")
