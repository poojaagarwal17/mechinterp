#!/usr/bin/env python3
"""Build the four Tier-2 notebooks (run each on a GPU node). One question each."""
import nbformat as nbf

HEADER = r"""
import tier2_ablation as t2
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from IPython.display import Image, display
OUT = Path("/scratch/users/poojaa/interpretability/results/tier2"); OUT.mkdir(parents=True, exist_ok=True)
ctx = t2.setup("new", n_bg=100, batch=16)
print(f"new BPNet: motif_gain={ctx['gain']:.4f} (predicted OCT4 counts, motif - background)")
"""


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def md(t): return nbf.v4.new_markdown_cell(t.strip("\n"))
def code(t): return nbf.v4.new_code_cell(t.strip("\n"))


# ---------------------------------------------------------------- NB1
nb1 = notebook([
    md(r"""
# Tier 2.1 — Is the OCT4 committee additive, and does it explain the whole signal?

**One question:** the new model has no dominant OCT4 channel; the causal work is split across
`{8, 1, 63, 13, 3}`. If we mean-ablate them **jointly**, how much of the motif-induced OCT4
signal disappears, and is the joint effect the **sum** of the single-channel effects (independent)
or **less** (redundant / overlapping)?  Run on a GPU node.
"""),
    code(HEADER),
    code(r"""
C = [8, 1, 63, 13, 3]                       # the causal committee (single-channel frac >= ~0.35)
singles = {c: t2.frac_removed(ctx, [c]) for c in C}
order = sorted(C, key=lambda c: -singles[c])
cumulative = [t2.frac_removed(ctx, order[:k]) for k in range(1, len(order) + 1)]
sum_singles, joint = sum(singles.values()), cumulative[-1]
print("single effects:", {c: round(v, 3) for c, v in singles.items()})
print(f"sum of singles = {sum_singles:.3f}   joint ablation = {joint:.3f}")
"""),
    code(r"""
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.bar(["sum of\nsingles", "joint\nablation"], [sum_singles, joint], color=["#88aadd", "#cc6677"])
a.axhline(1.0, color="grey", ls=":", lw=1); a.set_ylabel("fraction of motif OCT4 signal removed")
a.set_title("additive? (sum vs joint)")
b.plot(range(1, len(order) + 1), cumulative, "o-", color="#cc6677")
b.axhline(1.0, color="grey", ls=":", lw=1)
b.set_xticks(range(1, len(order) + 1)); b.set_xticklabels([f"+ch{c}" for c in order])
b.set_xlabel("channels ablated (greedy, strongest first)"); b.set_ylabel("cumulative fraction removed")
b.set_title("cumulative coverage")
fig.tight_layout(); fig.savefig(OUT / "t2_1_joint_vs_additive.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t2_1_joint_vs_additive.png")))
"""),
    md(r"""
**How to read it.** If *joint < sum of singles*, the channels overlap (redundant) — each one's
single effect double-counts shared work. If the cumulative curve **plateaus near 1.0**, this
committee accounts for essentially the whole OCT4 signal; if it overshoots 1.0, the channels are
individually "more than necessary" because other channels oppose them (expected when the net gain
is small). Either way this says whether OCT4 in the new model is a *few-channel* phenomenon.
"""),
])

# ---------------------------------------------------------------- NB2
nb2 = notebook([
    md(r"""
# Tier 2.2 — Which channels are redundant with each other?

**One question:** for every pair, is the joint ablation effect the **sum** of the two single
effects (independent) or **less** (they share the work = redundant)? The interaction
`joint(i,j) − frac(i) − frac(j)` is negative for redundancy, ~0 for independence, positive for
synergy. Run on a GPU node.
"""),
    code(HEADER),
    code(r"""
S = [8, 1, 63, 13, 57]                      # committee + ch57 (specific but not causal)
single = {c: t2.frac_removed(ctx, [c]) for c in S}
inter = pd.DataFrame(np.nan, index=S, columns=S, dtype=float)
for i, a in enumerate(S):
    inter.loc[a, a] = single[a]             # diagonal = single effect
    for b in S[i + 1:]:
        j = t2.frac_removed(ctx, [a, b])
        inter.loc[a, b] = inter.loc[b, a] = j - single[a] - single[b]
print("single effects:", {c: round(v, 3) for c, v in single.items()})
display(inter.round(3))
"""),
    code(r"""
fig, ax = plt.subplots(figsize=(6.5, 5.5))
M = inter.to_numpy(); lim = np.nanmax(np.abs(M))
im = ax.imshow(M, cmap="coolwarm", vmin=-lim, vmax=lim)
ax.set_xticks(range(len(S))); ax.set_xticklabels([f"ch{c}" for c in S])
ax.set_yticks(range(len(S))); ax.set_yticklabels([f"ch{c}" for c in S])
for i in range(len(S)):
    for j in range(len(S)):
        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("diagonal = single effect;  off-diagonal = pair interaction\n(blue = redundant, red = synergistic)")
fig.colorbar(im, ax=ax, fraction=0.045)
fig.tight_layout(); fig.savefig(OUT / "t2_2_pairwise_redundancy.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t2_2_pairwise_redundancy.png")))
"""),
    md(r"""
**How to read it.** Strongly **negative** off-diagonal cells mark pairs that do overlapping work:
knocking out both is barely worse than the sum implies, because each already covers part of the
other's job. Cells near **zero** are independent detectors. This tells you whether the committee is
true division-of-labour (independent) or a redundant backup set.
"""),
])

# ---------------------------------------------------------------- NB3
nb3 = notebook([
    md(r"""
# Tier 2.3 — Is ch57 a redundant backup (necessary only once the committee is gone)?

**One question:** ch57 is OCT4-specific and the 6-method consensus pick, yet ablating it alone does
**nothing** (frac ≈ −0.24). Is it inert, or a **backup** masked by redundancy — i.e. does it become
necessary only after the main committee `{8,1,63,13}` is already ablated? We compare each channel's
marginal effect **alone** vs its marginal effect **on top of the committee-ablated state**.
Run on a GPU node.
"""),
    code(HEADER),
    code(r"""
COMMITTEE = [8, 1, 63, 13]
base_committee = t2.frac_removed(ctx, COMMITTEE)
test = [57, 18, 30]                         # specific / weight-only, non-causal alone
rows = []
for c in test:
    alone = t2.frac_removed(ctx, [c])
    conditional = t2.frac_removed(ctx, COMMITTEE + [c]) - base_committee
    rows.append(dict(channel=c, marginal_alone=alone, marginal_given_committee_ablated=conditional))
df = pd.DataFrame(rows)
print(f"committee {{8,1,63,13}} joint frac = {base_committee:.3f}")
display(df.round(3))
"""),
    code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(df))
ax.bar(x - 0.2, df.marginal_alone, 0.4, label="alone", color="#88aadd")
ax.bar(x + 0.2, df.marginal_given_committee_ablated, 0.4, label="after committee ablated", color="#cc6677")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"ch{c}" for c in df.channel])
ax.set_ylabel("marginal fraction of OCT4 signal removed")
ax.set_title("conditional necessity: does the channel matter once the committee is gone?")
ax.legend(); fig.tight_layout()
fig.savefig(OUT / "t2_3_conditional_necessity.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t2_3_conditional_necessity.png")))
"""),
    md(r"""
**How to read it.** If a channel's *conditional* marginal (red) is clearly **positive and larger**
than its *alone* marginal (blue ≈ 0), it is a **redundant backup** — it does carry OCT4 information
but is masked while the main committee is intact. If both bars are ≈ 0 (or negative), the channel is
genuinely **not used** for the OCT4 output despite being activation-specific — the sharpest possible
statement of "specific ≠ causal".
"""),
])

# ---------------------------------------------------------------- NB4
nb4 = notebook([
    md(r"""
# Tier 2.4 — Does the deep integrator (ch46) draw its OCT4 signal from the first-layer detectors?

**One question:** `main_add_7` ch46 is the new model's dominant *deep* OCT4 response but has no
first-layer weight match — it looks like an integrator. If we mean-ablate the first-layer committee
`{8,1,63,13}`, does ch46's OCT4 response **collapse**? And does ablating non-detector control channels
leave it intact? Run on a GPU node.
"""),
    code(HEADER),
    code(r"""
COMMITTEE = [8, 1, 63, 13]
CONTROL = [35, 36, 41]                       # non-detector first-layer channels (causal ~0/neg)
base = t2.deep_response_after_ablation(ctx, [])
committee = t2.deep_response_after_ablation(ctx, COMMITTEE)
control = t2.deep_response_after_ablation(ctx, CONTROL)
per_member = {c: t2.deep_response_after_ablation(ctx, [c]) for c in COMMITTEE}
print(f"ch46 motif response  baseline={base:.3f}  committee-ablated={committee:.3f} "
      f"({100*(1-committee/base):.0f}% collapse)  control-ablated={control:.3f}")
print("after ablating each member singly:", {c: round(v, 3) for c, v in per_member.items()})
"""),
    code(r"""
labels = ["baseline"] + [f"−ch{c}" for c in COMMITTEE] + ["−committee", "−control"]
vals = [base] + [per_member[c] for c in COMMITTEE] + [committee, control]
colors = ["#444"] + ["#88aadd"] * len(COMMITTEE) + ["#cc6677", "#44aa77"]
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(labels, vals, color=colors)
ax.axhline(base, color="grey", ls=":", lw=1)
ax.set_ylabel("ch46 OCT4 response at main_add_7\n(motif − background, window mean)")
ax.set_title("where does the deep integrator's OCT4 signal come from?")
fig.tight_layout(); fig.savefig(OUT / "t2_4_detect_then_integrate.png", dpi=130, bbox_inches="tight")
plt.close(fig); display(Image(filename=str(OUT / "t2_4_detect_then_integrate.png")))
"""),
    md(r"""
**How to read it.** If **−committee** drops ch46's OCT4 response to ≈ 0 while **−control** leaves it
at baseline, the deep integrator's OCT4 signal is built *entirely* from the first-layer detectors —
direct evidence for a **detect-then-integrate** architecture. The single-member bars show how much
each first-layer detector feeds ch46 (i.e. which detector the integrator relies on most).
"""),
])

for name, nb in [("tier2_1_joint_vs_additive", nb1),
                 ("tier2_2_pairwise_redundancy", nb2),
                 ("tier2_3_conditional_necessity", nb3),
                 ("tier2_4_detect_then_integrate", nb4)]:
    with open(f"{name}.ipynb", "w") as f:
        nbf.write(nb, f)
    print("wrote", f"{name}.ipynb")
