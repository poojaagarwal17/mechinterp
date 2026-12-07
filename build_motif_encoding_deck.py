#!/usr/bin/env python3
"""Build the 'where motifs are encoded in single-task BPNet' PowerPoint (MYC + new OCT4).
Only defensible findings; MYC-led, OCT4 where we have it. Generates a circuit figure
from the committee/integrator run, then assembles the .pptx."""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path("/scratch/users/poojaa/interpretability")
CI = ROOT / "results/myc_committee_integrator"
FIG = ROOT / "results/myc_committee_integrator/circuit_figure.png"
OUT_PPTX = ROOT / "motif_encoding_single_task_bpnet.pptx"

NAVY = RGBColor(0x1F, 0x2A, 0x44); RED = RGBColor(0xC0, 0x39, 0x2B)
GRAY = RGBColor(0x55, 0x55, 0x55); BLACK = RGBColor(0x20, 0x20, 0x20)

LAYER_ORDER = ['main_conv_0','main_conv_0_relu','main_dil_conv_1','main_add_1','main_add_1_relu',
 'main_dil_conv_2','main_add_2','main_add_2_relu','main_dil_conv_3','main_add_3','main_add_3_relu',
 'main_dil_conv_4','main_add_4','main_add_4_relu','main_dil_conv_5','main_add_5','main_add_5_relu',
 'main_dil_conv_6','main_add_6','main_add_6_relu','main_dil_conv_7','main_add_7','main_add_7_relu',
 'main_dil_conv_8','main_add_8','main_add_8_relu']


def make_circuit_figure():
    red = pd.read_csv(CI / "committee_redundancy.csv")
    tr = pd.read_csv(CI / "conditional_tracing.csv")
    cand = pd.read_csv(CI / "integrator_candidates.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    # Panel 1: committee redundancy
    s = red[red.k == 1].set_index("subset")["downstream_motif_removed"]
    vals = [s.loc["53"], s.loc["56"], s.loc["46"], float(red[red.k == 3]["downstream_motif_removed"].iloc[0])]
    cols = ["0.6", "0.6", "0.6", RED.__str__() and "#C0392B"]
    ax[0].bar(["ch53", "ch56", "ch46", "joint\n{53,56,46}"], vals, color=["0.6", "0.6", "0.6", "#C0392B"])
    ax[0].axhline(s.sum(), ls="--", color="k", lw=1, label=f"sum of singles = {s.sum():.2f}")
    ax[0].set_ylabel("downstream motif response removed")
    ax[0].set_title("conv_0 committee: redundant,\nnot additive (ch53 = hub)", fontsize=11)
    ax[0].legend(fontsize=8)

    # Panel 2: inherited fraction, top deep channels
    top = tr.head(10).iloc[::-1]
    labels = [f"{r.layer.replace('main_','')}:{int(r.channel)}" for _, r in top.iterrows()]
    ax[1].barh(range(len(top)), top.inherited_frac_committee, color="#C0392B")
    ax[1].set_yticks(range(len(top))); ax[1].set_yticklabels(labels, fontsize=8)
    ax[1].axvline(1.0, color="k", lw=0.6)
    ax[1].set_xlabel("fraction of motif response inherited\nfrom conv_0 committee")
    ax[1].set_title("Deep motif response is ~90%\ninherited from the committee", fontsize=11)

    # Panel 3: carrier relay across depth
    piv = cand.pivot_table(index="layer", columns="channel", values="baseline_motif_response")
    x = range(len(LAYER_ORDER))
    for ch, c in [(16, "tab:green"), (23, "tab:blue"), (57, "#C0392B")]:
        y = [piv.loc[L, ch] if (L in piv.index and ch in piv.columns) else np.nan for L in LAYER_ORDER]
        ax[2].plot(x, y, "-o", ms=3, color=c, label=f"ch{ch}")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_xticks(range(0, len(LAYER_ORDER), 3))
    ax[2].set_xticklabels([LAYER_ORDER[i].replace("main_", "") for i in range(0, len(LAYER_ORDER), 3)],
                          rotation=45, ha="right", fontsize=7)
    ax[2].set_ylabel("motif response (motif - background)")
    ax[2].set_title("Carrier relays with depth:\ncomposition 16 -> 23 -> 57 (peak add_7)", fontsize=11)
    ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG, dpi=150); plt.close(fig)


# ---- pptx helpers ----
def add_title_slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(2.0))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = "Where motifs are encoded in single-task BPNet"
    r.font.size = Pt(34); r.font.bold = True; r.font.color.rgb = NAVY
    p2 = tf.add_paragraph(); r2 = p2.add_run()
    r2.text = "A causal dissection of the MYC (CACGTG) and OCT4 (ATGCAAAT) single-task models"
    r2.font.size = Pt(18); r2.font.color.rgb = GRAY
    sub = s.shapes.add_textbox(Inches(0.8), Inches(4.3), Inches(11.7), Inches(1.2))
    tfx = sub.text_frame; tfx.word_wrap = True
    for t in ["Defensible findings only - MYC verified this session; OCT4 from prior project records.",
              "2026-12-07"]:
        pp = tfx.add_paragraph(); rr = pp.add_run(); rr.text = t
        rr.font.size = Pt(13); rr.font.color.rgb = GRAY


def add_slide(prs, title, bullets, img=None, img_rect=None, body_rect=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9))
    tf = tb.text_frame; tf.word_wrap = True
    r = tf.paragraphs[0].add_run(); r.text = title
    r.font.size = Pt(26); r.font.bold = True; r.font.color.rgb = NAVY
    # accent bar
    line = s.shapes.add_textbox(Inches(0.6), Inches(1.15), Inches(12.1), Inches(0.05))
    line.fill if False else None
    br = body_rect or (Inches(0.7), Inches(1.4), Inches(12.0), Inches(5.6))
    body = s.shapes.add_textbox(*br); btf = body.text_frame; btf.word_wrap = True
    for i, (text, lvl) in enumerate(bullets):
        p = btf.paragraphs[0] if i == 0 else btf.add_paragraph()
        p.level = lvl
        run = p.add_run()
        bullet = ("• " if lvl == 0 else "– ") + text
        run.text = bullet
        run.font.size = Pt(16 - 2 * lvl)
        run.font.color.rgb = BLACK if lvl == 0 else GRAY
        if text.endswith(":") or text.startswith("MYC") or text.startswith("OCT4") or text.startswith("Takeaway"):
            run.font.bold = (lvl == 0)
        p.space_after = Pt(5)
    if img and Path(img).exists():
        s.shapes.add_picture(str(img), *(img_rect or (Inches(0.7), Inches(4.2), Inches(12.0), Inches(3.1))))
    return s


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)

    add_title_slide(prs)

    add_slide(prs, "Question & approach", [
        ("Question: where, and how, are TF motifs encoded in single-task BPNet?", 0),
        ("Two matched systems:", 0),
        ("MYC - E-box CACGTG, a compact palindromic motif", 1),
        ("OCT4 - octamer ATGCAAAT, a bipartite POU motif (two half-sites on a flexible linker)", 1),
        ("Three complementary lenses:", 0),
        ("Read first-layer convolution filters directly (weights)", 1),
        ("Causal mean-ablation of channels/blocks (replace activation with its background mean; rebuild graph)", 1),
        ("Measure the effect on the internal motif response and on the final profile/counts", 1),
        ("Stimuli: motif / 1-bp mutants / composition-matched scrambles inserted into neutral 2114 bp backgrounds (GIA).", 0),
        ("Principle: separate what is DECODABLE from what is CAUSAL - conclusions lean on ablation, not probe accuracy.", 0),
    ])

    add_slide(prs, "Finding 1 - Detection is a first-layer filter bank; whole vs pieces tracks motif structure", [
        ("The first conv is the only layer that reads DNA; its 64 filters divide labor.", 0),
        ("MYC (compact palindrome): mostly WHOLE E-box filters - exact CACGTG (ch53, ch54) + full-span variant detectors (ch3->CATGTG, ch57->CACGTT). Genuine half-site-only filters are rare (~1 of ~13 motif-tuned filters).", 0),
        ("OCT4 (composite octamer): WHOLE and genuine PARTIAL/FRAGMENT detectors - 4 full (ch1/18/30/63) + 5 piece detectors (ch22 TTGCAT RC half-site, ch48 ATTGCAT, ch57 ATGCAAT, ch3 ATGCAAA, ch9 AGCT).", 0),
        ("Why: OCT4's bipartite POU domain gives two separable half-sites, so filters can specialize on a piece; MYC's 6-bp palindrome has little to fragment into.", 0),
        ("Takeaway: motif architecture predicts whether layer 1 captures it whole or in pieces. Evidence = direct filter-weight reading.", 0),
    ])

    add_slide(prs, "Finding 2 - Causally, the motif is distributed/redundant across blocks (MYC)", [
        ("Per-BLOCK mean-ablation (replace a whole write with its background mean - no channel prior): ablating main_conv_0 collapses the motif's downstream response at all 26 readouts.", 0),
        ("Every LATER block fully collapses <=1 downstream readout; the effect decays smoothly with depth - no single later block is critical.", 0),
        ("So the motif is detected at the entry conv and then represented REDUNDANTLY across blocks: removing any one later block barely dents the downstream motif signal.", 0),
        ("Takeaway: only the first conv is a hard bottleneck; downstream the motif is distributed/redundant. Which CHANNELS carry it (one vs many per layer, same across layers) is a separate causal investigation, deferred - see final slide.", 0),
    ], img=str(ROOT / "results/block_ablation_myc/downstream_influence.png"),
       img_rect=(Inches(1.4), Inches(4.3), Inches(10.5), Inches(2.9)),
       body_rect=(Inches(0.7), Inches(1.35), Inches(12.0), Inches(2.9)))

    add_slide(prs, "Finding 3 - Selectivity != causal necessity (replicated on both models)", [
        ("The channels that fire most SPECIFICALLY for the exact motif are NOT the ones whose single-channel ablation most affects it.", 0),
        ("MYC: ch41 is the top motif-selective first-layer filter (100th percentile vs scrambles) yet its single-channel ablation is nearly inert (downstream-influence z ~ 0.2); other conv_0 channels have far larger individual causal effect.", 0),
        ("OCT4: ch57 - specific, 6-method consensus, weight-rank 7/8 - has ~zero causal effect on ablation; ch8, UNDER-rated by weights (0.60, not flagged), carries a large causal effect - only activation/causal analysis caught it.", 0),
        ("Takeaway: weight-match and activation-specificity are necessary-not-sufficient; single-channel causal ablation is required. The single most robust, repeated result.", 0),
    ])

    add_slide(prs, "Finding 4 - The learned code is affinity-graded, visible at the output (MYC)", [
        ("Internally: detector response is cognate > 1-bp mutant > scramble ~ background (strong E-box filter ch53: +0.48 -> +0.09 -> background).", 0),
        ("At the output: a still-functional degenerate motif produces the SAME-shaped profile footprint, SCALED DOWN (counts gain tracks affinity); a binding-dead mutant -> the background profile.", 0),
        ("Recapitulates E-box biology: disrupting the palindromic core (e.g. CACGTA, CAGGTG) kills it; CGCGTG / CATGTG stay partially functional.", 0),
        ("Takeaway: BPNet treats a degenerate motif as a WEAKER INSTANCE of the same event, not a different one - affinity, not exact match. (OCT4 output analog not yet run.)", 0),
    ])

    add_slide(prs, "Finding 5 - Not everything near the motif IS the motif (MYC)", [
        ("Composition channels - ch35 (G-poor/AT), ch16 (GC), ch46 (CpG) - track regional base composition (ch35 activation vs GG-dinucleotide content r ~ -0.8) and drive the COUNTS MAGNITUDE, not the motif.", 0),
        ("Signature: ch35 has large counts impact but ~0 profile-shape impact, and is flat across cognate/mutant/scramble. Most counts variance is regional composition, not the E-box.", 0),
        ("Takeaway: the causal motif circuit must be separated from (a) merely-selective reporters and (b) output-magnitude / composition drivers.", 0),
    ])

    add_slide(prs, "Scope, exclusions & caveats", [
        ("Deliberately excluded (not yet defensible):", 0),
        ("'Detection sharpens/erodes with depth' - the pooled mutant-rejection AUROC is confounded (ranking vs margin); the localization run itself shows presence/selectivity saturation.", 1),
        ("Sequence->profile RSA 'handoff' and per-neuron sequence/profile labels (MYC only) - correlational/geometric, arbitrary thresholds, decodability inflated by skip-propagation. Explainable but not causal; held back.", 1),
        ("Transition/mixing analysis - data not generated.", 1),
        ("Channel-level carrier circuit (which group of channels destroys the signal; one vs many per layer; same channels across layers; any committee/integrator structure) - needs a PRIOR-FREE causal sufficiency/necessity search. The earlier committee/integrator numbers assumed the structure (seeded from a magnitude screen), so they are set aside pending that investigation (planned).", 1),
        ("Standing caveats:", 0),
        ("Small stimulus panels (N ~ 40-100); one model/fold each; first-layer filter reading is a linear approximation.", 1),
        ("Mean-ablation to a background map is one specific intervention; magnitudes depend on it (fractions can exceed 1).", 1),
        ("OCT4 numbers are from prior project records and should be re-verified; MYC findings verified this session.", 1),
    ])

    prs.save(str(OUT_PPTX))
    print("wrote", OUT_PPTX, "slides:", len(prs.slides._sldIdLst))


if __name__ == "__main__":
    build()
