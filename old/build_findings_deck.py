#!/usr/bin/env python3
"""Build the 4-5 slide findings deck (mostly figures).

Reuses the vendored python-pptx in .slide_deps and the visual style of
make_project_findings_slides.py. Regenerates the one derived asset (old-vs-new
concentration bar) itself so the deck builds standalone.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path('.slide_deps').resolve()))
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'presentation'
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = ROOT / 'results' / 'findings_assets'
ASSETS.mkdir(parents=True, exist_ok=True)

BLACK = RGBColor(5, 7, 10); WHITE = RGBColor(245, 247, 250); MUTED = RGBColor(178, 188, 201)
ORANGE = RGBColor(238, 170, 51); GREEN = RGBColor(34, 136, 51); BLUE = RGBColor(74, 144, 226)
RED = RGBColor(224, 92, 92)


def add_text(slide, text, x, y, w, h, size=24, color=WHITE, bold=False, align=PP_ALIGN.LEFT, font='Aptos'):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame; frame.clear(); frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(0.05); frame.margin_top = frame.margin_bottom = Inches(0.05)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    p = frame.paragraphs[0]; p.text = text; p.alignment = align
    r = p.runs[0]; r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return box


def title(slide, heading, kicker=None):
    if kicker:
        add_text(slide, kicker.upper(), 0.65, 0.25, 12.0, 0.3, 11, ORANGE, True)
    add_text(slide, heading, 0.65, 0.62 if kicker else 0.35, 12.0, 0.8, 26, WHITE, True)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.4), Inches(1.25), Inches(0.05))
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()


def bullet_list(slide, items, x, y, w, h, size=16, color=WHITE):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame; frame.clear(); frame.word_wrap = True
    frame.margin_left = Inches(0.08)
    for i, item in enumerate(items):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = '•  ' + item; p.font.name = 'Aptos'; p.font.size = Pt(size)
        p.font.color.rgb = color; p.space_after = Pt(9)
    return box


def card(slide, x, y, w, h, heading, body, accent=ORANGE, hsize=16, bsize=14):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = RGBColor(17, 21, 28); s.line.color.rgb = RGBColor(52, 61, 74)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
    add_text(slide, heading, x + 0.23, y + 0.15, w - 0.4, 0.4, hsize, accent, True)
    add_text(slide, body, x + 0.23, y + 0.62, w - 0.4, h - 0.74, bsize, WHITE)


def add_picture_contain(slide, path, x, y, w, h):
    from PIL import Image
    with Image.open(str(path)) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih); sw, sh = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - sw) / 2), Inches(y + (h - sh) / 2),
                                    width=Inches(sw), height=Inches(sh))


def make_concentration_asset():
    scan = {'old (OSKN)\nadd_3, ch17': ROOT / 'results/bpnet_motif_scan/ablation_summary.json',
            'new (OCT4)\nmain_add_7, ch46': ROOT / 'results/bpnet_motif_scan_newmodel/ablation_summary.json'}
    labels, drops = [], []
    for name, path in scan.items():
        j = json.load(open(path))
        base, abl = j['mean_baseline_motif_minus_scrambled'], j['mean_ablated_motif_minus_scrambled']
        labels.append(name); drops.append(100 * (base - abl) / base)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    fig.patch.set_facecolor('#0a0c10'); ax.set_facecolor('#0a0c10')
    bars = ax.bar(labels, drops, color=['#4A90E2', '#EEAA33'])
    for b, d in zip(bars, drops):
        ax.text(b.get_x() + b.get_width() / 2, d + 1.5, f'{d:.0f}%', ha='center',
                color='white', fontsize=15, fontweight='bold')
    ax.set_ylabel('% motif selectivity removed by\ntop-5 channels at the dominant layer', color='white')
    ax.set_ylim(0, 60)
    for sp in ax.spines.values(): sp.set_color('#556')
    ax.tick_params(colors='white')
    fig.tight_layout()
    out = ASSETS / 'concentration_old_vs_new.png'
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor()); plt.close(fig)
    return out


concentration = make_concentration_asset()

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def new_slide():
    s = prs.slides.add_slide(blank)
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = BLACK
    return s


# Slide 1 — title
s = new_slide()
add_text(s, 'Where are motifs recognized in\nsingle-task BPNet, and how do they flow?', 0.75, 0.8, 11.8, 1.9, 34, WHITE, True)
add_text(s, 'Causal depth analysis of the MYC and OCT4 models — toward an SAE target for superposition',
         0.78, 2.75, 11.5, 0.5, 18, MUTED)
card(s, 0.8, 3.85, 3.9, 1.9, 'QUESTION', 'Locate motif recognition and trace how the signal propagates with depth — where sequence code gives way to output signal.', BLUE)
card(s, 4.9, 3.85, 3.9, 1.9, 'METHOD', 'GIA-style motif insertions across 100 paired backgrounds; per-layer linear probes; per-block causal write ablation.', ORANGE)
card(s, 9.0, 3.85, 3.9, 1.9, 'KEY RESULT', 'Recognition is front-loaded and actively maintained; the new model distributes the motif where the old concentrates it.', GREEN)

# Slide 2 — probing / propagation
s = new_slide(); title(s, 'Probing finds the motif everywhere — but that is propagation, not recognition', 'Why decodability is not enough')
add_picture_contain(s, ROOT / 'results/motif_localization_oct4_new/localization_depth.png', 0.4, 1.55, 6.5, 5.7)
add_text(s, 'OCT4 model, all 26 trunk layers', 0.8, 1.5, 6.0, 0.3, 12, MUTED)
bullet_list(s, [
    'Presence & cross-motif selectivity sit at ~1.0 AUROC at every depth — the residual-stream null: a detected feature rides the skip connection forward.',
    'So saturated decodability localizes nothing (decodability ≠ computation).',
    'Only mutant-rejection (exact vs 1-bp) moves: sharp early, eroding with depth, dropping at each ReLU.',
    'But a 1-bp change is a real lower-affinity site — this is expected flexible-motif encoding, not a transition.',
    'Conclusion: a sequence-side probe is the wrong instrument; test causally.',
], 7.15, 1.75, 5.9, 5.3, 16)

# Slide 3 — causal write ablation
s = new_slide(); title(s, 'Per-block causal ablation: detected early, maintained redundantly, disengaging late', 'The decisive test')
add_picture_contain(s, ROOT / 'results/block_ablation_myc/downstream_influence.png', 0.35, 1.55, 6.5, 2.75)
add_picture_contain(s, ROOT / 'results/block_ablation_oct4_new/downstream_influence.png', 0.35, 4.35, 6.5, 2.75)
add_text(s, 'MYC', 0.5, 1.55, 1.0, 0.3, 13, ORANGE, True)
add_text(s, 'OCT4', 0.5, 4.35, 1.0, 0.3, 13, ORANGE, True)
bullet_list(s, [
    'Each block adds a "write" to the stream; we replace it with its background-mean and watch the motif response at every downstream layer.',
    'Ablating main_conv_0 collapses the motif signal everywhere → the entry point.',
    'Mid writes still remove 40–77% downstream → each block actively re-writes / amplifies, not passively carries.',
    'Only the first ~3 writes fully collapse multiple layers (critical); mid blocks are redundant; blocks 7–8 are nearly disengaged for a single site.',
], 7.1, 1.7, 5.95, 5.4, 16)

# Slide 4 — concentration vs distribution
s = new_slide(); title(s, 'Old model concentrates the motif; new model distributes it', 'The SAE-relevant difference')
add_picture_contain(s, concentration, 0.6, 1.7, 6.0, 5.1)
bullet_list(s, [
    'Same channel-ablation assay on each model’s dominant motif layer.',
    'Old multitask OSKN: 5 channels at add_3 (led by ch17) carry ≈half the motif selectivity — a concentrated hub.',
    'New OCT4: the best deep channel set at main_add_7 accounts for only ≈22% — smeared across channels and blocks.',
    'Matches the redundancy seen in per-block ablation.',
], 6.95, 1.8, 6.1, 3.3, 17)
card(s, 6.95, 5.3, 6.05, 1.75, 'WHY IT MATTERS', 'A distributed / superposed motif representation is exactly what a sparse autoencoder is built to disentangle — motivating the new model as the SAE target.', GREEN, 16, 15)

# Slide 5 — takeaways / next
s = new_slide(); title(s, 'Takeaways and next steps', 'Where this leaves us')
card(s, 0.7, 1.6, 5.9, 2.5, 'WHAT WE FOUND', '• Motif recognized in the first layer (+assembly over blocks 1–2); deeper layers transform, not detect.\n• Mid blocks maintain/amplify redundantly; blocks 7–8 nearly dispensable for a single site.\n• No clean motif→profile switch at a trunk layer — profile is built through the mid stack; conversion is in the head.\n• Old concentrates; new distributes.', BLUE, 17, 14)
card(s, 6.75, 1.6, 5.9, 2.5, 'CAVEATS', '• Background-mean ablation makes the counts effect noisy — need paired per-example patching for a clean number.\n• A single isolated motif under-exercises the deep large-receptive-field blocks (529–1041 bp), so their "dispensability" is partly a stimulus artifact.', RED, 17, 14)
card(s, 0.7, 4.35, 11.95, 2.5, 'NEXT', '• Paired per-example background patching → trustworthy counts causality.\n• Run the per-block ablation on the old multitask model → true apples-to-apples depth profile vs add_3/ch17.\n• Multi-motif / controlled-spacing stimuli → make the deep blocks perform long-range integration and reveal where "broad signal transduction" actually happens.\n• Then: train and causally validate an SAE on the distributed new-model representation.', ORANGE, 17, 15)

path = OUT / 'motif_localization_causal_findings.pptx'
prs.save(path)
print('wrote', path)
