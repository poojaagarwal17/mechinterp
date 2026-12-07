#!/usr/bin/env python3
from pathlib import Path
import sys

sys.path.insert(0, str(Path('.slide_deps').resolve()))
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'presentation'
OUT.mkdir(parents=True, exist_ok=True)

BLACK = RGBColor(5, 7, 10)
WHITE = RGBColor(245, 247, 250)
MUTED = RGBColor(178, 188, 201)
ORANGE = RGBColor(238, 170, 51)
GREEN = RGBColor(34, 136, 51)
BLUE = RGBColor(74, 144, 226)
RED = RGBColor(224, 92, 92)


def add_text(slide, text, x, y, w, h, size=24, color=WHITE, bold=False,
             align=PP_ALIGN.LEFT, font='Aptos', margin=0.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear(); frame.margin_left = frame.margin_right = Inches(margin)
    frame.margin_top = frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    paragraph = frame.paragraphs[0]
    paragraph.text = text; paragraph.alignment = align
    run = paragraph.runs[0]
    run.font.name = font; run.font.size = Pt(size); run.font.bold = bold
    run.font.color.rgb = color
    return box


def title(slide, heading, kicker=None):
    if kicker:
        add_text(slide, kicker.upper(), 0.65, 0.25, 12.0, 0.3, 11, ORANGE, True)
    add_text(slide, heading, 0.65, 0.62 if kicker else 0.35, 12.0, 0.7, 29, WHITE, True)
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.32), Inches(1.25), Inches(0.05))
    shape.fill.solid(); shape.fill.fore_color.rgb = ORANGE; shape.line.fill.background()


def bullet_list(slide, items, x, y, w, h, size=20, color=WHITE):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame; frame.clear(); frame.word_wrap = True
    frame.margin_left = Inches(0.08); frame.margin_right = Inches(0.03)
    for index, item in enumerate(items):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.text = item; p.level = 0; p.font.name = 'Aptos'; p.font.size = Pt(size)
        p.font.color.rgb = color; p.space_after = Pt(10); p.text = '•  ' + p.text
    return box


def card(slide, x, y, w, h, heading, body, accent=ORANGE):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = RGBColor(17, 21, 28)
    shape.line.color.rgb = RGBColor(52, 61, 74)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
    add_text(slide, heading, x + 0.23, y + 0.18, w - 0.4, 0.35, 18, accent, True)
    add_text(slide, body, x + 0.23, y + 0.68, w - 0.4, h - 0.82, 15, WHITE)


def add_picture_contain(slide, path, x, y, w, h):
    from PIL import Image
    path = str(path)
    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(w / iw, h / ih)
    sw, sh = iw * scale, ih * scale
    return slide.shapes.add_picture(path, Inches(x + (w - sw) / 2), Inches(y + (h - sh) / 2),
                                    width=Inches(sw), height=Inches(sh))


prs = Presentation()
prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

def new_slide():
    slide = prs.slides.add_slide(blank)
    bg = slide.background.fill; bg.solid(); bg.fore_color.rgb = BLACK
    return slide


# Slide 1
s = new_slide()
add_text(s, 'From motif localization to\nfeature disentanglement', 0.75, 0.75, 8.4, 1.7, 38, WHITE, True)
add_text(s, 'Mechanistic interpretation of BPNet — current findings and SAE roadmap',
         0.78, 2.65, 8.5, 0.55, 20, MUTED)
card(s, 0.8, 4.0, 3.75, 1.55, '1  LOCALIZE', 'Where do motif and profile signals appear in the network?', BLUE)
card(s, 4.8, 4.0, 3.75, 1.55, '2  DIAGNOSE', 'Which activation dimensions mix separable biological features?', ORANGE)
card(s, 8.8, 4.0, 3.75, 1.55, '3  DISENTANGLE', 'Use sparse features to edit one signal without damaging others.', GREEN)
add_text(s, 'Current work', 1.75, 6.15, 2.0, 0.35, 14, BLUE, True, PP_ALIGN.CENTER)
add_text(s, 'Next test', 5.72, 6.15, 2.0, 0.35, 14, ORANGE, True, PP_ALIGN.CENTER)
add_text(s, 'End goal', 9.73, 6.15, 2.0, 0.35, 14, GREEN, True, PP_ALIGN.CENTER)

# Slide 2
s = new_slide(); title(s, 'A paired insertion assay makes channel comparisons defensible', 'Experimental design')
card(s, 0.7, 1.72, 3.0, 1.35, 'PAIRED BACKGROUNDS', '100 genomic backgrounds; motif and controls are inserted at the same location.', BLUE)
card(s, 0.7, 3.25, 3.0, 1.35, 'DISTANT SCRAMBLES', '100 composition-matched controls with Hamming distance >3 from OCT4.', ORANGE)
card(s, 0.7, 4.78, 3.0, 1.35, 'BACKGROUND BOOTSTRAP', 'Resample genomic backgrounds—not individual derived sequences—to obtain uncertainty.', GREEN)
add_text(s, 'Four complementary views', 4.25, 1.62, 3.3, 0.4, 19, WHITE, True)
bullet_list(s, [
    'Raw mean motif − mean scramble: effect magnitude within a model',
    'Motif percentile among scrambles: sequence specificity without scale assumptions',
    'Neuron-wise z-score: effect relative to that channel’s background variability',
    'Layer-wise normalization: compare where signal is concentrated across depth',
], 4.2, 2.15, 8.2, 2.65, 18)
add_text(s, 'Selection principle', 4.25, 5.2, 2.8, 0.35, 17, ORANGE, True)
add_text(s, 'Prioritize channels supported by multiple metrics and a positive background-bootstrap interval; do not interpret any single normalization as ground truth.',
         4.25, 5.65, 8.1, 0.85, 18, WHITE)

# Slide 3
s = new_slide(); title(s, 'OCT4 is localized in the first layer—but not to one universal channel', 'Findings so far')
raw = ROOT / 'results/oct4_old_vs_new_presentation_plots/figure8_first_layer_raw_effect.png'
pct = ROOT / 'results/oct4_old_vs_new_presentation_plots/figure8_first_layer_scramble_percentile.png'
add_picture_contain(s, raw, 0.55, 1.55, 6.15, 3.6)
add_picture_contain(s, pct, 6.65, 1.55, 6.15, 3.6)
add_text(s, 'Old BPNet', 0.8, 5.45, 1.6, 0.3, 16, BLUE, True)
add_text(s, 'Channel 17 is the clearest first-layer candidate (effect 0.170; percentile 98.8). Channels 60, 33 and 8 are secondary candidates with metric-dependent strength.',
         0.8, 5.82, 5.65, 0.95, 15, WHITE)
add_text(s, 'New BPNet', 6.85, 5.45, 1.6, 0.3, 16, ORANGE, True)
add_text(s, 'Signal is distributed across several first-layer channels: 57, 36 and 8 are highly scramble-specific; 13 and 29 have sizable raw effects but weaker specificity.',
         6.85, 5.82, 5.65, 0.95, 15, WHITE)

# Slide 4
s = new_slide(); title(s, 'Filter weights suggest partial and orientation-specific motif features', 'Mechanistic interpretation')
filters = ROOT / 'results/oct4_old_vs_new_presentation_plots/figure4_focused_filter_examples.png'
add_picture_contain(s, filters, 0.5, 1.48, 8.1, 5.65)
card(s, 8.85, 1.7, 3.85, 1.35, 'WHAT WE CAN SAY', 'Selected first-layer filters align with the full OCT4 sequence, its reverse complement, or subsets of positions.', GREEN)
card(s, 8.85, 3.25, 3.85, 1.55, 'WHAT THIS SUGGESTS', 'New BPNet may distribute motif evidence across partial detectors before later integration; old BPNet has a more dominant early detector.', ORANGE)
card(s, 8.85, 5.0, 3.85, 1.55, 'WHAT IS NOT YET PROVEN', 'A channel responding to OCT4 is not automatically superposed. We must show separable motif/profile features share the same activation dimensions.', RED)

# Slide 5
s = new_slide(); title(s, 'SAEs become useful after we demonstrate feature mixing', 'Next phase')
card(s, 0.7, 1.65, 2.85, 1.55, '1  MAP FEATURES', 'Repeat the paired assay across cognate motifs and profile-shape perturbations. Identify layers and channel subsets with overlapping responses.', BLUE)
card(s, 3.75, 1.65, 2.85, 1.55, '2  TEST MIXING', 'Ask whether motif identities can be separated within the same activation vector and whether channel ablations cause coupled losses.', ORANGE)
card(s, 6.8, 1.65, 2.85, 1.55, '3  TRAIN SAE', 'Train on activation vectors from the mixed layer or channel subset. Sparse latents—not raw neurons—are candidate biological features.', GREEN)
card(s, 9.85, 1.65, 2.85, 1.55, '4  CAUSAL VALIDATION', 'Activate or ablate one latent and require selective changes in its motif/profile output while unrelated signals remain intact.', RED)
add_text(s, 'Success criterion', 0.75, 3.75, 2.2, 0.4, 20, ORANGE, True)
add_text(s, 'A recovered sparse feature is interpretable only if it is reproducible, sequence-selective, and causally selective.',
         0.75, 4.25, 11.8, 0.55, 24, WHITE, True, PP_ALIGN.CENTER)
bullet_list(s, [
    'Compare reconstruction quality and downstream prediction before versus after SAE replacement.',
    'Measure feature purity across motifs, orientations, positions, and profile shapes.',
    'Use held-out backgrounds and interventions—not visualization alone—to validate disentanglement.',
], 1.1, 5.2, 11.2, 1.35, 17, MUTED)

path = OUT / 'bpnet_motif_localization_to_sae_findings.pptx'
prs.save(path)
print(path)
