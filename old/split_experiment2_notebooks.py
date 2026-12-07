# -*- coding: utf-8 -*-
import copy
import json
from pathlib import Path


SOURCE = Path("experiment_2_sequence_preferences.ipynb")
nb = json.loads(SOURCE.read_text())
cells = nb["cells"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.strip().splitlines(True),
    }


def write(name, title, section_cells, extra_cells=()):
    common = copy.deepcopy(cells[:9])
    common[0] = md(title)
    out = copy.deepcopy(nb)
    out["cells"] = common + [copy.deepcopy(x) for x in extra_cells] + [copy.deepcopy(x) for x in section_cells]
    Path(name).write_text(json.dumps(out, indent=1))
    print("wrote", name, len(out["cells"]), "cells")


write(
    "experiment_2a_saturation_mutagenesis.ipynb",
    """# Experiment 2A — Single-nucleotide saturation mutagenesis across BPNet layers

Standalone notebook for all-channel Oct4 saturation mutagenesis. It shares the frozen model,
background splits, coordinate audit, bias convention, and compact extraction helpers with
Experiments 0/1. Mutation-effect maps are signed effects, not PWMs, and do not establish causality.
""",
    cells[9:14],
    [md("## Reproducibility record"), code("""
config_2a={'experiment':'2A','seed':SEED,'motif':MOTIF,'model_path':str(MODEL_PATH),
 'layers':layer_names,'positions':positions.tolist(),'n_bootstrap':N_BOOTSTRAP,
 'bootstrap_unit':'genomic background','bias_inputs':'zeros','smoke_test':SMOKE_TEST}
(OUT/'experiment2a_config.json').write_text(json.dumps(config_2a,indent=2))
print(json.dumps(config_2a,indent=2))
""")],
)


standalone_plot_helpers = code("""
def saveboth(fig,name):
 fig.tight_layout(); fig.savefig(FIG/f'{name}.png',dpi=200); fig.savefig(FIG/f'{name}.pdf'); plt.show()
def layer_channel_matrix(frame,value,split='validation'):
 q=frame.query('split == @split')
 return q.pivot(index='layer',columns='channel',values=value).reindex(layer_names)
representative=[PRIMARY_LAYERS[i] for i in (0,4,8)]
""")

write(
    "experiment_2b_exhaustive_sequence_preferences.ipynb",
    """# Experiment 2B — Exhaustive sequence preferences across BPNet layers

Standalone notebook for all 840 composition-matched permutations. Genomic backgrounds are the
independent units; grouped AUROC and within-background ranks do not treat permutations as biological
replicates. Activation-weighted preference maps are not biological PWMs.
""",
    cells[14:19],
    [standalone_plot_helpers, md("## Reproducibility record"), code("""
config_2b={'experiment':'2B','seed':SEED,'motif':MOTIF,'reverse_complement':RC_MOTIF,
 'model_path':str(MODEL_PATH),'layers':layer_names,'positions':positions.tolist(),
 'n_permutations':840,'n_bootstrap':N_BOOTSTRAP,'bootstrap_unit':'genomic background',
 'bias_inputs':'zeros','smoke_test':SMOKE_TEST}
(OUT/'experiment2b_config.json').write_text(json.dumps(config_2b,indent=2))
print(json.dumps(config_2b,indent=2))
""")],
)


context_setup = code("""
neg_controls=manifest0['controls_0B']
representative=[PRIMARY_LAYERS[i] for i in (0,4,8)]
def saveboth(fig,name):
 fig.tight_layout(); fig.savefig(FIG/f'{name}.png',dpi=200); fig.savefig(FIG/f'{name}.pdf'); plt.show()
""")

write(
    "experiment_2c_context_sensitivity.ipynb",
    """# Experiment 2C — Context sensitivity across BPNet layers

Standalone notebook for paired Oct4-versus-negative-control effects across genomic backgrounds and
insertion positions. Local summaries and wider spatial profiles are analyzed separately. Correlations
with BPNet log-count effects are observational and do not prove causal mediation.
""",
    cells[19:24],
    [context_setup, md("## Reproducibility record"), code("""
config_2c={'experiment':'2C','seed':SEED,'motif':MOTIF,'model_path':str(MODEL_PATH),
 'layers':layer_names,'positions':positions.tolist(),'controls':neg_controls,
 'local_half_window':LOCAL_HALF,'wide_half_window':WIDE_HALF,'n_bootstrap':N_BOOTSTRAP,
 'bootstrap_unit':'genomic background','bias_inputs':'zeros','smoke_test':SMOKE_TEST}
(OUT/'experiment2c_config.json').write_text(json.dumps(config_2c,indent=2))
print(json.dumps(config_2c,indent=2))
""")],
)
