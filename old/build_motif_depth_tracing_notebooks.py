#!/usr/bin/env python3
"""Build the four single-task OCT4/MYC depth-tracing notebooks."""
import nbformat as nbf
COMMON="""from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
RUNS={'OCT4':Path('results/motif_depth_tracing_oct4_single_task'),
      'MYC':Path('results/motif_depth_tracing_myc_single_task')}"""
def make(title,text,code):
 nb=nbf.v4.new_notebook(); nb.cells=[nbf.v4.new_markdown_cell('# '+title+'\n\n'+text),nbf.v4.new_code_cell(COMMON),nbf.v4.new_code_cell(code)]; nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}; return nb
n1=make('01 — Single-task depth-wise extraction','OCT4 (`ATGCAAAT`) and MYC (`CACGTG`) are analyzed independently with 100 fixed matched controls and background-grouped 60/20/20 splits. Submit `run_motif_depth_tracing.sbatch`; extraction resumes by chunk.',"""for name,out in RUNS.items():
 p=out/'stimulus_manifest.csv'
 if p.exists():
  m=pd.read_csv(p); display(pd.crosstab(m.split,m.condition_type).assign(model=name)); display(pd.read_csv(out/'geometry.csv').assign(model=name))""")
n2=make('02 — Motif and profile probes','Preprocessing and profile PCA are train-only, regularization is validation-selected, and final metrics use test backgrounds once.',"""tables=[pd.read_csv(out/'probe_metrics.csv').assign(model=name) for name,out in RUNS.items() if (out/'probe_metrics.csv').exists()]
metrics=pd.concat(tables,ignore_index=True); display(metrics)
for (target,model),q in metrics.groupby(['target','model']): plt.plot(q.layer_index,q.score,'o-',label=f'{model}: {target}')
plt.legend(bbox_to_anchor=(1,1)); plt.xlabel('architectural depth'); plt.ylabel('held-out score'); plt.show()""")
n3=make('03 — Transition and mixing analysis','Motif information, profile information, coefficient-subspace overlap, and effective ranks remain separate. Models align by receptive field and stage, never channel ID.',"""tables=[]
for name,out in RUNS.items():
 p=out/'transition_summary.csv'
 if p.exists():
  t=pd.read_csv(p).assign(model=name); tables.append(t)
  c=t.query('motif_above_baseline and profile_substantial and overlap_above_random and profile_pr >= 2'); c.to_csv(out/'transition_candidates.csv',index=False); display(c)
transition=pd.concat(tables,ignore_index=True); display(transition)""")
n4=make('04 — Transition-layer causal patching','For data-selected layers, compare whole motif→scramble patches, motif/profile subspace removal, and dimension-matched random controls with background-bootstrap intervals.',"""for name,out in RUNS.items():
 p=out/'patching_summary.csv'
 if p.exists(): display(pd.read_csv(p).assign(model=name))
 else: print(name,'awaiting a transition candidate')""")
for path,nb in [('01_depthwise_representation_extraction.ipynb',n1),('02_depthwise_motif_and_profile_probes.ipynb',n2),('03_transition_and_mixing_analysis.ipynb',n3),('04_transition_layer_causal_patching.ipynb',n4)]: nbf.write(nb,path); print(path)
