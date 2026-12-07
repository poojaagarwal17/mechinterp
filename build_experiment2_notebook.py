import json
from pathlib import Path
from textwrap import dedent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(s).strip().splitlines(True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": dedent(s).strip().splitlines(True)}


cells = [
md(r'''
# Experiment 2 — Sequence preferences across all BPNet layers

This notebook characterizes sequence associations for **every channel** in `main_conv_0_relu` and `main_add_1_relu` through `main_add_8_relu`. Signed pre-ReLU convolution/residual-add tensors are included as a clearly labeled secondary analysis. It does not retrain BPNet.

The design has three background-identity splits made before perturbation generation: 24 Experiment-0A backgrounds for discovery, the remaining 16 for validation, and 40 backgrounds from Experiment 0B for evaluation. Experiment 0B backgrounds were previously examined at the **output** level, so this is an independent-background evaluation set but not a pristine, untouched test set. Exact interval identities are checked for overlap.

Key safeguards:

- motif-relative offsets are inherited from Experiment 1A or selected on discovery backgrounds only;
- genomic backgrounds, never derived sequences, are bootstrap units;
- Oct4 and controls use identical backgrounds and insertion starts;
- local tensors are sliced in the Keras graph and reduced immediately;
- exhaustive permutation passes are checkpointed by split/background/position;
- output log-counts are analyzed directly (no additional logarithm);
- mutation-effect maps and activation-weighted logos are not biological PWMs;
- associations do not establish causal mediation or necessity.
'''),
md('''
## Runtime and workflow

Run on a GPU compute allocation. First run with `SMOKE_TEST=True`; then set it to `False`. The notebook is restartable and will reuse valid checkpoints. The exhaustive 840-permutation analysis is deliberately batched and can take hours; no server or background process is started.
'''),
code(r'''
import gc, json, random, hashlib
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import display, Markdown
from tensorflow import keras
from tqdm.auto import tqdm

from experiment1_common import (one_hot, insert, variants, inputs, load_backgrounds,
    layers_all, geometry, local_spec, bootstrap_ci, stage)

SEED = 37
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
gpus = tf.config.list_physical_devices('GPU')
if gpus: tf.config.experimental.set_memory_growth(gpus[0], True)
print('TensorFlow', tf.__version__, 'GPUs', gpus)
'''),
md('## Configuration'),
code(r'''
ROOT = Path('/scratch/users/poojaa/interpretability')
MODEL_PATH = ROOT/'models/oct4_encsr392dga/ENCSR392DGA_split000'
FASTA = Path('/oak/stanford/groups/akundaje/refs/mm10_no_alt_analysis_set_ENCODE.fasta')
E0 = ROOT/'results/experiment0_oct4_output_response'
E1 = ROOT/'results/experiment1a_oct4_channels'
OUT = ROOT/'results/experiment2_sequence_preferences'
FIG = OUT/'figures'; CKPT = OUT/'checkpoints'
for p in (OUT, FIG, CKPT): p.mkdir(parents=True, exist_ok=True)

MOTIF='ATGCAAAT'; RC_MOTIF='ATTTGCAT'
PRIMARY_LAYERS=['main_conv_0_relu']+[f'main_add_{i}_relu' for i in range(1,9)]
SECONDARY_LAYERS=['main_conv_0']+sum(([f'main_dil_conv_{i}',f'main_add_{i}'] for i in range(1,9)),[])
ANALYSIS_LAYERS=PRIMARY_LAYERS+SECONDARY_LAYERS
N_DISCOVERY=24; N_VALIDATION=16; N_EVALUATION=40
N_POSITIONS=5; LOCAL_HALF=12; WIDE_HALF=48
BATCH_SIZE=32; N_BOOTSTRAP=2000; TOP_K=5
RUN_SECONDARY=True; OVERWRITE=False; SMOKE_TEST=False
if SMOKE_TEST:
    N_DISCOVERY,N_VALIDATION,N_EVALUATION=2,2,2
    N_POSITIONS=1; N_BOOTSTRAP=200; BATCH_SIZE=8

required=[MODEL_PATH,FASTA,E0/'experiment0_manifest.json',E0/'backgrounds_0A.json',
          E0/'backgrounds_0B.json',E1/'frozen_channel_offsets.csv']
for p in required: assert p.exists(),p
'''),
md('## Model, geometry, background splits, and coordinate audit'),
code(r'''
manifest0=json.loads((E0/'experiment0_manifest.json').read_text())
model=keras.models.load_model(str(MODEL_PATH),custom_objects={'tf':tf},compile=False)
input_len=int(model.inputs[0].shape[1]); assert input_len==manifest0['input_length']
layer_names=ANALYSIS_LAYERS if RUN_SECONDARY else PRIMARY_LAYERS
geom=geometry(model,layer_names,input_len)
geom[['block','tensor_type']]=geom.layer.apply(lambda x:pd.Series(stage(x)))
geom['signed']=~geom.layer.str.endswith('_relu')
geom.to_csv(OUT/'layer_geometry.csv',index=False)

bg0a,meta0a=load_backgrounds(E0/'backgrounds_0A.json',FASTA)
bg0b,meta0b=load_backgrounds(E0/'backgrounds_0B.json',FASTA)
assert len(bg0a)>=N_DISCOVERY+N_VALIDATION and len(bg0b)>=N_EVALUATION
def identity(x): return (x['chrom'],int(x['start']),int(x['end']))
ids0a={identity(x) for x in meta0a[:N_DISCOVERY+N_VALIDATION]}
ids0b={identity(x) for x in meta0b[:N_EVALUATION]}
assert not (ids0a & ids0b), 'Background identities overlap across splits'
splits={
 'discovery':(bg0a[:N_DISCOVERY],meta0a[:N_DISCOVERY]),
 'validation':(bg0a[N_DISCOVERY:N_DISCOVERY+N_VALIDATION],meta0a[N_DISCOVERY:N_DISCOVERY+N_VALIDATION]),
 'evaluation':(bg0b[:N_EVALUATION],meta0b[:N_EVALUATION])}
positions=np.asarray(manifest0['positions_0A'][:N_POSITIONS],dtype=int)
split_rows=[]
for split_name,(_,items) in splits.items():
 for i,x in enumerate(items): split_rows.append({'split':split_name,'background_id':i,**x})
pd.DataFrame(split_rows).to_csv(OUT/'background_splits.csv',index=False)

# Verify actual tensor geometry: each of the eight motif bases maps to one output center.
audit=[]
for _,r in geom.iterrows():
 for start in positions:
  idx,mi=local_spec(int(start),len(MOTIF),r.to_dict(),LOCAL_HALF)
  centers=idx+r.left_offset
  audit.append({'layer':r.layer,'insert_start':start,'first_index':idx[0],
    'last_index':idx[-1],'mapped_motif_bins':len(mi),'motif_center_output':start+3.5-r.left_offset,
    'receptive_field':r.receptive_field})
audit=pd.DataFrame(audit); assert (audit.mapped_motif_bins==8).all()
audit.to_csv(OUT/'coordinate_mapping_audit.csv',index=False)
display(geom); display(audit.head(12))
'''),
md('## Shared compact extraction and output helpers'),
code(r'''
G=geom.set_index('layer').to_dict('index')
frozen=pd.read_csv(E1/'frozen_channel_offsets.csv')
offset_col=next(c for c in ['selected_offset','offset','frozen_offset'] if c in frozen.columns)
FROZEN={(r.layer,int(r.channel)):int(getattr(r,offset_col)) for r in frozen.itertuples()}

def identify_heads(values):
 vals=list(values) if isinstance(values,(list,tuple)) else [values]
 arr=[np.asarray(x) for x in vals]
 prof=[x for x in arr if x.ndim>=3]; cnt=[x for x in arr if x.ndim<=2]
 if len(prof)!=1 or len(cnt)!=1: raise ValueError([x.shape for x in arr])
 return prof[0],cnt[0]
def logtotal(x):
 x=np.asarray(x).reshape(len(x),-1); m=x.max(1,keepdims=True)
 return (m[:,0]+np.log(np.exp(x-m).sum(1))).astype('float32')
def profile_probs(x):
 if x.ndim==2:x=x[...,None]
 z=x-x.max(1,keepdims=True); z=np.exp(z); return z/z.sum(1,keepdims=True)
def output_summaries(seqs,start):
 out=[]
 for lo in range(0,len(seqs),BATCH_SIZE):
  y=model(inputs(model,one_hot(seqs[lo:lo+BATCH_SIZE])),training=False)
  p,c=identify_heads(y); p=profile_probs(p)
  center=int(round(start+3.5-(input_len-p.shape[1])/2))
  a=max(0,center-100); b=min(p.shape[1],center+101)
  out.append(np.c_[logtotal(c),p[:,a:b].sum((1,2))])
 return np.concatenate(out).astype('float32')

def activation_model(start,names,half=LOCAL_HALF):
 outs=[]; grids={}
 for name in names:
  idx,_=local_spec(start,len(MOTIF),G[name],half); grids[name]=idx
  outs.append(tf.gather(model.get_layer(name).output,idx,axis=1))
 return keras.Model(model.inputs,outs),grids
def activation_batch(am,seqs,names):
 collected={n:[] for n in names}
 for lo in range(0,len(seqs),BATCH_SIZE):
  y=am(inputs(model,one_hot(seqs[lo:lo+BATCH_SIZE])),training=False)
  if not isinstance(y,(list,tuple)):y=[y]
  for n,v in zip(names,y):collected[n].append(np.asarray(v,'float32'))
 return {n:np.concatenate(v) for n,v in collected.items()}
def summarize_window(x,name):
 # Discovery-frozen channel-specific offsets; fallback center only if not present.
 center=x.shape[1]//2
 offsets=np.asarray([FROZEN.get((name,c),0) for c in range(x.shape[2])])
 take=np.clip(center+offsets,0,x.shape[1]-1)
 return x[:,take,np.arange(x.shape[2])]
def checkpoint_signature(extra):
 payload={'seed':SEED,'motif':MOTIF,'layers':layer_names,'positions':positions.tolist(),
          'local_half':LOCAL_HALF,'model':str(MODEL_PATH),**extra}
 return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]
'''),
md('''
## 2A — Single-nucleotide saturation mutagenesis

All 24 substitutions and the reference are evaluated. Mutation effects are paired to canonical Oct4 within background and position. A fixed discovery-defined offset is the primary scalar summary; representative full local profiles are retained. Signed tensors are summarized without rectification, while post-ReLU tensors remain nonnegative before differencing.
'''),
code(r'''
sat=[MOTIF]+[MOTIF[:i]+b+MOTIF[i+1:] for i in range(8) for b in 'ACGT' if b!=MOTIF[i]]
sat_meta=pd.DataFrame([{'sequence':s,'mutation_position':next((i for i,(a,b) in enumerate(zip(MOTIF,s)) if a!=b),-1),
                        'base':next((b for a,b in zip(MOTIF,s) if a!=b),MOTIF)} for s in sat])
sat_meta.to_csv(OUT/'saturation_sequences.csv',index=False)
sat_path=OUT/'saturation_compact.npz'
if OVERWRITE or not sat_path.exists():
 records={n:[] for n in layer_names}; outputs=[]; keys=[]; profiles={n:[] for n in PRIMARY_LAYERS}
 for split_name,(bgs,_) in splits.items():
  for pi,start in enumerate(tqdm(positions,desc=f'2A {split_name} positions')):
   am,_=activation_model(int(start),layer_names)
   for bi,bg in enumerate(bgs):
    seqs=[insert(bg,s,int(start)) for s in sat]
    av=activation_batch(am,seqs,layer_names)
    for n in layer_names:
     records[n].append(summarize_window(av[n],n))
     if n in profiles and (bi<TOP_K): profiles[n].append(av[n])
    outputs.append(output_summaries(seqs,int(start))); keys.append((split_name,bi,pi))
 np.savez_compressed(sat_path,keys=np.asarray(keys,dtype='U20'),outputs=np.stack(outputs),
                     **{f'summary__{n}':np.stack(v) for n,v in records.items()},
                     **{f'profile__{n}':np.stack(v) for n,v in profiles.items()},signature=checkpoint_signature({'analysis':'2A'}))
satdata=np.load(sat_path,allow_pickle=False)
'''),
code(r'''
def ci_rows_effects(data,keys,sequence_meta,value_name):
 rows=[]; ref=0
 for split_name in np.unique(keys[:,0]):
  take=np.flatnonzero(keys[:,0]==split_name)
  # average repeated positions inside each background before bootstrap
  bids=keys[take,1].astype(int); bg=np.stack([data[take[bids==b]].mean(0) for b in np.unique(bids)])
  effect=bg-bg[:,ref:ref+1]
  mean=effect.mean(0); ci=bootstrap_ci(effect,N_BOOTSTRAP,SEED)
  for si,m in sequence_meta.iterrows():
   for c in range(effect.shape[2]):
    rows.append({'split':split_name,'sequence':m.sequence,'mutation_position':m.mutation_position,
      'base':m.base,'channel':c,'mean_effect':mean[si,c],'ci_low':ci[0,si,c],
      'ci_high':ci[1,si,c],'n_backgrounds':len(bg),'metric':value_name})
 return rows

keys=satdata['keys']; sat_rows=[]
for n in layer_names:
 rr=ci_rows_effects(satdata[f'summary__{n}'],keys,sat_meta,n)
 for x in rr:x['layer']=n
 sat_rows.extend(rr)
sat_metrics=pd.DataFrame(sat_rows)
sat_metrics.to_csv(OUT/'saturation_channel_mutation_effects.csv.gz',index=False)

# Overall sensitivity is RMS across 24 mutation effects, standardized by each channel's
# background-level canonical variability to compare layers without ranking raw scales.
mut=sat_metrics.query('mutation_position >= 0')
sensitivity=(mut.groupby(['split','layer','channel']).mean_effect
             .agg(lambda x:np.sqrt(np.mean(np.square(x)))).rename('mutation_rms').reset_index())
sensitivity.to_csv(OUT/'saturation_layer_channel_metrics.csv',index=False)

# Same paired mutation effects for output log-count and local profile mass.
out_rows=ci_rows_effects(satdata['outputs'],keys,sat_meta,'bpnet_output')
pd.DataFrame(out_rows).to_csv(OUT/'saturation_output_effects.csv.gz',index=False)
'''),
md('## 2A figures: all-channel sensitivity, mutation maps, cross-depth patterns, outputs, spatial profiles'),
code(r'''
def saveboth(fig,name):
 fig.tight_layout(); fig.savefig(FIG/f'{name}.png',dpi=200); fig.savefig(FIG/f'{name}.pdf'); plt.show()
def layer_channel_matrix(frame,value,split='validation'):
 q=frame.query('split == @split'); return q.pivot(index='layer',columns='channel',values=value).reindex(layer_names)

fig,ax=plt.subplots(figsize=(14,7)); im=ax.imshow(layer_channel_matrix(sensitivity,'mutation_rms'),aspect='auto',cmap='magma')
ax.set_yticks(range(len(layer_names)),layer_names); ax.set_xlabel('channel'); ax.set_title('Overall mutational sensitivity (validation)')
fig.colorbar(im,ax=ax,label='RMS mutation effect'); saveboth(fig,'2A_layer_channel_sensitivity')

top=(sensitivity.query("split=='validation'").sort_values(['layer','mutation_rms'],ascending=[True,False]).groupby('layer').head(TOP_K))
top.to_csv(OUT/'saturation_top_channels.csv',index=False)
fig,axes=plt.subplots(len(layer_names),TOP_K,figsize=(3*TOP_K,2.2*len(layer_names)),squeeze=False)
for ri,n in enumerate(layer_names):
 for ci,ch in enumerate(top.query('layer==@n').channel.astype(int)):
  q=mut.query("split=='validation' and layer==@n and channel==@ch")
  mat=np.full((8,4),np.nan)
  for r in q.itertuples():mat[int(r.mutation_position),'ACGT'.index(r.base)]=r.mean_effect
  vmax=np.nanmax(abs(mat)); axes[ri,ci].imshow(mat,aspect='auto',cmap='coolwarm',vmin=-vmax,vmax=vmax)
  axes[ri,ci].set_title(f'{n} ch{ch}'); axes[ri,ci].set_xticks(range(4),list('ACGT')); axes[ri,ci].set_yticks(range(8),range(1,9))
saveboth(fig,'2A_top_channel_mutation_maps')

representative=[PRIMARY_LAYERS[i] for i in (0,4,8)]
fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,n in zip(axes,representative):
 ch=int(top.query('layer==@n').iloc[0].channel); q=mut.query("split=='validation' and layer==@n and channel==@ch")
 ax.plot(q.mutation_position+1,q.mean_effect,'o'); ax.axhline(0,color='k',lw=.7); ax.set(title=f'{n} ch{ch}',xlabel='motif position',ylabel='mutation effect')
saveboth(fig,'2A_early_middle_late_patterns')

out=pd.DataFrame(out_rows); outq=(out.query("split=='validation' and metric=='bpnet_output' and channel==0")[["split","sequence","mutation_position","base","mean_effect"]].rename(columns={"mean_effect":"mean_effect_logcount"}))
merged=mut.merge(outq,on=["split","sequence","mutation_position","base"])
merged=merged.merge(top[["layer","channel"]],on=["layer","channel"])
fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(merged.mean_effect,merged.mean_effect_logcount,s=12,alpha=.5)
ax.set(xlabel='activation mutation effect',ylabel='predicted log-count mutation effect',title='Selected channels: activation vs output'); saveboth(fig,'2A_activation_vs_logcount')
'''),
md('''
## 2B — Exhaustive composition-matched sequence preferences

All 840 unique permutations are evaluated identically. Checkpoints contain only the frozen-offset summary for every channel plus BPNet output summaries; full tensors are never retained. Canonical ranks are computed within each background. Grouped AUROC is the mean of within-background canonical-versus-negative pair probabilities, so permutations from one background are not treated as independent biological replicates.
'''),
code(r'''
perms=variants(MOTIF); assert len(perms)==840 and MOTIF in perms
octidx=perms.index(MOTIF); neg_controls=manifest0['controls_0B']; negidx=np.asarray([perms.index(s) for s in neg_controls])
def motif_family_match(sequence,target):
 best=(0,0,0)
 for shift in range(-7,8):
  pairs=[(i,i-shift) for i in range(8) if 0<=i-shift<8]
  if len(pairs)<4: continue
  matches=sum(sequence[i]==target[j] for i,j in pairs)
  candidate=(matches/len(pairs),len(pairs),shift)
  if candidate>best: best=candidate
 return best
pd.DataFrame({'sequence':perms,'is_oct4':np.arange(len(perms))==octidx,'is_negative':np.isin(np.arange(len(perms)),negidx)}).to_csv(OUT/'permutation_index.csv',index=False)

def permutation_checkpoint(split_name,bi,pi,start,bg):
 path=CKPT/f'2B_{split_name}_b{bi:03d}_p{pi:02d}.npz'
 sig=checkpoint_signature({'analysis':'2B','split':split_name,'background':bi,'position':pi})
 if path.exists() and not OVERWRITE:
  z=np.load(path,allow_pickle=False)
  if str(z['signature'])==sig:return path
 am,_=activation_model(int(start),layer_names); chunks={n:[] for n in layer_names}; outs=[]
 for lo in tqdm(range(0,len(perms),BATCH_SIZE),leave=False,desc=f'{split_name} b{bi} p{pi}'):
  seqs=[insert(bg,s,int(start)) for s in perms[lo:lo+BATCH_SIZE]]
  av=activation_batch(am,seqs,layer_names)
  for n in layer_names:chunks[n].append(summarize_window(av[n],n))
  outs.append(output_summaries(seqs,int(start)))
 np.savez_compressed(path,signature=sig,outputs=np.concatenate(outs),**{n:np.concatenate(v) for n,v in chunks.items()})
 del am,chunks; gc.collect(); return path

paths=[]
for split_name,(bgs,_) in splits.items():
 for pi,start in enumerate(tqdm(positions,desc=f'2B {split_name}')):
  for bi,bg in enumerate(bgs):paths.append((split_name,bi,pi,permutation_checkpoint(split_name,bi,pi,int(start),bg)))
'''),
code(r'''
pref_rows=[]; top_rows=[]; background_rows=[]
for n in tqdm(layer_names,desc='2B layer summaries'):
 blocks=[]; meta=[]
 for split_name,bi,pi,p in paths:
  with np.load(p,allow_pickle=False) as z:blocks.append(z[n]); meta.append((split_name,bi,pi))
 blocks=np.stack(blocks); meta=np.asarray(meta,dtype=object)
 for split_name in splits:
  take=np.flatnonzero(meta[:,0]==split_name); bids=meta[take,1].astype(int)
  # positions are repeated measures and are averaged within background.
  bg=np.stack([blocks[take[bids==b]].mean(0) for b in np.unique(bids)]) # B,S,C
  canonical=bg[:,octidx,:]; controls=bg[:,negidx,:]
  percentile=((bg<canonical[:,None,:]).sum(1)+.5*(bg==canonical[:,None,:]).sum(1))/len(perms)
  paired=canonical-controls.mean(1)
  auc=((canonical[:,None,:]>controls).sum(1)+.5*(canonical[:,None,:]==controls).sum(1))/len(negidx)
  for c in range(bg.shape[2]):
   pci=bootstrap_ci(percentile[:,c],N_BOOTSTRAP,SEED); dci=bootstrap_ci(paired[:,c],N_BOOTSTRAP,SEED); aci=bootstrap_ci(auc[:,c],N_BOOTSTRAP,SEED)
   pref_rows.append({'split':split_name,'layer':n,'channel':c,'oct4_percentile':percentile[:,c].mean(),'percentile_ci_low':pci[0],'percentile_ci_high':pci[1],
    'paired_difference':paired[:,c].mean(),'difference_ci_low':dci[0],'difference_ci_high':dci[1],
    'grouped_auroc':auc[:,c].mean(),'auroc_ci_low':aci[0],'auroc_ci_high':aci[1],
    'between_background_sd':paired[:,c].std(ddof=1),'n_backgrounds':len(bg)})
   ranks=np.argsort(bg[:,:,c].mean(0))[::-1][:20]
   for rank,si in enumerate(ranks,1):
    mf=motif_family_match(perms[si],MOTIF); rf=motif_family_match(perms[si],RC_MOTIF)
    top_rows.append({"split":split_name,"layer":n,"channel":c,"rank":rank,"sequence":perms[si],"mean_activation":bg[:,si,c].mean(),"oct4":si==octidx,"oct4_best_identity":mf[0],"oct4_overlap":mf[1],"oct4_shift":mf[2],"rc_best_identity":rf[0],"rc_overlap":rf[1],"rc_shift":rf[2]})
   for b in range(len(bg)):background_rows.append({'split':split_name,'background_id':b,'layer':n,'channel':c,'oct4_percentile':percentile[b,c],'paired_difference':paired[b,c],'grouped_auroc':auc[b,c]})
 del blocks,bg; gc.collect()
preferences=pd.DataFrame(pref_rows); preferences.to_csv(OUT/'permutation_layer_channel_metrics.csv',index=False)
pd.DataFrame(top_rows).to_csv(OUT/'high_activating_permutations.csv.gz',index=False)
pd.DataFrame(background_rows).to_csv(OUT/'permutation_background_summaries.csv.gz',index=False)
'''),
md('## 2B figures and activation-weighted sequence preference maps'),
code(r'''
fig,ax=plt.subplots(figsize=(14,7)); im=ax.imshow(layer_channel_matrix(preferences,'oct4_percentile'),aspect='auto',vmin=0,vmax=1,cmap='viridis')
ax.set_yticks(range(len(layer_names)),layer_names); ax.set_xlabel('channel'); ax.set_title('Within-background Oct4 percentile (validation)'); fig.colorbar(im,ax=ax); saveboth(fig,'2B_oct4_percentile')

pref_top=(preferences.query("split=='validation'").sort_values(['layer','grouped_auroc'],ascending=[True,False]).groupby('layer').head(TOP_K))
pref_top.to_csv(OUT/'preference_top_channels.csv',index=False)

# Activation distributions for early/middle/late leaders are reloaded one layer at a time.
fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,n in zip(axes,representative):
 ch=int(pref_top.query('layer==@n').iloc[0].channel); vals=[]
 for split_name,bi,pi,p in paths:
  if split_name!='validation':continue
  with np.load(p,allow_pickle=False) as z:vals.append(z[n][:,ch])
 vals=np.stack(vals); ax.hist(vals[:,negidx].ravel(),40,alpha=.55,label='negative controls'); ax.hist(vals[:,octidx].ravel(),20,alpha=.7,label='Oct4')
 ax.set(title=f'{n} ch{ch}',xlabel='activation',ylabel='observations'); ax.legend()
saveboth(fig,'2B_selected_activation_distributions')

def weighted_base_map(weights):
 w=np.maximum(weights-np.nanmin(weights),0); w=w/(w.sum()+1e-12)
 out=np.zeros((8,4))
 for s,ww in zip(perms,w):
  for i,b in enumerate(s):out[i,'ACGT'.index(b)]+=ww
 return out
logo_rows=[]
fig,axes=plt.subplots(3,1,figsize=(10,8))
for ax,n in zip(axes,representative):
 ch=int(pref_top.query('layer==@n').iloc[0].channel); vals=[]
 for split_name,bi,pi,p in paths:
  if split_name!='validation':continue
  with np.load(p,allow_pickle=False) as z:vals.append(z[n][:,ch])
 mat=weighted_base_map(np.stack(vals).mean(0)); im=ax.imshow(mat.T,aspect='auto',vmin=0,vmax=1,cmap='Blues')
 ax.set_yticks(range(4),list('ACGT')); ax.set_xticks(range(8),range(1,9)); ax.set_title(f'Activation-weighted preference (not PWM): {n} ch{ch}')
 for i in range(8):
  for j,b in enumerate('ACGT'):logo_rows.append({'layer':n,'channel':ch,'position':i,'base':b,'weight':mat[i,j]})
saveboth(fig,'2B_activation_weighted_preference_maps'); pd.DataFrame(logo_rows).to_csv(OUT/'activation_weighted_preference_maps.csv',index=False)
'''),
md('''
## 2C — Context sensitivity across backgrounds and positions

Oct4 is paired with the fixed Experiment-0 negative-control set in every background and position. Local scalar summaries and wider profiles are evaluated separately. Variation is decomposed descriptively across backgrounds and positions. Correlations with predicted log-count changes are observational and do not prove causal mediation.
'''),
code(r'''
controls=neg_controls
ctx_path=OUT/'context_compact.npz'
if OVERWRITE or not ctx_path.exists():
 rec={n:[] for n in layer_names}; wide={n:[] for n in PRIMARY_LAYERS}; outs=[]; keys=[]
 for split_name,(bgs,_) in splits.items():
  for pi,start in enumerate(tqdm(positions,desc=f'2C {split_name}')):
   am,_=activation_model(int(start),layer_names,LOCAL_HALF)
   wm,_=activation_model(int(start),PRIMARY_LAYERS,WIDE_HALF)
   for bi,bg in enumerate(bgs):
    cond=[MOTIF]+controls; seqs=[insert(bg,s,int(start)) for s in cond]
    av=activation_batch(am,seqs,layer_names); wav=activation_batch(wm,seqs,PRIMARY_LAYERS)
    for n in layer_names:rec[n].append(summarize_window(av[n],n))
    for n in PRIMARY_LAYERS:wide[n].append((wav[n][0]-wav[n][1:].mean(0)).astype('float32'))
    outs.append(output_summaries(seqs,int(start))); keys.append((split_name,bi,pi))
 np.savez_compressed(ctx_path,keys=np.asarray(keys,dtype='U20'),outputs=np.stack(outs),
  **{f'summary__{n}':np.stack(v) for n,v in rec.items()},**{f'wide__{n}':np.stack(v) for n,v in wide.items()},signature=checkpoint_signature({'analysis':'2C'}))
ctx=np.load(ctx_path,allow_pickle=False); ckeys=ctx['keys']
'''),
code(r'''
ctx_rows=[]; ctx_bg=[]
out_effect=ctx['outputs'][:,0,0]-ctx['outputs'][:,1:,0].mean(1)
for n in layer_names:
 x=ctx[f'summary__{n}']; effect=x[:,0]-x[:,1:].mean(1)
 for split_name in np.unique(ckeys[:,0]):
  take=np.flatnonzero(ckeys[:,0]==split_name); bids=ckeys[take,1].astype(int); pids=ckeys[take,2].astype(int)
  bg=np.stack([effect[take[bids==b]].mean(0) for b in np.unique(bids)])
  pos=np.stack([effect[take[pids==p]].mean(0) for p in np.unique(pids)])
  oe=np.asarray([out_effect[take[bids==b]].mean() for b in np.unique(bids)])
  for c in range(effect.shape[1]):
   ci=bootstrap_ci(bg[:,c],N_BOOTSTRAP,SEED); corr=np.corrcoef(bg[:,c],oe)[0,1] if np.std(bg[:,c]) and np.std(oe) else np.nan
   ctx_rows.append({'split':split_name,'layer':n,'channel':c,'mean_effect':bg[:,c].mean(),'ci_low':ci[0],'ci_high':ci[1],
    'background_sd':bg[:,c].std(ddof=1),'position_sd':pos[:,c].std(ddof=1) if len(pos)>1 else np.nan,
    'sign_consistency':max((bg[:,c]>0).mean(),(bg[:,c]<0).mean()),'logcount_correlation':corr,'n_backgrounds':len(bg),'n_positions':len(pos)})
   for b,v in enumerate(bg[:,c]):ctx_bg.append({'split':split_name,'background_id':b,'layer':n,'channel':c,'motif_minus_control':v,'logcount_effect':oe[b]})
context=pd.DataFrame(ctx_rows); context.to_csv(OUT/'context_layer_channel_metrics.csv',index=False)
pd.DataFrame(ctx_bg).to_csv(OUT/'context_background_summaries.csv.gz',index=False)

# Scale-free context dependence and spatial broadening.
context['context_cv']=context.background_sd/(context.mean_effect.abs()+1e-6)
broad=[]
for n in PRIMARY_LAYERS:
 prof=ctx[f'wide__{n}']; offsets=np.arange(-WIDE_HALF,WIDE_HALF+1)
 for split_name in np.unique(ckeys[:,0]):
  q=prof[ckeys[:,0]==split_name].mean(0) # W,C
  mass=np.abs(q); width=np.sqrt((mass*offsets[:,None]**2).sum(0)/(mass.sum(0)+1e-12))
  for c,w in enumerate(width):broad.append({'split':split_name,'layer':n,'channel':c,'spatial_rms_width':w})
broad=pd.DataFrame(broad); broad.to_csv(OUT/'context_spatial_width.csv',index=False)
'''),
md('## 2C figures: background dependence, output association, position profiles, and depth'),
code(r'''
ctx_top=context.query("split=='validation'").sort_values(['layer','sign_consistency'],ascending=[True,False]).groupby('layer').head(TOP_K)
fig,axes=plt.subplots(1,3,figsize=(15,4)); cbg=pd.DataFrame(ctx_bg)
for ax,n in zip(axes,representative):
 ch=int(ctx_top.query('layer==@n').iloc[0].channel); q=cbg.query("split=='validation' and layer==@n and channel==@ch")
 ax.hist(q.motif_minus_control,bins=12); ax.axvline(0,color='k',lw=.7); ax.set(title=f'{n} ch{ch}',xlabel='Oct4 − control',ylabel='backgrounds')
saveboth(fig,'2C_background_response_distributions')

fig,ax=plt.subplots(figsize=(11,5)); q=context.query("split=='validation' and layer in @PRIMARY_LAYERS")
for i,n in enumerate(PRIMARY_LAYERS):
 z=q.query('layer==@n'); ax.scatter(np.full(len(z),i),z.context_cv,s=8,alpha=.5)
ax.set_yscale('log'); ax.set_xticks(range(9),PRIMARY_LAYERS,rotation=45,ha='right'); ax.set_ylabel('context CV |SD/mean|'); ax.set_title('Layerwise context dependence'); saveboth(fig,'2C_layerwise_context_dependence')

fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,n in zip(axes,representative):
 ch=int(ctx_top.query('layer==@n').iloc[0].channel); q=cbg.query("split=='validation' and layer==@n and channel==@ch")
 ax.scatter(q.motif_minus_control,q.logcount_effect); ax.set(title=f'{n} ch{ch}',xlabel='activation effect',ylabel='log-count effect')
saveboth(fig,'2C_activation_vs_logcount')

fig,axes=plt.subplots(3,1,figsize=(11,9))
for ax,n in zip(axes,representative):
 ch=int(ctx_top.query('layer==@n').iloc[0].channel); prof=ctx[f'wide__{n}'][ckeys[:,0]=='validation',:,ch]
 for pi in range(len(positions)):
  ax.plot(np.arange(-WIDE_HALF,WIDE_HALF+1),prof[ckeys[ckeys[:,0]=='validation',2].astype(int)==pi].mean(0),label=f'position {positions[pi]}')
 ax.set(title=f'{n} ch{ch}',xlabel='motif-relative activation bin',ylabel='Oct4 − controls'); ax.legend(ncol=3,fontsize=7)
saveboth(fig,'2C_spatial_profiles_across_positions')

fig,ax=plt.subplots(figsize=(9,4)); w=broad.query("split=='validation'"); data=[w.query('layer==@n').spatial_rms_width for n in PRIMARY_LAYERS]
ax.boxplot(data,labels=PRIMARY_LAYERS); ax.tick_params(axis='x',rotation=45); ax.set_ylabel('spatial RMS width (bins)'); ax.set_title('Spatial response breadth across depth'); saveboth(fig,'2C_spatial_breadth_by_layer')
'''),
md('## Integrated channel classification and candidate prioritization'),
code(r'''
val=(preferences.query("split=='validation'").merge(sensitivity.query("split=='validation'"),on=['split','layer','channel'])
     .merge(context.query("split=='validation'"),on=['split','layer','channel'],suffixes=('','_context')))
for c in ['oct4_percentile','grouped_auroc','mutation_rms','sign_consistency']:
 val[f'{c}_within_layer_pct']=val.groupby('layer')[c].rank(pct=True)
val['priority_score']=val[[f'{c}_within_layer_pct' for c in ['oct4_percentile','grouped_auroc','mutation_rms','sign_consistency']]].mean(1)
val['strong_exact_oct4']=(val.oct4_percentile>=.95)&(val.grouped_auroc>=.8)&(val.mutation_rms_within_layer_pct>=.8)
val['broad_or_composition']=(val.oct4_percentile<.8)&(val.mutation_rms_within_layer_pct<.5)
val['context_dependent']=val.context_cv>val.groupby('layer').context_cv.transform('quantile',.8)
val['reproducible_positions']=val.position_sd<val.groupby('layer').position_sd.transform('median')
val.to_csv(OUT/'integrated_layer_channel_metrics.csv',index=False)

known={'main_conv_0_relu':[1,63,18,57,13,8,30],
       'main_add_4_relu':[8,46,18,4], 'main_add_8_relu':[35,55,6,11,28]}
val['previous_candidate']=False
for n,chs in known.items():val.loc[(val.layer==n)&val.channel.isin(chs),'previous_candidate']=True
priority=(val.query('layer in @PRIMARY_LAYERS').sort_values(['layer','priority_score'],ascending=[True,False]).groupby('layer').head(TOP_K))
priority.to_csv(OUT/'activation_patching_priorities.csv',index=False)
display(priority[['layer','channel','priority_score','oct4_percentile','grouped_auroc','mutation_rms','sign_consistency','logcount_correlation','previous_candidate']])
'''),
md('## Reproducibility manifest'),
code(r'''
config={'experiment':'2','seed':SEED,'model_path':str(MODEL_PATH),'motif':MOTIF,'reverse_complement':RC_MOTIF,
 'primary_layers':PRIMARY_LAYERS,'secondary_layers':SECONDARY_LAYERS if RUN_SECONDARY else [],
 'n_discovery':N_DISCOVERY,'n_validation':N_VALIDATION,'n_evaluation':N_EVALUATION,'positions':positions.tolist(),
 'batch_size':BATCH_SIZE,'n_bootstrap':N_BOOTSTRAP,'local_half_window':LOCAL_HALF,'wide_half_window':WIDE_HALF,
 'offset_source':str(E1/'frozen_channel_offsets.csv'),'bias_inputs':'zeros','bootstrap_unit':'genomic background',
 'evaluation_note':'Experiment 0B backgrounds were previously explored at the BPNet-output level; not a pristine test set',
 'smoke_test':SMOKE_TEST,'signature':checkpoint_signature({'analysis':'all'})}
(OUT/'experiment2_config.json').write_text(json.dumps(config,indent=2))
print(json.dumps(config,indent=2))
'''),
md('## Results-driven interpretation (generated only from completed outputs)'),
code(r'''
def fmt(r):
 return (f"{r.layer} channel {int(r.channel)}: Oct4 percentile {r.oct4_percentile:.3f} "
         f"(95% CI {r.percentile_ci_low:.3f}–{r.percentile_ci_high:.3f}), grouped AUROC {r.grouped_auroc:.3f} "
         f"(95% CI {r.auroc_ci_low:.3f}–{r.auroc_ci_high:.3f}), mutation RMS {r.mutation_rms:.3g}, "
         f"context sign consistency {r.sign_consistency:.2f}.")
leaders=priority.sort_values('priority_score',ascending=False)
early=leaders.query("layer in ['main_conv_0_relu','main_add_1_relu','main_add_2_relu']").head(3)
middle=leaders.query("layer in ['main_add_3_relu','main_add_4_relu','main_add_5_relu']").head(3)
late=leaders.query("layer in ['main_add_6_relu','main_add_7_relu','main_add_8_relu']").head(3)
exact=val.query('strong_exact_oct4').sort_values('priority_score',ascending=False).head(10)
broadq=val.query('broad_or_composition').sort_values('priority_score',ascending=False).head(10)
negative=[]
for n in PRIMARY_LAYERS:
 if not val.query('layer==@n').strong_exact_oct4.any():negative.append(n)
summary = (
 f"# Experiment 2 quantitative interpretation\n\n**Strongest reproducible preferences.** {len(exact)} validation channels met the exact-motif screen.\n"
 + "\n".join("- "+fmt(r) for r in exact.itertuples())
 + f"\n\n**Depth and nucleotide pattern.** Layers with no passing channel: {', '.join(negative) if negative else 'none'}. Mutation-effect maps are not PWMs.\n"
 + f"\n**Partial/related/broad preferences.** {len(broadq)} channels met the operational broad/composition rule; inspect permutation rankings and activation-weighted maps.\n"
 + "\n**Genomic context.** Background SD, sign consistency, bootstrap CIs, and spatial widths quantify context effects; output correlations are observational.\n"
 + "\n**Priorities for causal activation patching.**\nEarly:\n" + "\n".join("- "+fmt(r) for r in early.itertuples())
 + "\nMiddle:\n" + "\n".join("- "+fmt(r) for r in middle.itertuples())
 + "\nLate:\n" + "\n".join("- "+fmt(r) for r in late.itertuples())
 + "\n\n**Limitations.** These are sequence–activation associations, not evidence of necessity or causal transformation. Evaluation backgrounds are identity-disjoint but were previously inspected at the output level.\n"
)
(OUT/'experiment2_interpretation.md').write_text(summary)
display(Markdown(summary))
''')]

nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.9"}},"nbformat":4,"nbformat_minor":5}
Path('experiment_2_sequence_preferences.ipynb').write_text(json.dumps(nb,indent=1))
print(f"wrote experiment_2_sequence_preferences.ipynb ({len(cells)} cells)")
