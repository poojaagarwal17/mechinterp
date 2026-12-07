#!/usr/bin/env python3
"""Run extraction, leakage-safe probes, and transition/mixing analysis."""
from __future__ import annotations
import argparse, os
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2"); os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np
import pandas as pd
from motif_depth_tracing_core import *

def load_model(path):
 from tensorflow import keras
 from correlate_oct4_first_layer_filters import load_model_compat
 path=Path(path)
 if path.is_dir(): return keras.models.load_model(str(path),custom_objects={'tf':__import__('tensorflow')},compile=False)
 return load_model_compat(path)

def motif_config(a):
 motif={a.motif_name:a.motif_sequence.upper()}; controls=None
 if a.scramble_file:
  values=[x.strip().upper() for x in Path(a.scramble_file).read_text().splitlines() if x.strip()]
  controls={a.motif_name:values}
 return motif,controls

def outputs(prediction):
 vals=list(prediction.values()) if isinstance(prediction,dict) else list(prediction) if isinstance(prediction,(list,tuple)) else [prediction]
 profiles=[]; counts=[]
 for value in vals:
  a=np.asarray(value)
  (profiles if a.ndim>=3 or (a.ndim==2 and a.shape[1]>16) else counts).append(a.reshape(len(a),-1))
 if not profiles: raise ValueError("No profile-like model output found")
 p=np.concatenate(profiles,1).astype(np.float32)
 c=(np.concatenate(counts,1) if counts else np.log1p(np.maximum(p,0).sum(1,keepdims=True))).astype(np.float32)
 return p,c

def extraction(a):
 import tensorflow as tf
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True); chunks=out/'chunks'; chunks.mkdir(exist_ok=True)
 records=read_fasta(a.backgrounds)[:100]; backgrounds=[x[1] for x in records]; motifs,controls=motif_config(a)
 manifest=make_pilot_manifest(a.backgrounds,motifs=motifs,n_scrambles=a.n_scrambles,seed=a.seed,controls=controls)
 if a.smoke: manifest=manifest[manifest.background_index<2].copy()
 manifest.to_csv(out/'stimulus_manifest.csv',index=False)
 model=load_model(a.model); names=architectural_layers(model)
 geom=infer_geometry(model,names,len(backgrounds[0])); geom.to_csv(out/'geometry.csv',index=False)
 extractor=tf.keras.Model(model.inputs,[model.get_layer(x).output for x in names])
 done=set()
 for path in chunks.glob('chunk_*.npz'):
  with np.load(path,allow_pickle=False) as z: done.update(z['example_id'].astype(str))
 pending=manifest[~manifest.example_id.isin(done)]
 for begin in range(0,len(pending),a.chunk_size):
  frame=pending.iloc[begin:begin+a.chunk_size]
  seqs=[materialize_sequence(backgrounds[int(r.background_index)],r) for _,r in frame.iterrows()]
  encoded=one_hot(seqs); mi=model_inputs(model,encoded)
  acts=extractor(mi,training=False); acts=acts if isinstance(acts,(list,tuple)) else [acts]
  profile,count=outputs(model(mi,training=False))
  payload={'example_id':frame.example_id.to_numpy(dtype='U'),'profile':profile,'counts':count}
  gi=geom.set_index('layer')
  for name,values in zip(names,acts):
   values=np.asarray(values,np.float32); local=[]
   for j,(_,row) in enumerate(frame.iterrows()):
    idx,_=aligned_indices(int(row.insertion_start),len(motifs[row.motif_name]),gi.loc[name],a.local_half_width)
    local.append(values[j,idx,:])
   payload[f'local__{name}']=np.stack(local); payload[f'global__{name}']=values.mean(1)
  target=chunks/f'chunk_{len(done):06d}_{len(done)+len(frame):06d}.npz'; np.savez_compressed(target,**payload)
  done.update(frame.example_id); print(f'saved {target} ({len(done)}/{len(manifest)})',flush=True)
 save_json(out/'extraction_complete.json',{'n_examples':len(manifest),'n_layers':len(names),'smoke':a.smoke,'local_half_width':a.local_half_width,'model':str(a.model)})

def load_cache(out):
 out=Path(out); m=pd.read_csv(out/'stimulus_manifest.csv'); arrays={}; ids=[]
 for path in sorted((out/'chunks').glob('chunk_*.npz')):
  with np.load(path,allow_pickle=False) as z:
   ids.extend(z['example_id'].astype(str));
   for key in z.files:
    if key!='example_id': arrays.setdefault(key,[]).append(z[key])
 arrays={k:np.concatenate(v) for k,v in arrays.items()}; order=pd.Series(np.arange(len(ids)),index=ids)
 m=m[m.example_id.isin(order.index)].copy(); ix=order.loc[m.example_id].to_numpy()
 return m.reset_index(drop=True),{k:v[ix] for k,v in arrays.items()}

def paired(m,arrays,layer):
 motif=m.index[m.condition_type.eq('motif')].to_numpy()
 lookup={(r.background_index,r.motif_name,r.condition_type):i for i,r in m.iterrows() if r.condition_type in ('background','motif')}
 base=np.array([lookup[(m.loc[i,'background_index'],m.loc[i,'motif_name'],'background')] for i in motif])
 x=arrays[f'local__{layer}'].reshape(len(m),-1); p=arrays['profile']; c=arrays['counts']
 pn=p/(p.sum(1,keepdims=True)+1e-8)
 cy=np.log1p(np.maximum(c[motif],0)).sum(1)-np.log1p(np.maximum(c[base],0)).sum(1)
 meta=m.loc[motif,['background_index','split','motif_name']].reset_index(drop=True)
 return meta,x[motif]-x[base],cy,pn[motif]-pn[base]

def probe(a):
 from sklearn.decomposition import PCA
 from sklearn.linear_model import LogisticRegression,Ridge
 from sklearn.metrics import average_precision_score,balanced_accuracy_score,roc_auc_score
 from sklearn.preprocessing import LabelEncoder,StandardScaler
 out=Path(a.out); m,arrays=load_cache(out); layers=pd.read_csv(out/'geometry.csv').layer.tolist(); rows=[]; saved={}; rng=np.random.default_rng(a.seed)
 for li,layer in enumerate(layers):
  f=arrays[f'local__{layer}'].reshape(len(m),-1); tr=m.split.eq('train').to_numpy(); va=m.split.eq('validation').to_numpy(); te=m.split.eq('test').to_numpy(); active=m.condition_type.isin(['motif','scramble']).to_numpy()
  sc=StandardScaler().fit(f[tr&active]); z=sc.transform(f); best=None; best_score=-np.inf
  for cval in (.01,.1,1,10):
   q=LogisticRegression(C=cval,max_iter=3000,class_weight='balanced',random_state=a.seed).fit(z[tr&active],m.is_motif[tr&active]); s=roc_auc_score(m.is_motif[va&active],q.predict_proba(z[va&active])[:,1])
   if s>best_score: best,best_score=q,s
  prob=best.predict_proba(z[te&active])[:,1]
  rows += [dict(layer_index=li,layer=layer,target='motif_presence_auroc',score=roc_auc_score(m.is_motif[te&active],prob),baseline=.5,split_evaluated='test'),dict(layer_index=li,layer=layer,target='motif_presence_ap',score=average_precision_score(m.is_motif[te&active],prob),baseline=float(m.is_motif[te&active].mean()),split_evaluated='test')]
  saved[f'presence__{layer}']=(best.coef_/sc.scale_[None,:]).astype(np.float32)
  meta,x,cy,sy=paired(m,arrays,layer); ptr=meta.split.eq('train').to_numpy(); pva=meta.split.eq('validation').to_numpy(); pte=meta.split.eq('test').to_numpy(); psc=StandardScaler().fit(x[ptr]); pz=psc.transform(x); saved[f'scale__{layer}']=psc.scale_.astype(np.float32)
  pca=PCA(n_components=.925,svd_solver='full').fit(sy[ptr]); spy=pca.transform(sy)
  for target,y in [('count_r2',cy[:,None]),('profile_pc_r2',spy)]:
   selected=None; score=-np.inf
   for alpha in (.01,.1,1,10,100):
    q=Ridge(alpha=alpha).fit(pz[ptr],y[ptr]); s=q.score(pz[pva],y[pva])
    if s>score: selected,score=q,s
   rows.append(dict(layer_index=li,layer=layer,target=target,score=selected.score(pz[pte],y[pte]),baseline=0.,split_evaluated='test'))
   saved[('count' if target.startswith('count') else 'profile')+f'__{layer}']=(np.atleast_2d(selected.coef_)/psc.scale_[None,:]).astype(np.float32)
  shuffled=m.is_motif.to_numpy().copy(); shuffled[tr&active]=rng.permutation(shuffled[tr&active]); perm=LogisticRegression(C=best.C,max_iter=3000,class_weight='balanced',random_state=a.seed).fit(z[tr&active],shuffled[tr&active])
  rows.append(dict(layer_index=li,layer=layer,target='motif_presence_permutation_auroc',score=roc_auc_score(m.is_motif[te&active],perm.predict_proba(z[te&active])[:,1]),baseline=.5,split_evaluated='test'))
 pd.DataFrame(rows).to_csv(out/'probe_metrics.csv',index=False); np.savez_compressed(out/'probe_coefficients.npz',**saved)
 save_json(out/'probe_metadata.json',{'seed':a.seed,'profile_pca_variance_target':.925,'split':'60/20/20 by background'})

def mixing(a):
 out=Path(a.out); metrics=pd.read_csv(out/'probe_metrics.csv'); geom=pd.read_csv(out/'geometry.csv'); rows=[]; rng=np.random.default_rng(a.seed); profile_max=metrics.query("target=='profile_pc_r2'").score.max()
 with np.load(out/'probe_coefficients.npz',allow_pickle=False) as coef:
  for li,layer in enumerate(geom.layer):
   motif=coef[f'presence__{layer}']; profile=coef[f'profile__{layer}']; overlap,angles=principal_angle_overlap(motif,profile); random=[principal_angle_overlap(motif,rng.normal(size=profile.shape))[0] for _ in range(500)]
   identity=metrics.query("layer==@layer and target=='motif_presence_auroc'").score.iloc[0]; perm=metrics.query("layer==@layer and target=='motif_presence_permutation_auroc'").score.iloc[0]; shape=metrics.query("layer==@layer and target=='profile_pc_r2'").score.iloc[0]; threshold=np.quantile(random,.95)
   rows.append(dict(layer_index=li,layer=layer,receptive_field=geom.loc[li,'receptive_field'],motif_information=identity,motif_permutation=perm,profile_information=shape,subspace_overlap=overlap,random_overlap_p95=threshold,support_jaccard=channel_support_overlap(motif,profile),motif_pr=participation_ratio(np.linalg.svd(motif,compute_uv=False)),profile_pr=participation_ratio(np.linalg.svd(profile,compute_uv=False)),smallest_principal_angle=float(np.min(angles)) if len(angles) else np.nan,motif_above_baseline=identity>max(.55,perm+.05),profile_substantial=shape>=.5*profile_max,overlap_above_random=overlap>threshold))
 table=pd.DataFrame(rows); table['mixing_index']=np.maximum(table.motif_information-.5,0)*np.maximum(table.profile_information,0)*table.subspace_overlap; table.to_csv(out/'transition_summary.csv',index=False)

def parser():
 p=argparse.ArgumentParser(); p.add_argument('command',choices=['extract','probe','mixing','all']); p.add_argument('--model'); p.add_argument('--backgrounds',default='data/paired_bpnet_backgrounds/new_bpnet_backgrounds_2114.fa'); p.add_argument('--out',required=True); p.add_argument('--motif-name'); p.add_argument('--motif-sequence'); p.add_argument('--scramble-file'); p.add_argument('--seed',type=int,default=20261202); p.add_argument('--n-scrambles',type=int,default=20); p.add_argument('--chunk-size',type=int,default=16); p.add_argument('--local-half-width',type=int,default=16); p.add_argument('--smoke',action='store_true'); return p
def main():
 a=parser().parse_args()
 if a.command in ('extract','all'): extraction(a)
 if a.command in ('probe','all'): probe(a)
 if a.command in ('mixing','all'): mixing(a)
if __name__=='__main__': main()
