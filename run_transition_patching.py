#!/usr/bin/env python3
"""Causal whole-state and local probe-subspace patching at one BPNet layer."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from motif_depth_tracing_core import *
from run_motif_depth_tracing import load_model, outputs

def project(delta,directions):
 q,_=coefficient_subspace(directions)
 return (delta@q)@q.T

def main():
 import tensorflow as tf
 p=argparse.ArgumentParser(); p.add_argument('--model',default='bpnet.model.h5'); p.add_argument('--backgrounds',default='data/paired_bpnet_backgrounds/old_bpnet_backgrounds_1000.fa'); p.add_argument('--out',default='results/motif_depth_tracing_old_pilot'); p.add_argument('--layer',required=True); p.add_argument('--seed',type=int,default=20261202); a=p.parse_args()
 out=Path(a.out); model=load_model(a.model); layer=model.get_layer(a.layer)
 encoder=tf.keras.Model(model.inputs,layer.output); downstream=tf.keras.Model(layer.output,model.outputs)
 geom=pd.read_csv(out/'geometry.csv').set_index('layer').loc[a.layer]
 half=int(__import__('json').loads((out/'extraction_complete.json').read_text())['local_half_width'])
 records=read_fasta(a.backgrounds); backgrounds=[x[1] for x in records]
 manifest=pd.read_csv(out/'stimulus_manifest.csv'); test=manifest[(manifest.split=='test')&(manifest.motif_name=='OCT4')]
 motif=test[test.condition_type=='motif']; scramble=test[test.condition_type=='scramble'].sort_values('condition_id').groupby('background_index').head(1)
 scramble=scramble.set_index('background_index').loc[motif.background_index].reset_index()
 motif_seqs=[materialize_sequence(backgrounds[int(r.background_index)],r) for _,r in motif.iterrows()]; scramble_seqs=[materialize_sequence(backgrounds[int(r.background_index)],r) for _,r in scramble.iterrows()]
 mx=one_hot(motif_seqs); sx=one_hot(scramble_seqs); ma=np.asarray(encoder(model_inputs(model,mx),training=False)); sa=np.asarray(encoder(model_inputs(model,sx),training=False))
 base_p,base_c=outputs(downstream(ma,training=False)); scramble_p,scramble_c=outputs(downstream(sa,training=False))
 idx,_=aligned_indices(int(motif.iloc[0].insertion_start),len(DEFAULT_MOTIFS['OCT4']),geom,half)
 with np.load(out/'probe_coefficients.npz',allow_pickle=False) as z: directions={'motif_subspace':z[f'presence__{a.layer}'],'profile_subspace':z[f'profile__{a.layer}']}
 rng=np.random.default_rng(a.seed); directions['random_subspace']=rng.normal(size=directions['motif_subspace'].shape)
 rows=[]
 variants={'whole_scramble_patch':sa.copy()}
 local_delta=(ma[:,idx,:]-sa[:,idx,:]).reshape(len(ma),-1)
 for name,direction in directions.items():
  changed=ma.copy(); changed[:,idx,:]=(ma[:,idx,:].reshape(len(ma),-1)-project(local_delta,direction)).reshape(len(ma),len(idx),ma.shape[-1]); variants[name]=changed
 for name,activation in variants.items():
  pp,cc=outputs(downstream(activation,training=False)); profile_shift=np.linalg.norm(pp-base_p,axis=1)/(np.linalg.norm(scramble_p-base_p,axis=1)+1e-8); count_shift=np.mean(cc-base_c,axis=1)
  for metric,value in [('fraction_toward_scramble_profile',profile_shift),('count_change',count_shift)]:
   mean,lo,hi=bootstrap_mean_ci(value,motif.background_index.to_numpy(),seed=a.seed); rows.append(dict(layer=a.layer,intervention=name,metric=metric,mean=mean,ci_low=lo,ci_high=hi,n_backgrounds=len(value)))
 pd.DataFrame(rows).to_csv(out/'patching_summary.csv',index=False)
 save_json(out/'patching_metadata.json',{'layer':a.layer,'pair':'OCT4 versus first deterministic matched scramble','bootstrap_unit':'genomic background','n_bootstrap':2000})
if __name__=='__main__': main()
