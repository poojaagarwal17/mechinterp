from pathlib import Path
from itertools import permutations
import json, numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
DNA='ACGT'; B2I={b:i for i,b in enumerate(DNA)}
def one_hot(seqs):
 a=np.zeros((len(seqs),len(seqs[0]),4),np.float32)
 for i,s in enumerate(seqs):
  for j,b in enumerate(s): a[i,j,B2I[b]]=1
 return a
def insert(seq,x,start): return seq[:start]+x+seq[start+len(x):]
def variants(m): return sorted({''.join(x) for x in permutations(m)})
def inputs(model,x):
 z=[x.astype(np.float32)]
 for t in model.inputs[1:]: z.append(np.zeros([len(x)]+[int(v) for v in t.shape[1:]],t.dtype.as_numpy_dtype))
 return z[0] if len(z)==1 else z
def load_backgrounds(meta,fasta):
 import pysam
 items=json.loads(Path(meta).read_text())['backgrounds']; f=pysam.FastaFile(str(fasta))
 try: seqs=[f.fetch(x['chrom'],int(x['start']),int(x['end'])).upper() for x in items]
 finally: f.close()
 return seqs,items
def layers_all():
 x=['main_conv_0','main_conv_0_relu']
 for i in range(1,9): x += [f'main_dil_conv_{i}',f'main_add_{i}',f'main_add_{i}_relu']
 return x
def geometry(model,names,input_len):
 rows=[]
 for n in names:
  t=model.get_layer(n).output; L=int(t.shape[1]); R=input_len-L+1
  rows.append(dict(layer=n,output_length=L,n_channels=int(t.shape[-1]),receptive_field=R,left_offset=(R-1)/2))
 return pd.DataFrame(rows)
def local_spec(start,motif_len,info,half=12):
 midpoint=start+(motif_len-1)/2; coord=midpoint-info['left_offset']; anchor=int(np.floor(coord))
 idx=np.arange(anchor-half,anchor+half+1,dtype=np.int32)
 centers=idx+info['left_offset']; motif=np.flatnonzero((centers>=start)&(centers<start+motif_len))
 if len(motif)!=motif_len: raise ValueError((start,info,len(motif)))
 return idx,motif
def local_model(model,names,geom,start,motif_len,half=12,channels=None,fixed_start=None):
 g=geom.set_index('layer').to_dict('index'); outs=[]; motif_idx={}
 for n in names:
  idx,mi=local_spec(start,motif_len,g[n],half); motif_idx[n]=mi
  y=tf.gather(model.get_layer(n).output,idx,axis=1)
  if channels and n in channels: y=tf.gather(y,np.asarray(channels[n],np.int32),axis=2)
  outs.append(y)
 return keras.Model(model.inputs,outs),motif_idx
def predict_local(am,model,names,seqs,batch=32):
 out={n:[] for n in names}
 for i in range(0,len(seqs),batch):
  y=am(inputs(model,one_hot(seqs[i:i+batch])),training=False); y=y if isinstance(y,(list,tuple)) else [y]
  for n,v in zip(names,y): out[n].append(np.asarray(v,np.float32))
 return {n:np.concatenate(v) for n,v in out.items()}
def bootstrap_ci(x,n=2000,seed=37):
 r=np.random.default_rng(seed); ix=r.integers(0,len(x),(n,len(x))); return np.quantile(np.nanmean(x[ix],axis=1),[.025,.975],axis=0)
def matched_auc(motif,controls,direction):
 return ((controls*direction<motif*direction).sum(0)+.5*(controls*direction==motif*direction).sum(0))/len(controls)
def stage(name):
 if name=='main_conv_0': return 0,'conv_pre_relu'
 if name=='main_conv_0_relu': return 0,'conv_post_relu'
 b=int(name.split('_')[-2] if name.endswith('_relu') else name.split('_')[-1])
 return b,('dilated_conv' if 'dil_conv' in name else 'add_post_relu' if name.endswith('_relu') else 'add_pre_relu')
