"""Replay one original EP rank, TP shard 0. Synthetic activations only."""
from scales import *
import torch, statistics as st,sys,traceback
from flashinfer import mxfp8_quantize,block_scale_interleave
from flashinfer.fused_moe import cutlass_fused_moe
from flashinfer.fused_moe.core import ActivationType
def layer(e=6):
 paths=collections.defaultdict(list)
 for k,p in d.items():
  if k.startswith(f'layers.{e}.ffn.experts.') and int(k.split('.')[4])<96:paths[p].append(k)
 data={}
 for p,keys in paths.items():
  with (m/p).open('rb')as f:
   start,h=header(f)
   for k in keys:
    _,_,_,_,ex,w,typ=k.split('.');a,b=h[k]['data_offsets']
    x=np.frombuffer(os.pread(f.fileno(),b-a,start+a),np.uint8).reshape(h[k]['shape'])
    data[int(ex),w,typ]=(x[:1152] if w!='w2' else x[:,:x.shape[1]//2]).copy()
 def get(names,t):
  u=np.stack([np.concatenate([data[i,w,t]for w in names])for i in range(96)])
  x=torch.from_numpy(u).cuda()
  if t=='scale':return block_scale_interleave(x).reshape_as(x).view(torch.int32)
  return x.view(torch.int64)
 return data,[get(names,t)for t in ('weight','scale')for names in (['w1','w3'],['w2'])]
def bench(fn,n=24):
 for i in range(7):fn()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
  for i in range(n):fn()
 a,b=[torch.cuda.Event(enable_timing=True)for i in range(2)]
 ts=[]
 for i in range(14):
  a.record();graph.replay();b.record();b.synchronize()
  ts.append(a.elapsed_time(b)*1000/n)
 return round(st.median(ts[3:]),3)
