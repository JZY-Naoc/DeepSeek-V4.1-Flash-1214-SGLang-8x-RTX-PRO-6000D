import torch,hashlib,sys,statistics as st
from pathlib import Path
from flashinfer.jit.core import gen_jit_spec
src=Path('fc1.cu').resolve()
if len(sys.argv)==1:
 mod=gen_jit_spec('night_fc1_'+hashlib.sha256(src.read_bytes()).hexdigest()[:10],[src]).build_and_load()
 print('compiled');sys.exit()
import tvm_ffi
mod=tvm_ffi.load_module(str(Path('lib/fc1.so').resolve()))
from mxlayer import *
from night_pack import prep
def test():
 torch.manual_seed(946)
 data,(w,v,s,t)=layer(6)
 g=torch.ones(96,device='cuda',dtype=torch.float32)
 top=torch.full_like(g,10.)
 wp=torch.empty_like(w,dtype=torch.uint8).view(-1)
 # int64-packed weight tensor needs a byte view, not one byte per word.
 wp=torch.empty_like(w.view(torch.uint8)).view(96,-1)
 sp=torch.empty_like(s.view(torch.uint8)).view(96,-1)
 for j in range(96):
  a=w[j].view(torch.uint8)
  raw=torch.stack([a&15,a>>4],dim=-1).reshape(2304,5120)
  pair=raw.reshape(-1,2,8,160,2,4,4).permute(0,3,2,5,4,6,1)
  wp[j]=(pair[...,0]|(pair[...,1]<<4)).contiguous().flatten()
  sw=torch.from_numpy(np.concatenate([data[j,tag,'scale']for tag in ['w1','w3']])).cuda()
  sp[j]=sw.reshape(-1,2,8,160).permute(0,3,2,1).contiguous().flatten()
 tmp=[np.load(Path(os.environ['ROUTE_FIXTURES'])/('pre%d.npz'%i))for i in (3,4,5)]
 routes=np.concatenate([f[k][:,6]for f in tmp for k in f.files])
 routes=routes[(np.diff(np.sort(routes,axis=1),axis=1)>0).all(1)&(routes.min(1)>=0)&(routes.max(1)<384)]
 f4=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device='cuda')
 torch.backends.cuda.matmul.allow_tf32=False
 for r in [5,16,32]:
  x=torch.randn((r,5120),device='cuda',dtype=torch.bfloat16)*.13
  xf,sf=prep(x);p=torch.rand((r,6),device='cuda');p=p/p.sum(1,keepdim=True)
  ids=torch.from_numpy(routes[45:45+r].copy()).cuda().int()
  dst=torch.empty(r,6,2304,dtype=torch.float32,device='cuda')
  def run():mod.single(wp,sp,xf,sf,ids,dst,8)
  def ref():
   out=torch.empty_like(x)
   cutlass_fused_moe(input=xf,token_selected_experts=ids,token_final_scales=p,
    fc1_expert_weights=w,fc2_expert_weights=v,output_dtype=torch.bfloat16,
    quant_scales=[s,g,t,g],input_sf=sf,swiglu_limit=top,tp_size=2,tp_rank=0,ep_size=4,ep_rank=0,
    use_mxfp8_act_scaling=True,activation_type=ActivationType.Swiglu,
    tune_max_num_tokens=8192,output=out,profile_ids=[4,10],use_fused_finalize=False)
   return out
  run();torch.cuda.synchronize()
  diff=0;err=0;count=0
  for i,slot in torch.nonzero(ids<96).cpu().tolist():
   j=int(ids[i,slot]);a=w[j].view(torch.uint8)
   raw=torch.stack([a&15,a>>4],dim=-1).reshape(2304,5120)
   sw=torch.from_numpy(np.concatenate([data[j,tag,'scale']for tag in ['w1','w3']])).cuda()
   fw=f4[raw.long()].reshape(2304,160,32)*torch.exp2(sw.float()-127)[:,:,None]
   fx=xf[i].float().view(160,32)*torch.exp2(sf.view(40,32,4,4)[:,i%32,i//32,:].contiguous().view(-1,1).float()-127)
   y=fw.reshape(2304,5120)@fx.flatten()
   diff+=int((dst[i,slot].bfloat16()!=y.bfloat16()).sum())
   err=max(err,float((dst[i,slot]-y).abs().max()));count+=1
  assert torch.isfinite(ref()).all()
  print('M',r,'local',count,'outputs',count*2304,'bf16_diff',diff,'float_error',err,'us:fc1_only/full_moe',bench(run),bench(ref),flush=True)
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
   for _ in range(12):ref()
   torch.cuda.synchronize()
  kern=[e.device_time_total for e in prof.events() if 'GroupProblemShape' in e.name]
  print('native',len(kern),[round(st.median(kern[j::2]),3)for j in range(2)]if len(kern)==24 else [],flush=True)
with torch.cuda.stream(torch.cuda.Stream()):test()
