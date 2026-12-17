from pathlib import Path
import torch,hashlib,sys,os,statistics
from flashinfer.jit.core import gen_jit_spec
src=Path('gemv.cu').resolve()
mod=gen_jit_spec("night_gemv_"+hashlib.sha256(src.read_bytes()).hexdigest()[:10],[src]).build_and_load()
if len(sys.argv)<2:print("compiled");sys.exit()
from scales import header,m,d,np
from night_pack import prep
def load(n):
 a=[];b=[]
 for i in range(n):
  for w in ['w1','w3']:
   for key,dst in [('weight',a),('scale',b)]:
    k=f'layers.6.ffn.experts.{i}.{w}.{key}'
    with (m/d[k]).open('rb')as f:
     base,h=header(f)
     p,q=h[k]['data_offsets']
     dst.append(np.frombuffer(os.pread(f.fileno(),q-p,base+p),np.uint8).reshape(h[k]['shape'])[:1152])
 return [torch.from_numpy(np.concatenate(z)).cuda()for z in (a,b)]
def bench(fn):
 for _ in range(8):fn()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
  for _ in range(40):fn()
 a,b=[torch.cuda.Event(enable_timing=True)for _ in range(2)]
 times=[]
 for _ in range(16):
  a.record();g.replay();b.record();b.synchronize()
  times.append(a.elapsed_time(b)*25)
 return round(statistics.median(times[3:]),3)
def run(n):
 w,sw=load(n)
 rows=n*2304
 # Prearrange two halves at identical packed size.
 raw=torch.stack([w&15,w>>4],dim=-1).reshape(rows,5120)
 pair=raw.reshape(-1,2,8,160,2,4,4).permute(0,3,2,5,4,6,1)
 wp=(pair[...,0]|(pair[...,1]<<4)).contiguous().flatten()
 sp=sw.reshape(-1,2,8,160).permute(0,3,2,1).contiguous().flatten()
 assert wp.numel()==w.numel() and sp.numel()==sw.numel()
 f4=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device='cuda')
 torch.backends.cuda.matmul.allow_tf32=False
 fw=f4[raw.long()].reshape(rows,160,32)*torch.exp2(sw.float()-127)[:,:,None]
 out=torch.empty(rows,device='cuda',dtype=torch.float32)
 diffs=[];errors=[]
 for j in range(10):
  x,s=prep(torch.randn((1,5120),device='cuda',dtype=torch.bfloat16))
  s=s.view(40,32,4,4)[:,0,0,:].contiguous().flatten()
  fx=x.float().view(160,32)*torch.exp2(s.float()-127)[:,None]
  ref=fw.reshape(rows,5120)@fx.flatten()
  def go(u):mod.single(wp,sp,x,s,out,u)
  go(4)
  errors.append(float((out-ref).abs().max()))
  diffs.append(int((out.bfloat16()!=ref.bfloat16()).sum()))
 print(n,'rows',rows,'bf16_mismatches',sum(diffs),'of',rows*10,'max_abs',max(errors),'max_ref',float(ref.abs().max()),'us',[bench(lambda:go(t))for t in (2,4,8)],flush=True)
torch.manual_seed(63)
with torch.cuda.stream(torch.cuda.Stream()):
 for n in (1,4,8):run(n)
