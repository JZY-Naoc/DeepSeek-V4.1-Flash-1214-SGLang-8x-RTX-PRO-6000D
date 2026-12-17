from night_pack import *
from flashinfer import mxfp8_quantize
import statistics as st
def bench(fn):
 for i in range(12):fn()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
  for i in range(64):fn()
 a,b=[torch.cuda.Event(enable_timing=True)for i in range(2)];v=[]
 for j in range(31):
  a.record();g.replay();b.record();b.synchronize()
  v.append(a.elapsed_time(b)*1000/64)
 return round(st.median(v[5:]),3)
def main():
 torch.manual_seed(61);count=0
 for m in (1,4,5,6,8,10,12,15,16,18,20,24,30,32,40,48,64,80,96,120,128,160,192,224,256):
  x=torch.randn((m,5120),dtype=torch.bfloat16,device='cuda')
  def base():return mxfp8_quantize(x,is_sf_swizzled_layout=True,alignment=32)
  for test in range(5):
   if test==1:x.zero_()
   if test==2:x.fill_(-0.)
   if test==3:x.normal_().mul_(2.0**-40)
   if test==4:x.normal_().mul_(2.0**37)
   a,b=base()
   for t in (64,128):
    c,d=prep(x,t)
    u=int((a.view(torch.uint8)!=c.view(torch.uint8)).sum());v=int((b.flatten()!=d).sum())
    if u or v:print('mismatch',m,test,t,u,v,b.shape,d.shape,b.flatten()[:16],d[:16]);raise RuntimeError('bit comparison failed')
    count+=a.numel()+b.numel()
  x.normal_()
  if m in (5,8,16,20,32,40):print('rows',m,bench(base),bench(lambda:prep(x,64)),bench(lambda:prep(x,128)))
 print('identical bytes',count)
with torch.cuda.stream(torch.cuda.Stream()):main()
