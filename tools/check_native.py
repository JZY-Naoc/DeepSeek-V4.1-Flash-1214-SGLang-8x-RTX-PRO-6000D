"""Compare a locally rebuilt library against a trusted reference, SM120 only."""
from pathlib import Path
import ctypes as c,sys,torch
def load(path):
 f=c.CDLL(str(path.resolve())).matmul
 f.restype=c.c_int;f.argtypes=[c.c_void_p]*5+[c.c_int]*4+[c.c_void_p]
 return f
torch.manual_seed(1214)
assert torch.cuda.get_device_capability()==(12,0);f,g=load(Path(sys.argv[1])),load(Path(sys.argv[2]));count=0
for n,k in [(1792,5120),(576,5120),(5120,288)]:
 w=torch.randint(0,120,(n,k),dtype=torch.uint8,device='cuda')
 ws=torch.randint(118,126,((n+127)//128*128,4*((k+127)//128)),dtype=torch.uint8,device='cuda')
 for m in (range(4,9) if n==1792 else range(2 if n==576 else 1,41)):
    a=torch.randint(0,120,(m,k),device='cuda',dtype=torch.uint8)
    s=torch.randint(117,124,(128,4*((k+127)//128)),device='cuda',dtype=torch.uint8)
    def run(fn):
        o=torch.empty((m,n),dtype=torch.bfloat16,device='cuda')
        assert fn(*[y.data_ptr()for y in (a,w,s,ws,o)],m,n,k,0,torch.cuda.current_stream().cuda_stream)==0
        return o
    y=run(f);v=run(g)
    assert torch.equal(y.view(torch.int16),v.view(torch.int16)) and torch.isfinite(v).all()
    count+=y.numel()
print('IDENTICAL',count)
