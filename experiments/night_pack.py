from functools import lru_cache
import hashlib,torch
from pathlib import Path
@lru_cache(None)
def mod():
 import tvm_ffi
 return tvm_ffi.load_module(str(Path(__file__).resolve().parent/"lib"/"pack.so"))
 from flashinfer.jit.core import gen_jit_spec
 import flashinfer.jit.env as env
 src=Path(__file__).resolve().with_name('pack.cu')
 inc=env.FLASHINFER_CSRC_DIR/'nv_internal'
 return gen_jit_spec('night_exp_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12],[src],
 extra_cuda_cflags=['-DENABLE_BF16','-DENABLE_FP8','-DENABLE_FP4'],
 extra_include_paths=[inc,inc/'include']).build_and_load()
def prep(x,threads=64):
 m=x.shape[0]
 assert x.dtype==torch.bfloat16 and x.ndim==2 and x.shape[1]==5120 and x.is_cuda
 assert x.is_contiguous() and x.data_ptr()%16==0 and 0<m<=256
 y=torch.empty_like(x,dtype=torch.float8_e4m3fn);s=torch.empty(((m+127)//128*20480,),device=x.device,dtype=torch.uint8)
 mod().sm120pack(x,y,s,threads)
 return y,s
if __name__=='__main__':print('compiled',bool(mod()))
