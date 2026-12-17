"""Build new native binaries under a new output directory. Never install them over a live module."""
from pathlib import Path
import os,sys,hashlib,shutil
p=Path(__file__).resolve().parent
if len(sys.argv)!=2: raise SystemExit("Pass a NEW directory path for a local rebuild")
dst=Path(sys.argv[1]).resolve()
dst.mkdir(mode=0o700,parents=False,exist_ok=False)
os.environ['FLASHINFER_WORKSPACE_BASE']=str(dst)
import torch
import flashinfer.jit.env as env
from flashinfer.jit.core import gen_jit_spec
assert torch.cuda.get_device_capability()==(12,0)
src=env.FLASHINFER_CSRC_DIR/'nv_internal'
for name,path in [('add',p/'ar/add.cu'),('pack',p/'pack.cu'),('fc1',p/'fc1.cu')]:
 opts={}
 if name=='add':
  opts['extra_ldflags']=['-lcuda']
  assert str(env.FLASHINFER_CSRC_DIR/'tvm_ffi_utils.h') in path.read_text()
 if name=='pack':
  opts.update(extra_cuda_cflags=['-DENABLE_BF16','-DENABLE_FP8','-DENABLE_FP4'],extra_include_paths=[src,src/'include'])
 tag='night_rebuild_'+name+'_'+hashlib.sha256(path.read_bytes()).hexdigest()[:12]
 module=gen_jit_spec(tag,[path],**opts).build_and_load()
 candidate,=dst.rglob(tag+'.so')
 shutil.copyfile(candidate,dst/(name+'.so'))
 print(name,'built offline',flush=True)
