import torch
from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def mod():
 import tvm_ffi
 return tvm_ffi.load_module(str(Path(__file__).resolve().parent/"lib"/"add.so"))
 from flashinfer.jit.core import gen_jit_spec
 p=Path(__file__).resolve().parent/'ar'
 return gen_jit_spec('night_ipc_'+(p/'version').read_text().strip(),[p/'add.cu'],extra_ldflags=['-lcuda']).build_and_load()
def apply(ws,shared,routed,alpha,cfg):
 ws._check_stream()
 assert shared.shape==routed.shape and shared.device==routed.device==ws.device
 out=torch.empty_like(shared)
 mod().night_reduce(ws.handle,routed,float(alpha),shared,out,cfg.blocks,cfg.threads,int(cfg.variant),False)
 return out
if __name__=='__main__':print('compiled',bool(mod()))

def try_merge(p):
 from sglang.srt.runtime_context import get_parallel
 from sglang.srt.layers.moe.utils import can_merge_post_experts_all_reduce, should_skip_post_experts_all_reduce
 from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import Mxfp4FlashinferCutlassMoEMethod
 r,s=p.routed,p.shared
 if (s is None or p.shared_is_replicated or not isinstance(r,torch.Tensor)
     or not isinstance(p.experts.quant_method,Mxfp4FlashinferCutlassMoEMethod)
     or r.shape!=s.shape or r.ndim!=2 or r.shape[1]!=5120 or not 0<r.shape[0]<=160
     or r.dtype!=torch.bfloat16 or s.dtype!=r.dtype or not r.is_contiguous() or not s.is_contiguous()
     or get_parallel().tp_size!=8 or not can_merge_post_experts_all_reduce()
     or should_skip_post_experts_all_reduce(is_tp_path=True)
     or should_skip_post_experts_all_reduce(is_tp_path=False)):
    return None
 group=get_parallel().tp_group
 if group._resolve_outplace_all_reduce_method(s)!='pcie_ipc':return None
 comm=group.pcie_ipc_comm;ws=comm._workspace
 stream=torch.cuda.current_stream()
 if comm._bound_stream is None or stream!=comm._bound_stream:
    ws.rebind_stream();comm._bound_stream=stream
 cfg=ws.tuned_launch_config(s)
 if cfg is None or int(cfg.variant) not in (0,3):return None
 alpha=1.0 if p.experts.should_fuse_routed_scaling_factor_in_topk else p.routed_scaling_factor
 if alpha not in (1.0,1.5):return None
 out=apply(ws,s,r,alpha,cfg)
 if not getattr(try_merge,'logged',False):
    try_merge.logged=True
    print('NIGHT fused expert add + TP8 IPC active',int(cfg.variant),alpha,flush=True)
 return out
