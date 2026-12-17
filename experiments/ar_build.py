from pathlib import Path
import os,shutil,hashlib
src=Path(os.environ['VIRTUAL_ENV'])/'lib/python3.12/site-packages/flashinfer/data'
out=Path(__file__).resolve().parent/'ar'
out.mkdir(exist_ok=True)
csrc=src/'csrc'
incl=src/'include/flashinfer/comm'
for f in incl.glob('pcie_ipc*.cuh'):shutil.copyfile(f,out/f.name)
p=out/'pcie_ipc_all_reduce.cuh'
a=p.read_text()
assert a.count('struct PushOneshotParamData {')==1
a=a.replace('struct PushOneshotParamData {','struct PushOneshotParamData {\n  T const* routed;\n  float alpha;')
start=a.index('__global__ __launch_bounds__(1024, 1) void ipc_rsag_push_param_kernel')
t=a.rindex('template <',0,start)
helper=r"""
// Local derivative for SM120: merge routed and shared before publishing.
// Round to BF16 before the original peer accumulation. No reassociation.
__device__ __forceinline__ uint4 local_add(uint4 a, const void *ptr, int i, float scale){
  uint4 b=reinterpret_cast<const uint4*>(ptr)[i];
  nv_bfloat162 *x=reinterpret_cast<nv_bfloat162*>(&a);
  nv_bfloat162 *y=reinterpret_cast<nv_bfloat162*>(&b);
  #pragma unroll
  for(int j=0;j<4;++j){
    float2 u=__bfloat1622float2(x[j]), v=__bfloat1622float2(y[j]);
    x[j]=__floats2bfloat162_rn(__fmaf_rn(scale,v.x,u.x),__fmaf_rn(scale,v.y,u.y));
  }
  return a;
}
"""
a=a[:t]+helper+a[t:]
q='local_add(input[idx],params.routed,idx,params.alpha)'
a=a[:t]+a[t:].replace('uint4 value = clear_pos_zero_u4_16(input[idx]);','uint4 value = clear_pos_zero_u4_16('+q+');',1).replace('uint4 local_value = input[idx];','uint4 local_value = '+q+';',1)
a=a.replace('cudaError_t all_reduce(const T* input,','cudaError_t all_reduce(const T* routed, float alpha, const T* input,')
x=a.rindex('  params.input = input;')
a=a[:x]+'  params.routed = routed;\n  params.alpha = alpha;\n'+a[x:]
assert a.count(q)==2
a=a.replace('ipc_rsag_push_param_kernel','night_add_rsag_kernel').replace('ipc_topo_rsag8_push_param_kernel','night_add_topo_kernel')
p.write_text(a)
s=(csrc/'pcie_ipc_all_reduce.cu').read_text()
body=s[:s.index('// One dtype arm')].replace('flashinfer/comm/','').replace('"tvm_ffi_utils.h"','"'+str(csrc/'tvm_ffi_utils.h')+'"')
body=body[:body.index('size_t memop_workspace_bytes')]+body[body.index('struct PcieIpcHandle'):]
b=s[s.index('void pcie_ipc_all_reduce(fptr_t '):s.index('  cudaError_t err = cudaSuccess;',s.index('void pcie_ipc_all_reduce(fptr_t '))]
b=b.replace('pcie_ipc_all_reduce(fptr_t handle,','night_reduce(fptr_t handle, TensorView routed, double alpha,')
body+='}\n'+b+r"""
  TVM_FFI_ICHECK(h->world_size==8 && (variant==0 || variant==3));
  TVM_FFI_ICHECK(encode_dlpack_dtype(inp.dtype())==bfloat16_code);
  TVM_FFI_ICHECK(routed.IsContiguous() && routed.numel()==numel);
  TVM_FFI_ICHECK(encode_dlpack_dtype(routed.dtype())==bfloat16_code);
  TVM_FFI_ICHECK(routed.device().device_id==inp.device().device_id);
  auto err=fi::all_reduce<nv_bfloat16>(static_cast<const nv_bfloat16*>(routed.data_ptr()),
        static_cast<float>(alpha),static_cast<const nv_bfloat16*>(inp.data_ptr()),
        static_cast<nv_bfloat16*>(out.data_ptr()),numel,h->views,h->rank,h->world_size,h->max_blocks,
        h->max_numel,blocks,threads,algo,enable_pdl,stream);
  TVM_FFI_ICHECK(err==cudaSuccess)<<cudaGetErrorString(err);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(night_reduce, night_reduce);
"""
(out/'add.cu').write_text(body)
(out/'version').write_text(hashlib.sha256((body+a).encode()).hexdigest()[:12])
