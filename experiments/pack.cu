// TP8/EP4 DeepSeek 1214, BF16 [M,5120] -> E4M3 [M,5120] + swizzled E8M0.
// One 32-element group uses four adjacent lanes. Don't launch a conversion CTA
// for every padded weight tile. Only lanes outside the real input clear padding.
#include "tvm_ffi_utils.h"
#include "tensorrt_llm/kernels/quantization_utils.cuh"
using namespace tensorrt_llm::kernels;
template<int THREADS>
__global__ __launch_bounds__(THREADS) void sm120_expert_pack5120(
    const uint4 *__restrict__ input, uint64_t *__restrict__ out, uint8_t *__restrict__ sf, int m) {
  int t=blockDim.x*blockIdx.x+threadIdx.x;
  if(t<m*640) {
    int row=t/640,group=t/4-row*160;
    int offset=(row>>7)*20480+(group>>2)*512+(row&31)*16+((row>>5)&3)*4+(group&3);
    PackedVec<__nv_bfloat16,8> v;
    static_assert(sizeof(v)==16);
    *reinterpret_cast<uint4*>(&v)=input[t];
    out[t]=cvt_warp_fp16_to_mxfp8<__nv_bfloat16,32,8>(v,(t&3)?nullptr:sf+offset);
  }
  // Use otherwise available lanes to clear inactive scale rows. Interleaved
  // 128x4 storage, one word writes a full 4-lane exponent group.
  for(int i=t;i<((128-m%128)%128)*40;i+=gridDim.x*THREADS){
    int r=m+i/40,k=i%40;
    reinterpret_cast<unsigned*>(sf)[(r>>7)*5120+k*128+(r&31)*4+((r>>5)&3)]=0;
  }
}
void sm120pack(TensorView input,TensorView out,TensorView sf,int64_t threads) {
 auto stream=get_stream(input.device());
 int m=input.size(0);
 TVM_FFI_ICHECK(input.IsContiguous() && out.IsContiguous() && sf.IsContiguous());
 TVM_FFI_ICHECK(m>0 && m<=256 && input.numel()==m*5120 && out.numel()==m*5120);
 TVM_FFI_ICHECK(sf.numel()==((m+127)/128)*20480);
 TVM_FFI_ICHECK(encode_dlpack_dtype(input.dtype())==bfloat16_code && get_element_size(out)==1 && get_element_size(sf)==1);
 auto a=static_cast<const uint4*>(input.data_ptr());
 auto b=static_cast<uint64_t*>(out.data_ptr());
 auto c=static_cast<uint8_t*>(sf.data_ptr());
 if(threads==64) sm120_expert_pack5120<64><<<(m*640+63)/64,64,0,stream>>>(a,b,c,m);
 else sm120_expert_pack5120<128><<<(m*640+127)/128,128,0,stream>>>(a,b,c,m);
 TVM_FFI_ICHECK(cudaGetLastError()==cudaSuccess);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm120pack,sm120pack);
