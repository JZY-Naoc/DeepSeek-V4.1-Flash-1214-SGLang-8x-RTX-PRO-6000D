#include "tvm_ffi_utils.h"
#include <cuda_bf16.h>
// Single-token first projection of one EP shard. Four warps per CTA,
// 16 output channels per warp. Input tile for the tensor op is replicated
// across eight columns, avoiding cross-token routing or padding the weights.
template<int UNROLL>
__global__ void sm120_w4a8_single(const uint2* w,const unsigned short* sw,
                                  const unsigned* x,const unsigned char* sx,
                                  float* dst) {
  int warp=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
  float c0=0,c1=0,c2=0,c3=0;
  const uint16_t z=0;
  #pragma unroll UNROLL
  for(int k=0;k<160;k++){
    uint2 v=w[(warp*160+k)*32+lane];
    unsigned a0=(v.x&0x0f0f0f0f)<<2,a1=(v.x&0xf0f0f0f0)>>2;
    unsigned a2=(v.y&0x0f0f0f0f)<<2,a3=(v.y&0xf0f0f0f0)>>2;
    unsigned b0=x[k*8+(lane&3)], b1=x[k*8+4+(lane&3)];
    unsigned sf=(unsigned(sw[(warp*160+k)*8+(lane/4)]) >> (8*(lane&1)))&255;
    unsigned xs=sx[k];
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
       "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%12},{%11,%11};"
       : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3)
       : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sf),"h"(z),"r"(xs));
  }
  if((lane&3)==0){dst[warp*16+lane/4]=c0;dst[warp*16+lane/4+8]=c2;}
}
void single(TensorView w,TensorView sw,TensorView x,TensorView sx,TensorView dst,int64_t u) {
 const int n=dst.numel();
 TVM_FFI_ICHECK(n>0 && n%64==0 && w.numel()==n*2560 && sw.numel()==n*160 && x.numel()==5120 && sx.numel()==160);
 TVM_FFI_ICHECK(w.IsContiguous() && sw.IsContiguous() && x.IsContiguous() && sx.IsContiguous() && dst.IsContiguous());
 TVM_FFI_ICHECK(get_element_size(dst)==4 && get_element_size(w)==1 && get_element_size(x)==1 && get_element_size(sw)==1 && get_element_size(sx)==1);
 auto stream=get_stream(x.device());
 #define GEM(U) sm120_w4a8_single<U><<<n/64,128,0,stream>>>((const uint2*)w.data_ptr(),(const unsigned short*)sw.data_ptr(),(const unsigned*)x.data_ptr(),(const unsigned char*)sx.data_ptr(),(float*)dst.data_ptr())
 if(u==4){GEM(4);}else if(u==8){GEM(8);}else{GEM(2);}
 TVM_FFI_ICHECK(cudaGetLastError()==cudaSuccess);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(single,single);
