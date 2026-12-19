#include <cuda_runtime.h>
#include <stdint.h>
#include <math_constants.h>
// Warp-coalesced row loads, also for the last unaligned key group.
// Keep the existing top-k implementation over block maxima and its tie order.
__device__ float choose(float a,float b){ return isnan(a)||a>b?a:b; }
__global__ void tilemax(const float* scores,const int64_t* lens,float* out,int width,int groups){
 int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
 float x=i<width?scores[(int64_t)r*width+i]:-CUDART_INF_F;
 #pragma unroll
 for(int h=4;h;h>>=1)x=choose(x,__shfl_down_sync(0xffffffffu,x,h,8));
 if(!(i&7)&&i<width){
    int k=i>>3;
    out[(int64_t)r*groups+k]=((lens[r]-1)>>3)==k?CUDART_INF_F:x;
 }
}
extern "C" int max8(const float *s,const int64_t*l,float*o,int w,int m,cudaStream_t stream){
 if(!s||!l||!o||w<512||w>2097152||m<1||m>160)return -1;
 tilemax<<<dim3((w+255)/256,m),256,0,stream>>>(s,l,o,w,(w+7)/8);
 return cudaPeekAtLastError();
}
