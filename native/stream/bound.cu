// Local SM120 two-pass radix selection for BF16-rounded logits stored in float.
// Only the denser source uses this. The original tied block selection stays intact.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <stdint.h>
using Scan=cub::BlockScan<int,256>;
__device__ __forceinline__ int code(float f) {
  int k=__float_as_uint(f)>>16;
  return k&0x8000 ? (k^0xffff) : (k^0x8000);
}
// No query sees a key outside its own causal span. At least K slots are
// scanned so -infinity padding is filled in ascending index order.
template<bool high>
__global__ void histogram(float const *s,const int64_t *lens,int w,int *hist,const int *bound){
 int r=blockIdx.y,t=threadIdx.x,g=blockIdx.x,G=gridDim.x;
 int end=min(w,max(512,(int)lens[r]));
 int base=high?0:bound[r*2];
 __shared__ unsigned bins[256];
 bins[t]=0;__syncthreads();
 const int piece=(end+G-1)/G;
 const int upper=min(end,(g+1)*piece);
 for(int j=g*piece;j<upper;j+=256){
    int i=j+t;
    int c=i<upper?code(s[(int64_t)r*w+i]):-1;
    int b=high?c>>8:((c>>8)==base?(c&255):-1);
    unsigned matches=__match_any_sync(0xffffffffu,b);
    if(b>=0 && (t&31)==__ffs(matches)-1)atomicAdd(&bins[b],__popc(matches));
 }
 __syncthreads();
 hist[(r*G+g)*256+t]=bins[t];
}
template<bool high>
__global__ void pivot(const int *hist,int *bound,int G){
 int r=blockIdx.x,t=threadIdx.x,key=255-t;
 int sum=0;
 int old=high?0:bound[2*r];
 int need=high?512:bound[2*r+1];
 for(int g=0;g<G;g++)sum+=hist[(r*G+g)*256+key];
 __shared__ Scan::TempStorage tmp;
 int above;
 __syncthreads();
 Scan(tmp).ExclusiveSum(sum,above);
 if(above<need && above+sum>=need) {
    bound[r*2]=high?key:(old<<8)+key;
    bound[r*2+1]=need-above;
 }
}
// Compute exact (greater,equal) totals per contiguous key range.
__global__ void totals(const float *s,const int64_t *lens,int w,const int*bound,int2 *counts) {
 int r=blockIdx.y,t=threadIdx.x,g=blockIdx.x,G=gridDim.x;
 int end=min(w,max(512,(int)lens[r])),piece=(end+G-1)/G,upper=min(end,(g+1)*piece);
 int p=bound[r*2],above=0,same=0;
 for(int i=g*piece+t;i<upper;i+=256){
    int c=code(s[(int64_t)r*w+i]);
    above+=c>p;same+=c==p;
 }
 __shared__ Scan::TempStorage tmp;
 int a,b;
 Scan(tmp).InclusiveSum(above,a);__syncthreads();
 Scan(tmp).InclusiveSum(same,b);
 if(t==255)counts[r*G+g]=make_int2(a,b);
}
// One output writer per selected key, increasing physical column. Ties
// retain the leftmost admissible keys. No score changes or lossy conversion.
__global__ void emit(const float *s,const int64_t *lens,int w,const int*bound,const int2 *counts,int64_t *ids){
 int r=blockIdx.y,t=threadIdx.x,g=blockIdx.x,G=gridDim.x;
 int end=min(w,max(512,(int)lens[r])),piece=(end+G-1)/G,upper=min(end,(g+1)*piece);
 int p=bound[2*r],eqneed=bound[2*r+1],eq=0,n=0;
 for(int j=0;j<g;j++){int2 c=counts[r*G+j];n+=c.x;eq+=c.y;}
 n+=min(eq,eqneed);
 int2 here=counts[r*G+g];if(!here.x && (!here.y || eq>=eqneed))return;
 __shared__ Scan::TempStorage tmp;
 for(int i=g*piece;i<upper;i+=256){
    int c=i+t<upper?code(s[(int64_t)r*w+i+t]):-1;
    int prefix,total;
    Scan(tmp).ExclusiveSum(int(c==p),prefix,total);__syncthreads();
    bool keep=c>p || (c==p && eq+prefix<eqneed);
    eq+=total;
    int slot,used;
    Scan(tmp).ExclusiveSum(int(keep),slot,used);__syncthreads();
    if(keep && n+slot<512)ids[(int64_t)r*512+n+slot]=i+t;
    n+=used;
 }
}
extern "C" int stream_topk(const float*s,const int64_t*lens,int w,int rows,int g,int*hist,int*bound,int2*counts,int64_t*ids,cudaStream_t stream){
 if(w<512||w>2097152||rows<1||rows>160||g<1||g>512)return -1;
 dim3 grid(g,rows);
 histogram<true><<<grid,256,0,stream>>>(s,lens,w,hist,bound);
 pivot<true><<<rows,256,0,stream>>>(hist,bound,g);
 histogram<false><<<grid,256,0,stream>>>(s,lens,w,hist,bound);
 pivot<false><<<rows,256,0,stream>>>(hist,bound,g);
 totals<<<grid,256,0,stream>>>(s,lens,w,bound,counts);
 emit<<<grid,256,0,stream>>>(s,lens,w,bound,counts,ids);
 return cudaPeekAtLastError();
}
