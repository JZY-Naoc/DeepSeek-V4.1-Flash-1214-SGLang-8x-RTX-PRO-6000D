#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <cub/block/block_radix_sort.cuh>
// Keep torch.topk's exact output including its choice among ties.
// Each row sorts the same 512 non-negative integer positions before the page gather.
template<bool Consumer>
__global__ void pages(const int64_t *idx,const float *val,const int32_t *blocks,int bs,
                      const int64_t *lens,const int32_t *req,const int32_t *mapping,int stride,
                      int32_t *out,int os,int width) {
    using Sort=cub::BlockRadixSort<uint32_t,128,4>;
    __shared__ typename Sort::TempStorage temp;
    uint32_t keys[4];
    int row=blockIdx.x;
    #pragma unroll
    for(int j=0;j<4;j++){
        int p=row*512+threadIdx.x+128*j;
        int c=int(idx[p]);
        int pos=c;
        if constexpr(Consumer) {
            int b=blocks[row*bs+c/8];
            pos=b*8+(c&7);
            if (val[p]==-CUDART_INF_F || pos<0)pos=width;
        }
        keys[j]=uint32_t(pos);
    }
    Sort(temp).SortBlockedToStriped(keys,0,22);
    int64_t off=int64_t(req[row])*stride;
    #pragma unroll
    for(int j=0;j<4;j++){
        uint32_t k=keys[j];
        out[row*os+threadIdx.x+128*j]=k<lens[row]?mapping[off+min(k,uint32_t(width-1))]:-1;
    }
}
extern "C" int to_pages(const int64_t *idx,const float *val,const int32_t *blocks,int bs,const int64_t *lens,
       const int32_t *req,const int32_t *mapping,int stride,int32_t *out,int os,int width,int rows,cudaStream_t stream){
    if(rows<=0||width<=0||width>=(1<<22)||os<512||width>stride)return -1;
    if(blocks)pages<true><<<rows,128,0,stream>>>(idx,val,blocks,bs,lens,req,mapping,stride,out,os,width);
    else pages<false><<<rows,128,0,stream>>>(idx,val,blocks,bs,lens,req,mapping,stride,out,os,width);
    return int(cudaPeekAtLastError());
}
// Retain trailing-infinity padding and the forced inclusion of the latest block.
__global__ void maxima(float const *scores,float *out,int64_t const *lens,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int r=blockIdx.y;
    auto row=scores+int64_t(r)*count*8;
    float4 a=reinterpret_cast<const float4*>(row)[2*i], b=reinterpret_cast<const float4*>(row)[2*i+1];
    float u=fmaxf(fmaxf(a.x,a.y),fmaxf(a.z,a.w)),v=fmaxf(fmaxf(b.x,b.y),fmaxf(b.z,b.w));
    float m=fmaxf(u,v);
    if(isnan(a.x)||isnan(a.y)||isnan(a.z)||isnan(a.w)||isnan(b.x)||isnan(b.y)||isnan(b.z)||isnan(b.w))m=CUDART_NAN_F;
    out[int64_t(r)*count+i]=((lens[r]-1)>>3)==i?CUDART_INF_F:m;
}
extern "C" int block_max(const float *s,float *o,const int64_t *l,int n,int m,cudaStream_t stream){
 if(n<1 || m<1 || m>65535)return -1;
 maxima<<<dim3((n+127)/128,m),128,0,stream>>>(s,o,l,n);
 return int(cudaPeekAtLastError());
}
