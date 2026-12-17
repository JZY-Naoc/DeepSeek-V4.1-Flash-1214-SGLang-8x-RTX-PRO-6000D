#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
using u32=uint32_t;
using u8=uint8_t;

__device__ __forceinline__ void dot4(float &d0,float &d1,float &d2,float &d3,
    u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1,u32 scalea,u32 scaleb) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
        : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(scalea),"r"(scaleb));
}
template<int K> __device__ __forceinline__ int scale_off(int r) {
    return (r>>7)*((K+127)/128*512)+(r&31)*16+((r&127)>>5)*4;
}
// Each warp owns 16 output columns and at most 8 independent rows. No split-K.
template<int K,int U,int WARPS> __global__ void dense(const u8 *__restrict__ x,const u8 *__restrict__ w,
  const u8 *__restrict__ xs,const u8 *__restrict__ ws,__nv_bfloat16 *__restrict__ y,int m,int n) {
    int lane=threadIdx.x&31, g=lane>>2,t=lane&3;
    int base=16*(blockIdx.x*WARPS+(threadIdx.x>>5));
    if(base>=n)return;
    int row=base+g;
    int r0=blockIdx.y*8;
    m-=r0; y+=r0*n;
    int rx=r0+(g<m?g:0);
    auto xp=(const u32*)(x+rx*K+t*4);
    auto wp=(const u32*)(w+row*K+t*4);
    int loc_a=scale_off<K>(row+8*(t&1));
    int loc_b=scale_off<K>(rx);
    float c0=0,c1=0,c2=0,c3=0;
    #pragma unroll U
    for(int h=0;h<(K+127)/128;h++){
        u32 as=*(const u32*)(ws+loc_a+h*512);
        u32 bs=*(const u32*)(xs+loc_b+h*512);
        #pragma unroll
        for (int j=0;j<4;j++){
            if(h*128+j*32>=K)break;
            int k=h*32+j*8;
            dot4(c0,c1,c2,c3,wp[k],wp[k+2*K],wp[k+4],wp[k+2*K+4],
                  xp[k],xp[k+4],as>>(8*j),bs>>(8*j));
        }
    }
    if(t*2<m){
        y[t*2*n+row]=__float2bfloat16_rn(c0);y[t*2*n+row+8]=__float2bfloat16_rn(c2);
    }
    if(t*2+1<m){
        y[(t*2+1)*n+row]=__float2bfloat16_rn(c1);y[(t*2+1)*n+row+8]=__float2bfloat16_rn(c3);
    }
}
template<int K,int CHUNK,int NT,bool X,int ST>
__device__ __forceinline__ void copy_slab(int q,int base,int m,const u8* w,const u8* x,u8 *buf){
    constexpr int TOTAL=(16+(X?8:0))*CHUNK;
    const int shift=q*CHUNK;
    #pragma unroll
    for(int i=threadIdx.x*16;i<TOTAL;i+=NT*16){
        int r=i/CHUNK,c=i%CHUNK;
        auto src=r<16?w+(r+base)*K+shift+c:x+((r<16+m)?(r-16):0)*K+shift+c;
        // The final swizzle only permutes 32-byte groups inside the slab.
        const int phys=(r*CHUNK+(c^(r%4)*32));
        u32 dst=(u32)__cvta_generic_to_shared(buf+phys);
        int valid=(r<16+m)?16:0;
        if constexpr(X){
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(valid):"memory");
        }else{
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(src):"memory");
        }
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
template<int K,int CHUNK,int NT,bool X,int ST>
__global__ void pipeMma(const u8 *__restrict__ x,const u8 *__restrict__ w,
  const u8 *__restrict__ xs,const u8 *__restrict__ ws,__nv_bfloat16 *__restrict__ y,int m,int n) {
    constexpr int STRIDE=(16+(X?8:0))*CHUNK;
    __shared__ __align__(16) u8 cache[ST*STRIDE];
    int lane=threadIdx.x&31, g=lane>>2,t=lane&3;
    int base=blockIdx.x*16,row=base+g;
    int offset=blockIdx.y*8;
    x+=offset*K;
    m-=offset;
    y+=offset*n;
    int rx=g<m?g:0;
    auto xp=(const u32*)(x+rx*K+t*4);
    int loc_a=scale_off<K>(row+8*(t&1));
    int loc_b=scale_off<K>(rx+offset);
    __shared__ u32 sfw[K/128][16];
    __shared__ u32 sfx[K/128][8];
    #pragma unroll
    for (int idx=threadIdx.x; idx<16*(K/128); idx+=NT){
        const int h=idx/16, r=idx%16;
        sfw[h][r]=*(const u32*)(ws+scale_off<K>(base+r)+h*512);
    }
    #pragma unroll
    for (int idx=threadIdx.x; idx<8*(K/128); idx+=NT){
        const int h=idx/8, r=idx%8;
        sfx[h][r]=*(const u32*)(xs+scale_off<K>(offset+r)+h*512);
    }
    float c0=0,c1=0,c2=0,c3=0;
    #pragma unroll
    for(int s=0;s<ST-1;++s)
        copy_slab<K,CHUNK,NT,X,ST>(s,base,m,w,x,cache+s*STRIDE);
    #pragma unroll 1
    for(int i=0;i<K/CHUNK;i++){
        int next=i+ST-1;
        if(next<K/CHUNK)copy_slab<K,CHUNK,NT,X,ST>(next,base,m,w,x,cache+(next%ST)*STRIDE);
        else asm volatile("cp.async.commit_group;":::"memory");
        asm volatile("cp.async.wait_group %0;"::"n"(ST-1):"memory");
        __syncthreads();
        if(threadIdx.x<32){
            auto smem=cache+(i%ST)*STRIDE;
            #pragma unroll
            for(int h=0;h<CHUNK/128;h++){
                int part=i*(CHUNK/128)+h;
                u32 as=sfw[part][g+8*(t&1)];
                u32 bs=sfx[part][rx];
                #pragma unroll
                for (int j=0;j<4;j++){
                    int local_k=128*h+32*j;
                    u32 a0,a1,a2,a3,b0,b1;
                    // ldmatrix.x4 loads 16 rows x 32 bytes per K tile.
                    int ra=lane%16;
                    int ca=(local_k+16*(lane/16)) ^ ((ra%4)*32);
                    u32 addr=(u32)__cvta_generic_to_shared(smem+ra*CHUNK+ca);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3):"r"(addr));
                    if constexpr(X){
                        int rb=lane%8;
                        int cb=(local_k+16*((lane/8)%2)) ^ ((rb%4)*32);
                        u32 addr2=(u32)__cvta_generic_to_shared(smem+(rb+16)*CHUNK+cb);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(addr2));
                    }else{
                        b0=xp[i*CHUNK/4+local_k/4];b1=xp[i*CHUNK/4+local_k/4+4];
                    }
                    dot4(c0,c1,c2,c3,a0,a1,a2,a3,b0,b1,as>>(8*j),bs>>(8*j));
                }
            }
        }
        __syncthreads();
    }
    if(threadIdx.x>=32)return;
    if(t*2<m){
        y[t*2*n+row]=__float2bfloat16_rn(c0);y[t*2*n+row+8]=__float2bfloat16_rn(c2);
    }
    if(t*2+1<m){
        y[(t*2+1)*n+row]=__float2bfloat16_rn(c1);y[(t*2+1)*n+row+8]=__float2bfloat16_rn(c3);
    }
}
extern "C" int matmul(const u8 *x,const u8 *w,const u8 *xs,const u8 *ws,__nv_bfloat16 *y,int m,int n,int k,int style,cudaStream_t stream){
    if(!x||!w||!xs||!ws||!y||m<1||m>64||style!=0) return -1;
    if(((uintptr_t)x|(uintptr_t)w|(uintptr_t)xs|(uintptr_t)ws|(uintptr_t)y)&15) return -1;
    if(k==288 && n==5120){
        dense<288,4,2><<<dim3(160,(m+7)/8),64,0,stream>>>(x,w,xs,ws,y,m,n);
    }else if(k==5120 && ((n==576 && m<=40)||(n==1792 && m<=8))){
        pipeMma<5120,512,512,true,3><<<dim3(n/16,(m+7)/8),512,0,stream>>>(x,w,xs,ws,y,m,n);
    }else return -1;
    return int(cudaPeekAtLastError());
}

