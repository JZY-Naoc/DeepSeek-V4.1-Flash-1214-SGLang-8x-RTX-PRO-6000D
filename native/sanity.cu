#include "accel.cu"
#include <cassert>
#include <cstdio>
#include <initializer_list>
static void ok(cudaError_t status){if(status!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(status));std::abort();}}
void check(int m,int n,int k){
    u8 *x,*w,*xs,*ws;
    __nv_bfloat16 *y;
    int sk=(k+127)/128*4;
    ok(cudaMalloc(&x,k*m));ok(cudaMalloc(&w,k*n));ok(cudaMalloc(&xs,128*sk));ok(cudaMalloc(&ws,((n+127)/128)*128*sk));
    ok(cudaMalloc(&y,2*m*n));
    ok(cudaMemset(x,0x38,k*m));ok(cudaMemset(w,0x38,k*n));
    ok(cudaMemset(xs,127,128*sk));ok(cudaMemset(ws,127,(n+127)/128*128*sk));
    ok(cudaMemset(y,0,2*m*n));
    assert(matmul(x,w,xs,ws,y,m,n,k,0,0)==0);
    ok(cudaDeviceSynchronize());
    auto h=new __nv_bfloat16[m*n];ok(cudaMemcpy(h,y,2*m*n,cudaMemcpyDeviceToHost));
    for(int j=0;j<m*n;j++)assert(__bfloat162float(h[j])==float(k));
    assert(matmul(x,w,xs,ws,y,m,n,k+1,0,0)==-1);
    ok(cudaFree(x));ok(cudaFree(w));ok(cudaFree(xs));ok(cudaFree(ws));ok(cudaFree(y));delete[] h;
}
int main(){for(int m:{1,4,5,8})check(m,1792,5120);for(int m:{1,4,5,8,9,16,20,32,40})check(m,576,5120);for(int m:{1,4,5,8,9,16,20,32,40,64})check(m,5120,288);puts("passed");return 0;}
