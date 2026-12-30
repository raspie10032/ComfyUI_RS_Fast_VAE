// Single-head BF16 attention, 16 queries per block, 128 keys per step.
// k8 MMA is intentional. Wider MMA changes the accumulated bits on SM120.
constexpr int M=16;
using u=unsigned;
#define FULL 0xffffffff
__device__ __forceinline__ u pair(float x,float y){
  u out; asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(out):"f"(x),"f"(y)); return out;
}
__device__ __forceinline__ void dot(float* a,u a0,u a1,u b){
  asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
       :"+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]):"r"(a0),"r"(a1),"r"(b));
}
__device__ __forceinline__ float expfast(float x){
    float z; asm("ex2.approx.ftz.f32 %0,%1;":"=f"(z):"f"(x));return z;
}
constexpr int L=M/16;
// Specialize only when the caller proves that the final tile is full.
#if FULL_TILES || LONG_TAIL
#define BOUNDS __launch_bounds__(128,4)
#else
#define BOUNDS __launch_bounds__(128)
#endif
extern "C" __global__ void BOUNDS run(const u* __restrict__ q, const uint4* __restrict__ k, const uint4* __restrict__ v, u* __restrict__ y, int n, float scale){
    int t=threadIdx.x, w=t/32, l=t%32, g=l/4, c=l%4;
    __shared__ u Q[L][48][2][32];
    __shared__ u P[L][16][2][32];
    __shared__ float mx[L][2][4][8],sm[L][2][4][8];
    int qi=blockIdx.x*M;
    #pragma unroll
    for(int j=0;j<L;++j){
        #pragma unroll
        for(int d=w;d<48;d+=4){
            #pragma unroll
            for(int r=0;r<2;r++){
                int row=qi+j*16+r*8+g;
                Q[j][d][r][l]=(FULL_TILES || row<n)?q[row*192+d*4+c]:0;
            }
        }
    }
    float val[L][12][4]={};
    float last[L][2],sum[L][2]={};
    #pragma unroll
    for(int j=0;j<L;j++)last[j][0]=last[j][1]=-__int_as_float(0x7f800000);
    __syncthreads();
    for(int b=0;b<n;b+=128){
        // Four warps own 32 scores each, with a shared running softmax maximum.
        float s[L][4][4]={};
        #pragma unroll UN
        for(int d=0;d<48;d++){
            uint4 kk=k[(b/128*4+w)*1536+d*32+l];
            #pragma unroll
            for(int j=0;j<L;j++){
                u a0=Q[j][d][0][l],a1=Q[j][d][1][l];
                dot(s[j][0],a0,a1,kk.x);dot(s[j][1],a0,a1,kk.y);
                dot(s[j][2],a0,a1,kk.z);dot(s[j][3],a0,a1,kk.w);
            }
        }
        #pragma unroll
        for(int j=0;j<L;j++){
            #pragma unroll
            for(int r=0;r<2;r++){
                float m=last[j][r];
                #pragma unroll
                for(int a=0;a<4;a++){
                    #pragma unroll
                    for(int h=0;h<2;h++){
                        float& z=s[j][a][2*r+h];
                        z=(FULL_TILES || (LONG_TAIL && b+128<=n) || b+w*32+a*8+c*2+h<n)?z*scale*1.4426950408889634f:-__int_as_float(0x7f800000);
                        m=fmaxf(z,m);
                    }
                }
                m=fmaxf(m,__shfl_xor_sync(FULL,m,1));
                m=fmaxf(m,__shfl_xor_sync(FULL,m,2));
                if(!c)mx[j][r][w][g]=m;
            }
        }
        __syncthreads();
        // Round probabilities to BF16 only after the FP32 denominator reduction.
        float beta[L][2];
        #pragma unroll
        for(int j=0;j<L;j++){
            #pragma unroll
            for(int r=0;r<2;r++){
                float m=fmaxf(fmaxf(mx[j][r][0][g],mx[j][r][1][g]), fmaxf(mx[j][r][2][g],mx[j][r][3][g]));
                beta[j][r]=expfast(last[j][r]-m);
                last[j][r]=m;
                float z=0;
                #pragma unroll
                for(int a=0;a<4;a++){
                    float p=expfast(s[j][a][2*r]-m),p1=expfast(s[j][a][2*r+1]-m);
                    P[j][w*4+a][r][l]=pair(p,p1);
                    z+=p;z+=p1;
                }
                z+=__shfl_xor_sync(FULL,z,1);z+=__shfl_xor_sync(FULL,z,2);
                if(!c)sm[j][r][w][g]=z;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<L;j++) {
            #pragma unroll
            for(int r=0;r<2;r++) {
                float z=sum[j][r]*beta[j][r];
                #pragma unroll
                for(int a=0;a<4;a++)z+=sm[j][r][a][g];
                sum[j][r]=z;
            }
        }
        #pragma unroll
        // Each warp produces 96 output channels in three 32-channel groups.
        for(int h=0;h<3;h++){
            float xx[L][4][4]={};
            #if LONG_TAIL
            #pragma unroll 8
            #else
            #pragma unroll
            #endif
            for(int d=0;d<16;d++){
                uint4 vv=v[(b/128*4+w)*1536+h*512+d*32+l];
                #pragma unroll
                for(int j=0;j<L;j++){
                    u a0=P[j][d][0][l],a1=P[j][d][1][l];
                    dot(xx[j][0],a0,a1,vv.x);dot(xx[j][1],a0,a1,vv.y);
                    dot(xx[j][2],a0,a1,vv.z);dot(xx[j][3],a0,a1,vv.w);
                }
            }
            #pragma unroll
            for(int j=0;j<L;j++){
                #pragma unroll
                for(int a=0;a<4;a++){
                    #pragma unroll
                    for(int z=0;z<4;z++){
                        float& o=val[j][h*4+a][z];
                        if(b+128>=n){
                            float inv=__frcp_rn(sum[j][z/2]);
                            o=__fmaf_rn(xx[j][a][z],inv,o*(inv*beta[j][z/2]));
                        }else{
                            o=__fmaf_rn(o,beta[j][z/2],xx[j][a][z]);
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int j=0;j<L;j++){
        #pragma unroll
        for(int r=0;r<2;r++){
            int row=qi+j*16+r*8+g;
            if(FULL_TILES || row<n){
                #pragma unroll
                for(int a=0;a<12;a++)y[row*192+w*48+a*4+c]=pair(val[j][a][2*r],val[j][a][2*r+1]);
            }
        }
    }
}
