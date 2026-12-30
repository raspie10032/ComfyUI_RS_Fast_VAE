// Elementwise tail of channelwise L2 normalization, batch 1. The host
// computes the norm (including clamp) to preserve its exact reduction tree.
// Every BF16 rounding point, including the final addition of +0, is explicit.
using b16 = unsigned short;
__device__ __forceinline__ float read_bf(b16 h) {
    return __uint_as_float((unsigned)h << 16);
}
__device__ __forceinline__ b16 round_bf(float f) {
    b16 h;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(h) : "f"(f));
    return h;
}
extern "C" __global__ void norm_tail(
        const b16* x, const b16* norms, const b16* gain, b16* out,
        unsigned size, unsigned width, unsigned last, float scale) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    unsigned row = i / width;
    unsigned col = i - row * width;
    float n = read_bf(norms[last ? row : col]);
    float g = read_bf(gain[last ? col : row]);
    float d = read_bf(round_bf(__fdiv_rn(read_bf(x[i]), n)));
    float s = read_bf(round_bf(__fmul_rn(d, scale)));
    float v = read_bf(round_bf(__fmul_rn(s, g)));
    out[i] = round_bf(__fadd_rn(v, 0.0f));
}

// Write the consumer's contiguous channel-last input in the same pass.
// Spatial strides are in elements. The channels can have a gap between them
// when the producer passed a narrow() view of a larger image.
__device__ __forceinline__ b16 finish_act(b16 x, float rms, float g, float scale) {
    float d = read_bf(round_bf(__fdiv_rn(read_bf(x), rms)));
    float s = read_bf(round_bf(__fmul_rn(d, scale)));
    float z = __fadd_rn(read_bf(round_bf(__fmul_rn(s, g))), 0.f);
    return round_bf(__fdiv_rn(z, 1.f + expf(-z)));
}

extern "C" __global__ void norm_act_layout(
    const b16* x, const b16* norms, const b16* gain, b16* y,
    unsigned n, unsigned c, unsigned stride, float scale) {
    // Outermost consumer is a spatial convolution. Tile the transpose
    // so reads from separate channel planes and writes are both coalesced.
    __shared__ unsigned tile[32][33];
    unsigned p = blockIdx.x * 32 + threadIdx.x;
    unsigned b = blockIdx.y * 32;
    float rms = p<n ? read_bf(norms[p]) : 1.0f;
    #pragma unroll
    for (unsigned i=threadIdx.y; i<32; i+=8)
        if (p<n && b+i<c)
            tile[i][threadIdx.x] = finish_act(x[(b+i)*stride+p],rms,read_bf(gain[b+i]),scale);
    __syncthreads();
    unsigned k=b+threadIdx.x;
    #pragma unroll
    for (unsigned i=threadIdx.y; i<32; i+=8) {
        unsigned row = blockIdx.x*32+i;
        if(row<n && k<c) y[row*c+k]=tile[threadIdx.x][i];
    }
}
extern "C" __global__ void norm_act_last(
    const b16* x, const b16* norms, const b16* gain, b16* y,
    unsigned n, unsigned c, float scale) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n*c) y[i]=finish_act(x[i],read_bf(norms[i/c]),read_bf(gain[i%c]),scale);
}

// A channel-last physical buffer whose logical ATen channel reduction is
// channel-first, output vector width four. No reassociation or FMA here.
// Each half warp handles one pixel and four sets of four interleaved sums.
extern "C" __global__ void norm_act_planes(
    const b16* x, const b16* gain, b16* y, unsigned n, unsigned c, float scale) {
    unsigned row = (blockIdx.x*blockDim.x+threadIdx.x)/16;
    if(row>=n) return;
    unsigned lane=threadIdx.x%16;
    float s=0.0f;
    for(unsigned j=lane; j<c; j+=16) {
        float v=read_bf(x[row*c+j]);
        s=__fadd_rn(s,__fmul_rn(v,v));
    }
    unsigned mask=__activemask();
    float a=__shfl_sync(mask,s, lane%4,16);
    float b=__shfl_sync(mask,s, lane%4+4,16);
    float d=__shfl_sync(mask,s, lane%4+8,16);
    float e=__shfl_sync(mask,s, lane%4+12,16);
    float v=((a+b)+d)+e;
    v += __shfl_xor_sync(mask,v,2,16);
    v += __shfl_xor_sync(mask,v,1,16);
    float r=read_bf(round_bf(__fsqrt_rn(v)));
    float rms=r < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : r;
    for(unsigned j=lane; j<c; j+=16)
        y[row*c+j]=finish_act(x[row*c+j],rms,read_bf(gain[j]),scale);
}

// Four spatial samples in the same order as a contiguous four-plane mean.
// Read adjacent channels and emit NCHW using a small shared-memory transpose.
extern "C" __global__ void plane_mean(const b16 *x,b16 *out,unsigned h,unsigned w,unsigned c) {
    __shared__ unsigned tile[32][33];
    unsigned k=blockIdx.y*32+threadIdx.x;
    unsigned p=blockIdx.x*32;
    unsigned n=h*w;
    #pragma unroll
    for(unsigned j=threadIdx.y;j<32;j+=8) {
        if (p+j<n && k<c) {
            unsigned row=(p+j)/w;
            unsigned offset=2*(p+j+row*w)*c+k;
            float z=__fadd_rn(0.f,read_bf(x[offset]));
            z=__fadd_rn(z,read_bf(x[offset+c]));
            z=__fadd_rn(z,read_bf(x[offset+2*w*c]));
            z=__fadd_rn(z,read_bf(x[offset+2*w*c+c]));
            tile[threadIdx.x][j]=round_bf(__fmul_rn(z,0.25f));
        }
    }
    __syncthreads();
    p+=threadIdx.x;
    #pragma unroll
    for(unsigned j=threadIdx.y;j<32;j+=8) {
        unsigned dest=blockIdx.y*32+j;
        if (dest<c && p<n) out[dest*n+p]=tile[j][threadIdx.x];
    }
}

// Combine an NHWC->NCHW transfer and an optional residual add while copying
// only the interior rows. Source starts after the discarded upper halo.
extern "C" __global__ void move_planes(const b16 *x,const b16 *skip,b16 *out,
        unsigned n,unsigned c,unsigned pitch,unsigned dstpitch,const b16 *bias,unsigned hasbias) {
    __shared__ unsigned tile[32][33];
    unsigned p=blockIdx.x*32;
    unsigned k=blockIdx.y*32+threadIdx.x;
    #pragma unroll
    for(unsigned j=threadIdx.y;j<32;j+=8)
        if (p+j<n && k<c)
            tile[threadIdx.x][j]=x[(p+j)*c+k];
    __syncthreads();
    p+=threadIdx.x;
    #pragma unroll
    for(unsigned j=threadIdx.y;j<32;j+=8) {
        unsigned dest=blockIdx.y*32+j;
        if (dest<c && p<n) {
            b16 v=tile[j][threadIdx.x];
            if(hasbias) v=round_bf(__fadd_rn(read_bf(v),read_bf(bias[dest])));
            if(pitch) v=round_bf(__fadd_rn(read_bf(v),read_bf(skip[dest*pitch+p])));
            out[dest*dstpitch+p]=v;
        }
    }
}

// Fused plane input -> channel-last consumer. One tile owns 32 independent
// pixels. Use ATen's four interleaved accumulators per reduction lane,
// combine left-to-right, then reduce the four lanes high-bit first.
// The kernel keeps each input value in the block through the final store.
template<int C>
__device__ __forceinline__ void fused_planes(
    const b16 *x, const b16 *gain, b16 *out, unsigned n,unsigned pitch,float scale) {
    constexpr int ROWS = 32;
    constexpr int LANES = 16;
    constexpr int STRIDE = ROWS+1;
    __shared__ float partial[LANES][ROWS];
    __shared__ float rms[ROWS];
    __shared__ unsigned tile[C][STRIDE];
    unsigned row=threadIdx.x;
    unsigned lane=threadIdx.y;
    unsigned p=blockIdx.x*ROWS+row;
    float sum=0.f;
    #pragma unroll
    for (int i=0; i<C/LANES; ++i) {
        unsigned chan=lane+i*LANES;
        b16 a = p < n ? x[chan*pitch+p] : 0;
        float v=read_bf(a);
        tile[chan][row]=a;
        sum=__fadd_rn(sum,__fmul_rn(v,v));
    }
    partial[lane][row]=sum;
    __syncthreads();
    if (lane==0) {
        float s[4];
        #pragma unroll
        for (int k=0;k<4;++k)
            s[k]=((partial[k][row]+partial[k+4][row])+partial[k+8][row])+partial[k+12][row];
        float v=__fsqrt_rn((s[0]+s[2])+(s[1]+s[3]));
        float r=read_bf(round_bf(v));
        rms[row]=r < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : r;
    }
    __syncthreads();
    #pragma unroll 4
    for (int i=threadIdx.y*ROWS+threadIdx.x; i<C*ROWS; i+=ROWS*LANES) {
        unsigned r=i/C, c=i%C;
        unsigned j=blockIdx.x*ROWS+r;
        if(j<n) out[j*C+c]=finish_act(tile[c][r],rms[r],read_bf(gain[c]),scale);
    }
}
#define FUSED(C) extern "C" __global__ void fused_planes_##C( \
 const b16 *x, const b16 *gain, b16 *out, unsigned n,unsigned pitch,float scale) { \
 fused_planes<C>(x,gain,out,n,pitch,scale); }
FUSED(64)
FUSED(96)
FUSED(128)
FUSED(144)
FUSED(192)
FUSED(256)
FUSED(288)
FUSED(320)

// ATen reduces a contiguous channel dimension within one warp. For
// 64..127 channels its lane i begins at i, for larger aligned widths
// lane i starts with a vector. Keep every per-component accumulator.
template<unsigned V>
__device__ __forceinline__ void fused_last(
    const b16 *x, const b16 *gain, b16 *out, unsigned n,unsigned c,float scale) {
    unsigned row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=n) return;
    unsigned lane=threadIdx.x%32;
    float sums[4]={};
    for(unsigned i=0;i<c;i+=32*4) {
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            unsigned k=i+lane*V+(V==1 ? 32*j : j);
            if(k<c) {
                float v=read_bf(x[row*c+k]);
                sums[j]=__fadd_rn(sums[j],__fmul_rn(v,v));
            }
        }
    }
    float sum=((sums[0]+sums[1])+sums[2])+sums[3];
    for(int offset=16;offset;offset>>=1)
        sum+=__shfl_down_sync(0xffffffffu,sum,offset);
    float len=read_bf(round_bf(__fsqrt_rn(__shfl_sync(0xffffffffu,sum,0))));
    float r=len < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : len;
    for(unsigned k=lane;k<c;k+=32)
        out[row*c+k]=finish_act(x[row*c+k],r,read_bf(gain[k]),scale);
}
extern "C" __global__ void fused_last_act(
    const b16 *x, const b16 *gain, b16 *out, unsigned n,unsigned c,float scale) {
    if(c<128) fused_last<1>(x,gain,out,n,c,scale);
    else fused_last<4>(x,gain,out,n,c,scale);
}

// Wide spatial planes: use the same reduction as fused_planes, with
// bounded shared memory independent of channel count. Read a new tile
// for each 32 features; preserve the layout if there is no SiLU consumer.
extern "C" __global__ void wide_norm(
    const b16 *x,const b16 *gain,b16 *out,unsigned n,unsigned pitch,unsigned c,
    float scale,unsigned activate) {
    __shared__ float partial[16][32];
    __shared__ float rms[32];
    __shared__ unsigned tile[32][33];
    unsigned lane=threadIdx.y;
    unsigned row=threadIdx.x;
    unsigned p=blockIdx.x*32+row;
    float sum=0.f;
    if(p<n) {
        for(unsigned k=lane;k<c;k+=16) {
            float v=read_bf(x[k*pitch+p]);
            sum=__fadd_rn(sum,__fmul_rn(v,v));
        }
    }
    partial[lane][row]=sum;
    __syncthreads();
    if(lane==0) {
        float s[4];
        #pragma unroll
        for (unsigned k=0;k<4;k++)
            s[k]=((partial[k][row]+partial[k+4][row])+partial[k+8][row])+partial[k+12][row];
        float v=__fsqrt_rn((s[0]+s[2])+(s[1]+s[3]));
        float r=read_bf(round_bf(v));
        rms[row]=r < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : r;
    }
    __syncthreads();
    if(!activate) {
        if(p<n) {
            for(unsigned k=lane;k<c;k+=16){
                float d=read_bf(round_bf(__fdiv_rn(read_bf(x[k*pitch+p]),rms[row])));
                float s=read_bf(round_bf(__fmul_rn(d,scale)));
                float z=read_bf(round_bf(__fmul_rn(s,read_bf(gain[k]))));
                out[k*n+p]=round_bf(__fadd_rn(z,0.f));
            }
        }
        return;
    }
    for(unsigned base=0;base<c;base+=32) {
        #pragma unroll
        for(unsigned j=lane;j<32;j+=16) {
            unsigned k=base+j;
            if (p<n && k<c)
                tile[j][row]=finish_act(x[k*pitch+p],rms[row],read_bf(gain[k]),scale);
        }
        __syncthreads();
        #pragma unroll
        for(unsigned j=lane;j<32;j+=16) {
            unsigned dest=blockIdx.x*32+j;
            if(dest<n && base+row<c)
                out[dest*c+base+row]=tile[row][j];
        }
        __syncthreads();
    }
}

// Nearest-exact 2x, NCHW row view to dense NHWC. Each source pixel is
// fetched once. No output outside this strip or its native halo is visited.
extern "C" __global__ void expand_layout2(
    const b16* x, b16* out, unsigned n, unsigned c, unsigned pitch, unsigned w) {
    __shared__ unsigned tile[32][33];
    unsigned p = blockIdx.x * 32 + threadIdx.x;
    unsigned base = blockIdx.y * 32;
    #pragma unroll
    for (unsigned j=threadIdx.y; j<32; j+=8)
        if(p<n && base+j<c) tile[j][threadIdx.x]=x[(base+j)*pitch+p];
    __syncthreads();
    unsigned k=base+threadIdx.x;
    #pragma unroll
    for(unsigned j=threadIdx.y; j<32; j+=8) {
        unsigned i=blockIdx.x*32+j;
        if(i<n && k<c) {
            unsigned offset=(i+(i/w)*w)*2*c+k;
            b16 a=tile[threadIdx.x][j];
            out[offset]=out[offset+c]=a;
            out[offset+2*w*c]=out[offset+2*w*c+c]=a;
        }
    }
}

// A cropped NHWC convolution result and a subpixel residual go directly
// to their final NCHW rows. Spatial repeat and the temporal crop are
// indices, not tensors. Round to BF16 *before* adding the residual.
extern "C" __global__ void skip_store2(
    const b16 *y, const b16 *skip, const b16 *bias, b16 *out,
    unsigned n, unsigned c, unsigned w, unsigned pitch, unsigned outpitch,
    unsigned copies, unsigned temporal, unsigned hasbias) {
    __shared__ unsigned tile[32][33];
    unsigned k=blockIdx.y*32+threadIdx.x;
    unsigned p=blockIdx.x*32;
    #pragma unroll
    for(unsigned j=threadIdx.y;j<32;j+=8)
        if (p+j<n && k<c) tile[threadIdx.x][j]=y[(p+j)*c+k];
    __syncthreads();
    p+=threadIdx.x;
    if(p>=n) return;
    unsigned row=p/w, col=p%w;
    unsigned sub=(row%2)*2+col%2;
    unsigned src=row/2*(w/2)+col/2;
    #pragma unroll
    for(unsigned j=threadIdx.y;j<32;j+=8) {
        unsigned chan=blockIdx.y*32+j;
        if(chan<c) {
            unsigned in_chan=(((chan+1)*temporal-1)*4+sub)/copies;
            b16 v=tile[j][threadIdx.x];
            if(hasbias) v=round_bf(__fadd_rn(read_bf(v),read_bf(bias[chan])));
            float r=read_bf(skip[in_chan*pitch+src]);
            out[chan*outpitch+p]=round_bf(__fadd_rn(read_bf(v),r));
        }
    }
}

// Consume the first spatial convolution's bias inside norm+SiLU. The add
// rounds to BF16 before the norm. Use exactly the norm_act_planes tree.
template<int STEPS>
__device__ __forceinline__ void with_bias(
    const b16* x, const b16* bias, const b16* gain, b16* y, unsigned n, unsigned c, float scale) {
    unsigned row = (blockIdx.x*blockDim.x+threadIdx.x)/16;
    if(row>=n) return;
    unsigned lane=threadIdx.x%16;
    b16 vals[STEPS];
    float s=0.0f;
    #pragma unroll
    for(unsigned j=0;j<STEPS;j++) {
        unsigned k=j*16+lane;
        if(k<c) {
            b16 h=round_bf(__fadd_rn(read_bf(x[row*c+k]),read_bf(bias[k])));
            vals[j]=h;
            float v=read_bf(h);
            s=__fadd_rn(s,__fmul_rn(v,v));
        }
    }
    unsigned mask=__activemask();
    float a=__shfl_sync(mask,s,lane%4,16);
    float b=__shfl_sync(mask,s,lane%4+4,16);
    float d=__shfl_sync(mask,s,lane%4+8,16);
    float e=__shfl_sync(mask,s,lane%4+12,16);
    float v=((a+b)+d)+e;
    v+=__shfl_xor_sync(mask,v,2,16);
    v+=__shfl_xor_sync(mask,v,1,16);
    float r=read_bf(round_bf(__fsqrt_rn(v)));
    float rms=r < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : r;
    #pragma unroll
    for(unsigned j=0;j<STEPS;j++) {
        unsigned k=j*16+lane;
        if(k<c) y[row*c+k]=finish_act(vals[j],rms,read_bf(gain[k]),scale);
    }
}
#define BIASED(S) extern "C" __global__ void bias_act_##S( \
 const b16* x, const b16* bias, const b16* gain, b16* y, unsigned n, unsigned c, float scale) { \
 with_bias<S>(x,bias,gain,y,n,c,scale); }
BIASED(6)
BIASED(9)
BIASED(12)
BIASED(18)
BIASED(24)
BIASED(36)

// A compact row window changes TensorIterator's byte span. For a single
// split along C, reduce both halves independently *before* the square root.
// Four sets of partial sums per half, exactly as in fused_planes. Holding
// 16 pixels per block bounds shared memory regardless of the input pitch.
extern "C" __global__ void split_plane_act(
    const b16 *x, const b16 *gain, b16 *out, unsigned n,
    unsigned pitch, unsigned c, float scale) {
    __shared__ float partial[32][16];
    __shared__ float rms[16];
    __shared__ unsigned tile[320][17];
    const unsigned lane=threadIdx.y;
    const unsigned r=threadIdx.x;
    const unsigned pixel=blockIdx.x*16+r;
    const unsigned start=lane%16+(lane/16)*(c/2);
    float sum=0.f;
    for(unsigned k=start;k<(1+lane/16)*(c/2);k+=16){
        const b16 a=pixel<n ? x[k*pitch+pixel] : 0;
        const float v=read_bf(a);
        tile[k][r]=a;
        sum=__fadd_rn(sum,__fmul_rn(v,v));
    }
    partial[lane][r]=sum;
    __syncthreads();
    if(lane==0) {
        float halves[2];
        #pragma unroll
        for(unsigned half=0;half<2;half++){
            float s[4];
            #pragma unroll
            for(unsigned j=0;j<4;j++){
                unsigned k=half*16+j;
                s[j]=((partial[k][r]+partial[k+4][r])+partial[k+8][r])+partial[k+12][r];
            }
            halves[half]=(s[0]+s[2])+(s[1]+s[3]);
        }
        const float length=read_bf(round_bf(__fsqrt_rn(__fadd_rn(halves[0],halves[1]))));
        rms[r]=length < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : length;
    }
    __syncthreads();
    for(unsigned j=lane*16+r;j<c*16;j+=512){
        unsigned col=j%c, row=j/c, p=blockIdx.x*16+row;
        if(p<n) out[p*c+col]=finish_act(tile[col][row],rms[row],read_bf(gain[col]),scale);
    }
}

// Finish the last identity residual and its pointwise output head together.
// Preserve NCTHW for the following full-sized projection. No edge padding,
// no reductions between different spatial locations and no weight packing.
extern "C" __global__ void residual_head(
    const b16 *x, const b16 *bias, const b16 *skip, const b16 *gain, b16 *out,
    unsigned n, unsigned c, unsigned skip_pitch, unsigned out_pitch, float scale) {
    __shared__ unsigned tile[320][33];
    __shared__ float partial[16][32];
    __shared__ float rms[32];
    const unsigned r=threadIdx.x, lane=threadIdx.y;
    const unsigned p=blockIdx.x*32+r;
    for(unsigned j=lane*32+r;j<c*32;j+=512){
        const unsigned row=j/c, k=j%c, pixel=blockIdx.x*32+row;
        tile[k][row]=pixel<n ? x[pixel*c+k] : 0;
    }
    __syncthreads();
    float sum=0.f;
    for(unsigned k=lane;k<c;k+=16){
        const b16 a=round_bf(__fadd_rn(read_bf(tile[k][r]),read_bf(bias[k])));
        const b16 z=round_bf(__fadd_rn(read_bf(a),p<n?read_bf(skip[k*skip_pitch+p]):0.f));
        tile[k][r]=z;
        const float v=read_bf(z);
        sum=__fadd_rn(sum,__fmul_rn(v,v));
    }
    partial[lane][r]=sum;
    __syncthreads();
    if(lane==0) {
        float s[4];
        #pragma unroll
        for(unsigned j=0;j<4;j++)
            s[j]=((partial[j][r]+partial[j+4][r])+partial[j+8][r])+partial[j+12][r];
        float length=read_bf(round_bf(__fsqrt_rn((s[0]+s[2])+(s[1]+s[3]))));
        rms[r]=length < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : length;
    }
    __syncthreads();
    if(p<n) for(unsigned k=lane;k<c;k+=16)
        out[k*out_pitch+p]=finish_act(tile[k][r],rms[r],read_bf(gain[k]),scale);
}

// Fuse bias, plane normalization, SiLU and transpose for wide convolutions.
// ATen distributes a pixel across several CTAs for long, aligned reductions.
// Recreate that structure locally. 'parts' is the original CTA count; each
// contains 4 warps with 4 independent per-thread sums. Even the final merge
// uses four running totals. Don't simplify the tree to a single reduction.
template<bool FROM_LAST>
__device__ __forceinline__ void bridge(
        const b16 *x, const b16 *bias, const b16 *gain, b16 *y, unsigned n,
        unsigned c, unsigned pitch, unsigned parts, unsigned hasbias, float scale) {
    // Each warp reads two pixels of NHWC, or 32 adjacent pixels of NCHW.
    __shared__ float tmp[16][33];
    __shared__ float lengths[32];
    __shared__ unsigned tile[32][33];
    const unsigned tid=threadIdx.x+threadIdx.y*32;
    const unsigned r=FROM_LAST ? tid/16 : threadIdx.x;
    const unsigned lane=FROM_LAST ? tid%16 : threadIdx.y;
    const unsigned p=blockIdx.x*32+r;
    float sums[4]={};
    for(unsigned t=0;t<parts;t++){
        float v=0.f;
        const unsigned start=4*t+lane%4+(lane/4)*4*parts;
        if(p<n) for(unsigned k=start;k<c;k+=16*parts){
            float a=read_bf(x[FROM_LAST ? p*c+k : k*pitch+p]);
            if(hasbias) a=read_bf(round_bf(__fadd_rn(a,read_bf(bias[k]))));
            v=__fadd_rn(v,__fmul_rn(a,a));
        }
        if(FROM_LAST) {
            // Each half warp owns one pixel. All lanes participate including tails.
            float a=__shfl_sync(0xffffffff,v,lane%4,16);
            float b=__shfl_sync(0xffffffff,v,lane%4+4,16);
            float d=__shfl_sync(0xffffffff,v,lane%4+8,16);
            float e=__shfl_sync(0xffffffff,v,lane%4+12,16);
            v=((a+b)+d)+e;
            v+=__shfl_xor_sync(0xffffffff,v,2,16);
            v+=__shfl_xor_sync(0xffffffff,v,1,16);
            sums[t%4]+=v;
        } else {
            tmp[lane][r]=v;
            __syncthreads();
            if(lane==0){
                float u[4];
                #pragma unroll
                for(unsigned i=0;i<4;i++)
                    u[i]=((tmp[i][r]+tmp[i+4][r])+tmp[i+8][r])+tmp[i+12][r];
                sums[t%4]+=(u[0]+u[2])+(u[1]+u[3]);
            }
            __syncthreads();
        }
    }
    if(lane==0){
        float v=(sums[0]+sums[2])+(sums[1]+sums[3]);
        float z=read_bf(round_bf(__fsqrt_rn(v)));
        lengths[r]=z < 1.0018652574217413e-12f ? 1.0018652574217413e-12f : z;
    }
    __syncthreads();
    if(FROM_LAST){
        if(p<n) for(unsigned k=lane;k<c;k+=16){
            b16 a=x[p*c+k];
            if(hasbias) a=round_bf(__fadd_rn(read_bf(a),read_bf(bias[k])));
            y[p*c+k]=finish_act(a,lengths[r],read_bf(gain[k]),scale);
        }
        return;
    }
    for(unsigned base=0;base<c;base+=32){
        #pragma unroll
        for(unsigned j=threadIdx.y;j<32;j+=16) {
            unsigned row=FROM_LAST?j:threadIdx.x;
            unsigned k=base+(FROM_LAST?threadIdx.x:j);
            unsigned pixel=blockIdx.x*32+row;
            if(pixel<n && k<c){
                b16 a=x[FROM_LAST ? pixel*c+k : k*pitch+pixel];
                if(hasbias) a=round_bf(__fadd_rn(read_bf(a),read_bf(bias[k])));
                tile[j][threadIdx.x]=finish_act(a,lengths[row],read_bf(gain[k]),scale);
            }
        }
        __syncthreads();
        #pragma unroll
        for(unsigned j=threadIdx.y;j<32;j+=16) {
            unsigned pixel=blockIdx.x*32+(FROM_LAST?threadIdx.x:j);
            unsigned k=base+(FROM_LAST?j:threadIdx.x);
            if(pixel<n && k<c) y[FROM_LAST ? k*n+pixel : pixel*c+k]=tile[threadIdx.x][j];
        }
        __syncthreads();
    }
}
#define BRIDGE(N,L) extern "C" __global__ void N( \
    const b16 *x, const b16 *bias, const b16 *gain, b16 *y, unsigned n, \
    unsigned c, unsigned pitch, unsigned parts, unsigned hasbias, float scale) { \
    bridge<L>(x,bias,gain,y,n,c,pitch,parts,hasbias,scale); }
BRIDGE(bridge_to_last,false)
BRIDGE(bridge_from_last,true)
