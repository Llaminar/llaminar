/** @file CUDADeepSeekV4PrefillScored256.cuh
 * @brief Scored Hopper TP router, borrowing both retired routed teams before grouping.
 * Each warp owns 32x32 results, preserving ascending K16 and the full FP32 chain.
 */
#pragma once
#include "kernels/cuda/CUDABlockPhaseScope.cuh"
namespace llaminar2::deepseek4::cuda::post_attention::scored256
{
    using namespace inline_dense;
    struct alignas(16) Stage { std::uint16_t x[128*64], gate[64*64]; };
    static_assert(4*sizeof(Stage) <= 140*1024);

    /** Each lane issues four input and two gate vectors. No padded global reads. */
    __device__ __forceinline__ void issue(Stage &s, const std::uint16_t *x, const std::uint16_t *gate,
        unsigned tile, unsigned remaining)
    {
        const unsigned r = threadIdx.x / 8, k = (threadIdx.x % 8)*8;
#pragma unroll
        for (unsigned j=0; j<6; ++j)
        {
            const unsigned i=r+32*(j<4?j:j-4);
            const unsigned dst=address((j<4?s.x:s.gate)+word(i,k));
            const bool valid=j>=4 || i<remaining;
            const auto *src=(j<4?x:gate)+(valid?i:0)*4096+tile*64+k;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst),"l"(src),"r"(valid?16:0):"memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    /** Four-stage K64 ring. Empty commits drain the last three groups. */
    template<class Phase = ::llaminar2::cuda::FullBlockPhase>
    __device__ __forceinline__ void project(Stage *ring, const std::uint16_t *x, const std::uint16_t *gate,
        float *out, unsigned rows)
    {
        const unsigned lane=threadIdx.x%32, m=(threadIdx.x/64)*32, n=(threadIdx.x/32%2)*32;
        float c[2][4][4]{};
#pragma unroll
        for(unsigned t=0;t<3;++t) issue(ring[t],x,gate,t,rows);
#pragma unroll 1
        for(unsigned t=0;t<64;++t)
        {
            if(t<61) issue(ring[(t+3)%4],x,gate,t+3,rows);
            else asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 3;" ::: "memory");
            Phase::join();
            auto &s=ring[t%4];
#pragma unroll
            for(unsigned k=0;k<64;k+=16)
            {
                unsigned a[2][4];
#pragma unroll
                for(unsigned i=0;i<2;++i)
                {
                    const unsigned src=address(s.x+word(m+16*i+lane%16,k+lane/16*8));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(a[i][0]),"=r"(a[i][1]),"=r"(a[i][2]),"=r"(a[i][3]):"r"(src):"memory");
                }
#pragma unroll
                for(unsigned j=0;j<4;++j)
                {
                    unsigned b0,b1;
                    const unsigned src=address(s.gate+word(n+j*8+lane%8,k+lane/8%2*8));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(src):"memory");
#pragma unroll
                    for(unsigned i=0;i<2;++i)
                    {
                        auto &v=c[i][j];
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
                            : "r"(a[i][0]),"r"(a[i][1]),"r"(a[i][2]),"r"(a[i][3]),"r"(b0),"r"(b1));
                    }
                }
            }
            Phase::join();
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
        for(unsigned i=0;i<2;++i)
#pragma unroll
            for(unsigned j=0;j<4;++j)
#pragma unroll
                for(unsigned q=0;q<4;++q)
                {
                    unsigned r=m+16*i+lane/4+8*(q/2);
                    if(r<rows) out[256*r+n+8*j+lane%4*2+q%2]=c[i][j][q];
                }
    }

    /** Numeric ordering for warp integer reductions. Both signs of zero tie. */
    __device__ __forceinline__ unsigned ordered(float x)
    {
        unsigned bits=__float_as_uint(x==0.f?0.f:x);
        return bits ^ ((int(bits)>>31)|0x80000000u);
    }

    /** Rank 256 keys by value, then lower expert ID. Zero is below ordered(-inf). */
    __device__ __forceinline__ int pop(unsigned (&keys)[8], int lane)
    {
        unsigned best=0;
#pragma unroll
        for(int j=0;j<8;++j) best=max(best,keys[j]);
        best=__reduce_max_sync(0xffffffffu,best);
        int winner=256;
#pragma unroll
        for(int j=7;j>=0;--j) if(keys[j]==best) winner=lane+32*j;
        winner=__reduce_min_sync(0xffffffffu,winner);
#pragma unroll
        for(int j=0;j<8;++j) if(lane+32*j==winner) keys[j]=0;
        return winner;
    }

    /** Preserve both rankings, including tied masked scores, and the original CTA sum tree. */
    __device__ __forceinline__ void select(const ScoredPostAttentionRoutes &a, unsigned rows)
    {
        const int lane=threadIdx.x%32;
        const unsigned warps = blockDim.x / 32u;
        for(unsigned row=blockIdx.x*warps+threadIdx.x/32;row<rows;row+=gridDim.x*warps)
        {
            const auto &p=a.selection;
            const int token=p.imageBias||p.hashTable?p.tokens[row]:-1;
            const bool image=p.imageBias && token>=p.imageBase && token<p.imageBase+p.imageCount;
            const bool hashed=p.hashTable && !image; // The table names the six experts; image rows are ranked in every layer.
            if(hashed && (token<0 || token>=p.hashVocabulary)) __trap();
            const float *bias=image?p.imageBias:p.bias;
            float v[8]; unsigned keys[8]; int id[6];
#pragma unroll
            for(int j=0;j<8;++j)
            {
                int e=lane+32*j;
                float x=a.logits[row*256+e];
                v[j]=sqrtf(x>20.f?x:log1pf(expf(x)));
                keys[j]=hashed?1u:ordered(v[j]+bias[e]);
            }
            // Either way a chosen expert ends with key zero.
            if(hashed)
            {
                const auto *chosen=p.hashTable+std::size_t(token)*6;
#pragma unroll
                for(int k=0;k<6;++k)
                {
                    const int e=chosen[k];
#pragma unroll
                    for(int j=0;j<8;++j) if(lane+32*j==e) keys[j]=0;
                }
            }
            else
#pragma unroll
                for(int k=0;k<6;++k) pop(keys,lane);
#pragma unroll
            for(int j=0;j<8;++j)
            {
                v[j]=keys[j]?-1.e30f:logf(v[j]);
                keys[j]=ordered(v[j]);
            }
#pragma unroll
            for(int k=0;k<6;++k) id[k]=pop(keys,lane);
            float top=0.f;
#pragma unroll
            for(int j=0;j<8;++j) if(id[0]==lane+j*32) top=v[j];
            top=__shfl_sync(0xffffffffu,top,id[0]%32);
            float tree[8];
#pragma unroll
            for(int j=0;j<8;++j) tree[j]=v[j]=expf(v[j]-top);
#pragma unroll
            for(int s=4;s;s>>=1)
#pragma unroll
                for(int j=0;j<s;++j) tree[j]+=tree[j+s];
            float sum=tree[0];
            for(int d=16;d;d>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,d);
            sum=__shfl_sync(0xffffffffu,sum,0);
#pragma unroll
            for(int j=0;j<8;++j) a.logits[row*256+lane+j*32]=v[j]=sum>0?v[j]/sum:0.f;
            float denom=0.f, own=0.f;
            int expert=0;
#pragma unroll
            for(int k=0;k<6;++k)
            {
                float val=0.f;
#pragma unroll
                for(int j=0;j<8;++j) if(id[k]==lane+32*j) val=v[j];
                val=__shfl_sync(0xffffffffu,val,id[k]%32);
                denom+=val;
                if(lane==k) {own=val;expert=id[k];}
            }
            if(lane<6)
            {
                a.ids[row*6+lane]=float(expert);
                a.weights[row*6+lane]=__fmul_rn(denom>0?own/denom:own,a.routeScale);
            }
        }
    }
}
