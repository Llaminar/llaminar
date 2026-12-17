#pragma once
#include <mma.h>
#include <cuda_bf16.h>

namespace llaminar2::deepseek4::cuda::post_attention::mixer_wmma_93a1de1db
{
    /** @brief Per-warp operand tiles and a transient FP32 publication tile. */
    struct alignas(32) Tile
    {
        __nv_bfloat16 x[32 * 16];
        __nv_bfloat16 w[32 * 16];
        float c[16 * 16];
    };

    /** @brief Batched 32-row mixer. Only live FP32 coefficients leave the tile.
     * BF16 conversion and the tensor accumulator are a separate numerical
     * policy. The residual still belongs to the original FP32 trunk bank.
     */
    template<bool Compensated>
    __device__ __forceinline__ void project(const wave::ResidentProjectionWave<1u> &arg,
        unsigned rows, Tile *tiles, float *parts, cooperative_groups::grid_group grid)
    {
        namespace mma = nvcuda::wmma;
        constexpr unsigned k = 16384, n = 24, mTile = 32, partitions = 8, kPart = k / partitions;
        static_assert(sizeof(Tile) == 3072);
        const auto &p = arg.projections[0];
        if (arg.count != 1 || arg.packs || arg.reduction != k || p.columns != n ||
            p.kind != wave::ResidentProjectionEncoding::F32) cuda_detail::invalidDeviceState();
        const auto *const weights = static_cast<const float *>(p.floating);
        const unsigned warp = threadIdx.x / 32u, lane = threadIdx.x % 32u, warps = blockDim.x / 32u;
        auto &tile = tiles[warp];
        for (auto work = blockIdx.x * warps + warp; work < partitions * ((rows + mTile - 1u) / mTile);
             work += gridDim.x * warps)
        {
            const unsigned first = work / partitions * mTile, part = work % partitions;
            mma::fragment<mma::accumulator,16,16,16,float> c[2][2];
#pragma unroll
            for (unsigned i=0; i<2; ++i)
#pragma unroll
                for (unsigned j=0; j<2; ++j) mma::fill_fragment(c[i][j], 0.0f);
            // Deliberately independent of the production register layout:
            // stage each product through WMMA, including both residual terms.
            for (unsigned base=part*kPart; base<(part+1u)*kPart; base+=16u)
            for (unsigned term=0; term<(Compensated ? 3u : 1u); ++term)
            {
#pragma unroll
                for (unsigned item=2u*lane; item<32u*16u; item+=64u)
                {
                    const unsigned r=item/16u, col=item%16u;
                    const auto *x=arg.input+std::size_t(first+min(r,rows-first-1u))*k+base+col;
                    const auto *w=weights+std::size_t(min(r,n-1u))*k+base+col;
                    const auto x0=first+r<rows ? x[0] : 0.0f, x1=first+r<rows ? x[1] : 0.0f;
                    const auto w0=r<n ? w[0] : 0.0f, w1=r<n ? w[1] : 0.0f;
                    const auto component=[](float v, bool residual) {
                        const float hi = __bfloat162float(__float2bfloat16_rn(v));
                        return residual ? __fsub_rn(v, hi) : v;
                    };
                    *reinterpret_cast<__nv_bfloat162 *>(tile.x+item)=__floats2bfloat162_rn(
                        component(x0,term==2),component(x1,term==2));
                    *reinterpret_cast<__nv_bfloat162 *>(tile.w+item)=__floats2bfloat162_rn(
                        component(w0,term==1),component(w1,term==1));
                }
                __syncwarp();
                mma::fragment<mma::matrix_b,16,16,16,__nv_bfloat16,mma::col_major> b[2];
#pragma unroll
                for (unsigned j=0; j<2; ++j) mma::load_matrix_sync(b[j],tile.w+256u*j,16);
#pragma unroll
                for (unsigned i=0; i<2; ++i)
                {
                    mma::fragment<mma::matrix_a,16,16,16,__nv_bfloat16,mma::row_major> a;
                    mma::load_matrix_sync(a,tile.x+256u*i,16);
#pragma unroll
                    for (unsigned j=0; j<2; ++j) mma::mma_sync(c[i][j],a,b[j],c[i][j]);
                }
                __syncwarp();
            }
#pragma unroll
            for (unsigned i=0; i<2; ++i)
#pragma unroll
                for (unsigned j=0; j<2; ++j)
                {
                    mma::store_matrix_sync(tile.c,c[i][j],16,mma::mem_row_major);
                    __syncwarp();
                    for (auto cell=lane; cell<256u; cell+=32u)
                    {
                        const unsigned row=first+16u*i+cell/16u, col=16u*j+cell%16u;
                        if (row<rows && col<n) parts[(std::size_t(part)*rows+row)*n+col]=tile.c[cell];
                    }
                    __syncwarp();
                }
        }
        grid.sync(); // The rounded router bank is still owned by mixer partials.
        for (auto cell=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; cell<std::size_t(rows)*n;
             cell+=std::size_t(gridDim.x)*blockDim.x)
        {
            float result=parts[cell];
#pragma unroll
            for (unsigned part=1; part<partitions; ++part)
                result=__fadd_rn(result,parts[std::size_t(part)*rows*n+cell]);
            p.output[cell]=result;
        }
    }
}
