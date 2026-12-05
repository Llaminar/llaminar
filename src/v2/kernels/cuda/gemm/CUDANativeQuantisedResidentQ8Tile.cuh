/**
 * @file CUDANativeQuantisedResidentQ8Tile.cuh
 * @brief Direct-copy Q8_0 specialization of the CUDA resident BK64 tile.
 *
 * Physical Q8_0 payload bytes already are the signed tensor-core operands.
 * Paired lanes copy one contiguous K32 block per output column directly into
 * the original matrix-load layout. There is no decode stage, duplicated
 * register payload, or extra graph submission. Scale bits and the ascending
 * rounded K32/partition sums are inherited from the general BK64 contract.
 */
#pragma once

#include "CUDANativeQuantisedPrefillDevice.cuh"
#include "CUDANativeQuantisedResidentBK64.cuh"

namespace llaminar2::cuda::prefill
{
    /** @brief One CTA-owned pair of K32 operands and the original per-block scale words. */
    struct ResidentQ8TileScratch
    {
        alignas(16) std::int8_t a[ResidentBK64Geometry::rows * SMEM_STRIDE_64];
        alignas(16) std::int8_t b[ResidentBK64Geometry::columns * SMEM_STRIDE_64];
        float activation[ResidentBK64Geometry::rows][2];
        std::uint16_t weight[2][ResidentBK64Geometry::columns];
    };
    static_assert(sizeof(ResidentQ8TileScratch) <= sizeof(ResidentBK64Scratch));
    static_assert(alignof(ResidentQ8TileScratch) <= alignof(ResidentBK64Scratch));
    static_assert(!nativeQuantisedSuperblockCodable(kResidentBK64Q8_0));

    /**
     * @brief Evaluate one complete exact-width Q8 output tile with original accumulation order.
     * @param p Cold-authenticated Q8_0 matrix, output and canonical M1 reducer.
     * @param input Canonically quantized K32 codes from the enclosing grid publication.
     * @param inputScales Original FP32 scale per live activation K32 block.
     * @param rows Exact active request-row count.
     * @param mTile,nTile Exact positive output coordinates; only the last MMA tile can be partial.
     * @param scratch Exclusive CTA-local storage reused after the caller joins its tile.
     */
    __device__ __forceinline__ void executeResidentQ8Tile(const ResidentBK64Projection &p,
        const std::int8_t *input, const float *inputScales, int rows, unsigned mTile, unsigned nTile,
        ResidentQ8TileScratch &scratch)
    {
#if __CUDA_ARCH__ >= 800
        using Geometry = ResidentBK64Geometry;
        using namespace llaminar2::cuda_native_quantised;
        static_assert(Geometry::rows == 16 && Geometry::columns == 64 && Geometry::threads == 256);
        constexpr int stride = SMEM_STRIDE_64;
        const auto &w = p.weights;
        const auto *const scaleBits = static_cast<const std::uint16_t *>(w.scales);
        const int n = w.n, k = w.k, blocks = static_cast<int>(w.blocks_per_row);
        const int m0 = static_cast<int>(mTile * Geometry::rows);
        const int n0 = static_cast<int>(nTile * Geometry::columns);
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warpN = (tid >> 5) * 8;
        const int r0 = lane >> 2, c0 = warpN + frag_col(lane, 0), c1 = c0 + 1;
        float partial[4]{}, result[4]{};
        int partitionEnd = p.serial.blocks_per_partition;
#pragma unroll 1
        for (int base = 0; base < blocks; base += 2)
        {
            // Two adjacent lanes load both halves of one *physical* Q8_0
            // block. Its block-major placement is shared with the general
            // decoder; an inactive tail lane copies zero bytes from global.
            const int column = (tid >> 1) & 63, bHalf = tid >> 7, bVector = (tid & 1) * 16;
            const int gc = n0 + column, bk = base + bHalf;
            const bool validB = gc < n && bk < blocks;
            const auto payload = validB ? w.payload + (static_cast<std::size_t>(bk) * n + gc) * 32u + bVector : w.payload;
            cp_async_cg_16_zfill_128(scratch.b + column * stride + bHalf * 32 + bVector, payload, validB ? 16 : 0);
            if (tid < 64)
            {
                const int local = tid >> 2, bytes = (tid & 3) * 16, gr = m0 + local;
                const bool validA = gr < rows && base + (bytes >> 5) < blocks;
                const auto source = validA ? input + static_cast<std::size_t>(gr) * k + base * 32 + bytes : input;
                cp_async_cg_16_zfill_128(scratch.a + local * stride + bytes, source, validA ? 16 : 0);
            }
            cp_async_commit();
            // Float activations and FP16-bit weights keep separate scale owners.
            // Neither is narrowed, reordered or reconstituted from output data.
            if (tid < 128)
            {
                const int col = tid & 63, half = tid >> 6, block = base + half, global = n0 + col;
                scratch.weight[half][col] = block < blocks && global < n
                    ? scaleBits[static_cast<std::size_t>(block) * n + global] : std::uint16_t{0};
                if (col < 16)
                {
                    const auto row = m0 + col;
                    scratch.activation[col][half] = block < blocks && row < rows
                        ? inputScales[static_cast<std::size_t>(row) * blocks + block] : 0.f;
                }
            }
            cp_async_wait<0>();
            __syncthreads(); // Both matrix operands and both original scale planes are published.
#pragma unroll 1
            for (int half = 0; half < 2; ++half)
            {
                const int block = base + half;
                if (block >= blocks) break;
                const int offset = half * 32;
                std::uint32_t aFrag[4], bFrag[2];
                load_ldmatrix_a_m16n8k32(aFrag, reinterpret_cast<const int *>(scratch.a + offset), stride / 4, lane);
                load_ldmatrix_b_m16n8k32(bFrag, reinterpret_cast<const int *>(scratch.b + warpN * stride + offset), stride / 4, lane);
                std::int32_t dot[4]{};
                mma_m16n8k32_s8(dot, aFrag, bFrag);
                const float s0 = scratch.activation[r0][half], s1 = scratch.activation[r0 + 8][half];
                const auto b0 = scratch.weight[half][c0], b1 = scratch.weight[half][c1];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const float sa = e < 2 ? s0 : s1;
                    const auto sb = e & 1 ? b1 : b0;
                    const auto value = native_quantised_block_contribution_from_reduced_terms_rn<kResidentBK64Q8_0>(
                        dot[e], 0, sa, sb, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                    partial[e] = __fadd_rn(partial[e], value);
                }
                if (p.orderedReducer && (block + 1 == blocks || block + 1 == partitionEnd))
                {
                    partitionEnd += p.serial.blocks_per_partition;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        result[e] = __fadd_rn(result[e], __fmul_rn(1.0f, partial[e]));
                        partial[e] = 0.0f;
                    }
                }
            }
            if (base + 2 < blocks) __syncthreads(); // The next K pair reuses this same bank.
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int r = m0 + frag_row(lane, e), c = n0 + ((e & 1) ? c1 : c0);
            if (r < rows && c < n)
                p.output[static_cast<std::size_t>(r) * n + c] = p.orderedReducer ? result[e] : partial[e];
        }
#else
        __trap(); // Cold binding rejects an architecture without m16n8k32.
#endif
    }
}
