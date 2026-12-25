/**
 * @file CUDAResidentPositionMajorFloatingTile.cuh
 * @brief Position-major delivery of the original ordered FP32 floating projection tile.
 *
 * Arithmetic contract (identical to fp::originalBlockDot and to the warp-column
 * tile in CUDAResidentProjectionWave.cuh for every published cell):
 *  - 256 K chains per cell; chain c accumulates the terms k = c, c+256, ... in
 *    ascending K order, starting from +0, one fused multiply-add per present
 *    term. An absent tail term is skipped, never added as a padded zero.
 *  - The fold is the original block tree: (c, c+128) + (c+64, c+192) and
 *    (c+32, c+160) + (c+96, c+224), their sum, then the warp shuffle-down
 *    strides 16, 8, 4, 2 and 1 into lane zero.
 *
 * Only data delivery differs from the warp-column tile. Thread t owns the
 * original chain position t of the cells of one row pass in registers: it
 * reads its own coalesced activation word of each pass row and weight word of
 * each tile column per 256-wide K step and reuses each word across the pass.
 * The K loop therefore has no shared staging and no CTA join, and it keeps a
 * D-step register lookahead, where the warp-column tile issues one shared load
 * per FMA and joins twice per step. Each pass then folds its chains through a
 * 24 KiB stage of 24 cell planes (three joins' worth of cells per round), so
 * an 8 x 8 tile joins at most eight times instead of sixteen. The stage is an
 * existing union member of ResidentProjectionScratch, exactly its size; no
 * allocation, graph node or launch geometry changes.
 *
 * PassRows selects how many of the tile's eight rows share one K sweep: 8
 * keeps 64 chains in registers and reads every operand once; 4 halves the
 * chains for register-bound owners, at the cost of a second weight sweep when
 * more than four rows are live. Neither choice touches a chain or the tree.
 *
 * Rows beyond the live prefix and columns beyond N never reach memory: their
 * reads are clamped to the last live row or owned column (so no load is
 * predicated or out of bounds) and their chains are never published.
 */
#pragma once

#include "kernels/cuda/CUDABlockPhaseScope.cuh"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::resident_projection::position_major
{
    /** @brief Live input rows and output columns of one tile (the warp-column tile's geometry). */
    inline constexpr unsigned kRows = 8u, kColumns = 8u;
    /** @brief Original chain positions; one per participating thread. */
    inline constexpr unsigned kChains = 256u;
    /** @brief Cell planes folded per tree round; eight warps fold three cells each. */
    inline constexpr unsigned kStagedCells = 24u;

    /** @brief CTA-exclusive tree stage: [cell of the round][chain position]. */
    struct Stage
    {
        float cells[kStagedCells][kChains];
    };
    static_assert(sizeof(Stage) == 24576u);

    /**
     * @brief Operand delivery fixed by the composing owner's register budget; never arithmetic.
     * @var passRows Tile rows sharing one K sweep: 8 (64 register chains) or 4 (32).
     * @var lookahead K steps of register prefetch, at least one.
     */
    struct Delivery
    {
        unsigned passRows = kRows;
        unsigned lookahead = 2u;
    };

    /**
     * @brief One chain term: a single round-to-nearest fused multiply-add from the running sum.
     * @details The inline PTX is opaque to NVVM, so the first term of a chain
     * (from +0) cannot be folded into a multiply under --use_fast_math, which
     * would turn FFMA(-0, +1, +0) = +0 into -0. `.ftz` is the CUDA backend's
     * compilation contract (CMAKE_CUDA_FLAGS --ftz=true), under which the
     * warp-column tile's `chain += a * b` compiles to the same FFMA.FTZ.
     */
    __device__ __forceinline__ float chainFma(float a, float b, float c)
    {
        float d;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
        return d;
    }

    /**
     * @brief Publish one tile of an FP32 row-major input by an FP32 [N, K] weight.
     * @tparam Phase Exactly the 256 participating threads; join() spans all of them.
     *         The caller gates the whole tile loop with the phase's participation.
     * @tparam Policy Pass rows and register lookahead. Chain order and tree are independent of both.
     * @param weights Native FP32 weights, row c holds output column c.
     * @param output FP32 destination with row stride @p columns.
     * @param columns Positive N. @param input Live FP32 rows, row stride @p reduction.
     * @param reduction Positive K.
     * @param firstRow First live row of the tile. @param liveRows Live rows in [1, 8].
     * @param firstColumn First column of the tile, below @p columns.
     * @param stage CTA-exclusive scratch; free again when this function returns.
     */
    template<class Phase = FullBlockPhase, Delivery Policy = Delivery{}>
    __device__ __forceinline__ void publishTile(const float *weights, float *output, unsigned columns,
        const float *input, unsigned reduction, unsigned firstRow, unsigned liveRows, unsigned firstColumn,
        Stage &stage)
    {
        constexpr unsigned R = Policy.passRows, D = Policy.lookahead, C = kColumns, cells = R * C;
        static_assert(D > 0u && (R == 8u || R == 4u));
        constexpr unsigned rounds = (cells + kStagedCells - 1u) / kStagedCells;
        const unsigned t = threadIdx.x;
        const unsigned remainingColumns = columns - firstColumn;
        const unsigned liveColumns = remainingColumns < C ? remainingColumns : C;
        const unsigned warp = t / 32u, lane = t & 31u;
        // Clamped weight sources: dead columns repeat an owned word.
        const float *w[C];
#pragma unroll
        for (unsigned c = 0u; c < C; ++c)
            w[c] = weights + static_cast<std::size_t>(firstColumn + (c < liveColumns ? c : liveColumns - 1u)) * reduction + t;
        const unsigned steps = reduction / kChains;
        const unsigned tail = reduction - steps * kChains;

#pragma unroll 1
        for (unsigned pass = 0u; pass < kRows / R; ++pass)
        {
            const unsigned passRow = pass * R;
            if (passRow >= liveRows) break; // CTA-uniform
            // Clamped activation sources: dead rows repeat the last live row.
            const float *a[R];
#pragma unroll
            for (unsigned r = 0u; r < R; ++r)
            {
                const unsigned row = passRow + r;
                a[r] = input + static_cast<std::size_t>(firstRow + (row < liveRows ? row : liveRows - 1u)) * reduction + t;
            }

            float chains[R][C];
#pragma unroll
            for (unsigned r = 0u; r < R; ++r)
#pragma unroll
                for (unsigned c = 0u; c < C; ++c) chains[r][c] = 0.0f;
            const auto accumulate = [&](const float (&x)[R], const float (&y)[C]) {
#pragma unroll
                for (unsigned r = 0u; r < R; ++r)
#pragma unroll
                    for (unsigned c = 0u; c < C; ++c) chains[r][c] = chainFma(x[r], y[c], chains[r][c]);
            };

            // Complete 256-wide steps: every thread owns a present term.
            float act[D][R], wt[D][C];
            const auto fetch = [&](unsigned slot, std::size_t offset) {
#pragma unroll
                for (unsigned r = 0u; r < R; ++r) act[slot][r] = a[r][offset];
#pragma unroll
                for (unsigned c = 0u; c < C; ++c) wt[slot][c] = w[c][offset];
            };
#pragma unroll
            for (unsigned d = 0u; d < D; ++d)
                if (d < steps) fetch(d, static_cast<std::size_t>(d) * kChains);
#pragma unroll 1
            for (unsigned s = 0u; s < steps; s += D)
            {
#pragma unroll
                for (unsigned d = 0u; d < D; ++d)
                {
                    if (s + d >= steps) break; // final partial group never consumes a stale slot
                    float x[R], y[C];
#pragma unroll
                    for (unsigned r = 0u; r < R; ++r) x[r] = act[d][r];
#pragma unroll
                    for (unsigned c = 0u; c < C; ++c) y[c] = wt[d][c];
                    if (s + d + D < steps) fetch(d, static_cast<std::size_t>(s + d + D) * kChains);
                    accumulate(x, y);
                }
            }
            // Incomplete last step: chain positions at or beyond the tail skip the term.
            if (t < tail)
            {
                float x[R], y[C];
                const auto offset = static_cast<std::size_t>(steps) * kChains;
#pragma unroll
                for (unsigned r = 0u; r < R; ++r) x[r] = a[r][offset];
#pragma unroll
                for (unsigned c = 0u; c < C; ++c) y[c] = w[c][offset];
                accumulate(x, y);
            }

            // Original block tree. Cell i of the pass is (row i % R, column i / R);
            // warp v folds cells v, v + 8 and v + 16 of each round.
#pragma unroll
            for (unsigned round = 0u; round < rounds; ++round)
            {
                if (round * kStagedCells / R >= liveColumns) break; // CTA-uniform: no owned column remains
#pragma unroll
                for (unsigned j = 0u; j < kStagedCells; ++j)
                {
                    const unsigned cell = round * kStagedCells + j;
                    if (cell < cells) stage.cells[j][t] = chains[cell % R][cell / R];
                }
                Phase::join();
#pragma unroll
                for (unsigned m = 0u; m < kStagedCells / 8u; ++m)
                {
                    const unsigned j = warp + 8u * m, cell = round * kStagedCells + j;
                    const unsigned row = passRow + cell % R, column = cell / R;
                    if (cell >= cells || row >= liveRows || column >= liveColumns) continue; // warp-uniform
                    const float *q = stage.cells[j];
                    // Original pairings: (L, L+128), (L+64, L+192), (L+32, L+160), (L+96, L+224).
                    const float low = (q[lane] + q[lane + 128u]) + (q[lane + 64u] + q[lane + 192u]);
                    const float high = (q[lane + 32u] + q[lane + 160u]) + (q[lane + 96u] + q[lane + 224u]);
                    float result = low + high;
#pragma unroll
                    for (int stride = 16; stride > 0; stride >>= 1)
                        result += __shfl_down_sync(0xffffffffu, result, stride);
                    if (!lane)
                        output[static_cast<std::size_t>(firstRow + row) * columns + firstColumn + column] = result;
                }
                // Retire every reader before the next round, pass or tile rewrites the stage.
                Phase::join();
            }
        }
    }
} // namespace llaminar2::cuda::resident_projection::position_major
