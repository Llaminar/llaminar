/**
 * @file CUDADeepSeekV41ExpertRows.cuh
 * @brief Routed experts of a chunk: group the rows by expert, then multiply up to 64 rows with one read of an expert's weights.
 *
 * The order is fixed: expert, then row. Integer sets and counters produce it, so it does not depend on the grid. The products are exact
 * integer sums of 32 inputs on the tensor cores; each sum is scaled and added in the order of MoEProjectionNumericalContract. A row
 * therefore has the bytes that it has alone, in decode, and on the CPU.
 */
#pragma once

#include "CUDADeepSeekV41Tiles.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/gemm/CUDAResidentRoutedImmaTeam.cuh"
#include "kernels/cuda/moe/CUDAResidentDecodePlanBody.cuh"
#include "tensors/MXFP4Format.h"

namespace llaminar2::deepseek41::cuda_grid
{
inline constexpr int kExpertTileRows = 64, kExpertTileColumns = 64;

/** @name Row sets
 * @{ */
/** @brief Empty the sets for the live rows; the whole grid takes part. */
template <class G> __device__ __forceinline__ void clearExpertRowsWave(const PostGridArguments &a, int rows)
{
    const int stride = expertRowWords(a.extents.capacity), words = expertRowWords(rows);
    for (unsigned i = blockIdx.x * kThreads + threadIdx.x; i < static_cast<unsigned>(G::experts * words); i += gridDim.x * kThreads)
        a.expertRows[i / words * stride + i % words] = 0;
}
template <class G> struct ExpertCounts
{
    std::int32_t rows[G::experts];
};
/** @brief First entry and first tile of every expert; one block. */
template <class G> __device__ __forceinline__ void orderExpertsTile(const PostGridArguments &a, int rows, ExpertCounts<G> &counts)
{
    const int stride = expertRowWords(a.extents.capacity), words = expertRowWords(rows);
    for (int e = static_cast<int>(threadIdx.x); e < G::experts; e += static_cast<int>(kThreads))
    {
        int count = 0;
#pragma unroll 1
        for (int w = 0; w < words; ++w) count += __popc(a.expertRows[e * stride + w]);
        counts.rows[e] = count;
    }
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e <= G::experts; e += static_cast<int>(kThreads))
    {
        int entries = 0, tiles = 0;
#pragma unroll 1
        for (int before = 0; before < e; ++before)
        {
            entries += counts.rows[before];
            tiles += (counts.rows[before] + kExpertTileRows - 1) / kExpertTileRows;
        }
        a.expertFirst[e] = entries;
        a.expertFirst[G::experts + 1 + e] = tiles;
    }
    __syncthreads();
}
/** @brief Write the rows of one expert in ascending order; one warp. */
template <class G> __device__ __forceinline__ void listExpertRowsWarp(const PostGridArguments &a, int rows, int expert)
{
    const int stride = expertRowWords(a.extents.capacity), words = expertRowWords(rows), lane = static_cast<int>(threadIdx.x & 31u);
    int at = a.expertFirst[expert];
#pragma unroll 1
    for (int w = 0; w < words; ++w)
    {
        const std::uint32_t set = a.expertRows[expert * stride + w];
        if (set >> lane & 1u)
        {
            const int row = 32 * w + lane;
            const float *const ids = atRow(a.routeIds, row, G::routes);
            int route = 0;
#pragma unroll
            for (int r = 1; r < G::routes; ++r)
                if (ids[r] == static_cast<float>(expert)) route = r;
            a.routeOrder[at + __popc(set & ((1u << lane) - 1u))] = row * G::routes + route;
        }
        at += __popc(set);
    }
}
/** @} */

/** @brief Up to kExpertTileRows entries of one expert. */
struct ExpertTile
{
    int expert, first, rows;
};
/** @brief Expert tile number @p tile. */
template <class G> __device__ __forceinline__ ExpertTile expertTile(const PostGridArguments &a, int tile)
{
    const std::int32_t *const firstTile = a.expertFirst + G::experts + 1;
    int low = 0, high = G::experts;
    while (high - low > 1)
    {
        const int middle = (low + high) / 2;
        if (firstTile[middle] <= tile) low = middle;
        else high = middle;
    }
    const int first = a.expertFirst[low] + (tile - firstTile[low]) * kExpertTileRows;
    return {low, first, min(kExpertTileRows, a.expertFirst[low + 1] - first)};
}

/** @brief Weights and activations of a few blocks of 32 inputs for one tile. */
struct alignas(16) ExpertStage
{
    static constexpr int kBlocks = 4;
    std::uint32_t codes[kBlocks][kExpertTileRows * 8];
    float scales[kBlocks][kExpertTileRows];
    std::uint32_t weights[kBlocks][kExpertTileColumns * 4];
    alignas(16) std::uint8_t exponents[kBlocks][kExpertTileColumns];
};
struct ExpertTileScratch
{
    static constexpr int kDepth = 2;
    int source[kExpertTileRows]; ///< Row of the activation bank, -1 for none.
    union
    {
        ExpertStage stages[kDepth];
        float sums[kExpertTileRows][kExpertTileColumns];
    };
};
/** @brief Blocks of one MXFP4 matrix with @c outputs columns, from column @c column on. */
struct ExpertColumns
{
    const std::uint8_t *payload, *exponents;
    int outputs;
    __device__ __forceinline__ ExpertColumns(const DeviceNativeQuantisedMatrixDesc &m, int column)
        : payload(m.payload + static_cast<std::size_t>(column) * 16), exponents(static_cast<const std::uint8_t *>(m.scales) + column), outputs(m.n)
    {
    }
};

/**
 * @brief Products of the tile's rows with 64 columns, of one matrix or of two with 32 columns each; one block.
 * @details Warp w owns columns [8w, 8w + 8). A lane receives rows `lane / 4` and `lane / 4 + 8` of every sixteen and two columns.
 * @param sum Receives this lane's sums by group of sixteen rows, then by half and column.
 */
template <int Inputs, bool Pair>
__device__ __forceinline__ void expertProductTile(const std::int8_t *codes, const float *scales, int live, const ExpertColumns &first, const ExpertColumns &second,
                                                  ExpertTileScratch &scratch, float (&sum)[kExpertTileRows / 16][4])
{
    namespace team = ::llaminar2::cuda::moe::routed_imma_team;
    namespace scale = ::llaminar2::native_quantised_scale;
    constexpr int kBlocks = Inputs / 32, kStage = ExpertStage::kBlocks, kChunks = (kBlocks + kStage - 1) / kStage, kGroups = kExpertTileRows / 16,
                  kSpan = Pair ? kExpertTileColumns / 2 : kExpertTileColumns;
    constexpr int kPerPart = (kBlocks + MoEProjectionNumericalContract::ordered_k_partitions - 1) / MoEProjectionNumericalContract::ordered_k_partitions;
    const int thread = static_cast<int>(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const auto load = [&](int chunk) {
        ExpertStage &stage = scratch.stages[chunk % ExpertTileScratch::kDepth];
        if (chunk < kChunks)
        {
#pragma unroll 1
            for (int i = thread; i < kStage * kExpertTileRows * 2; i += static_cast<int>(kThreads))
            {
                const int b = chunk * kStage + i / (kExpertTileRows * 2), r = i / 2 % kExpertTileRows, half = i % 2, row = scratch.source[r];
                const bool exists = row >= 0 && b < kBlocks;
                team::copyOperand<16>(stage.codes[i / (kExpertTileRows * 2)] + team::swizzled(r, half * 4),
                                      codes + static_cast<std::size_t>(max(row, 0)) * Inputs + (exists ? b * 32 : 0) + half * 16, exists);
            }
            static_assert(kStage * kExpertTileRows == static_cast<int>(kThreads) && kStage * kExpertTileColumns == static_cast<int>(kThreads));
            {
                const int b = chunk * kStage + thread / kExpertTileRows, r = thread % kExpertTileRows, row = scratch.source[r];
                const bool exists = row >= 0 && b < kBlocks;
                team::copyOperand<4>(stage.scales[thread / kExpertTileRows] + r, scales + static_cast<std::size_t>(max(row, 0)) * kBlocks + (exists ? b : 0), exists);
            }
            {
                const int b = chunk * kStage + thread / kExpertTileColumns, c = thread % kExpertTileColumns;
                const bool other = Pair && c >= kSpan;
                const std::size_t at = static_cast<std::size_t>(min(b, kBlocks - 1)) * static_cast<std::size_t>(first.outputs) + static_cast<std::size_t>(c % kSpan);
                team::copyOperand<16>(stage.weights[thread / kExpertTileColumns] + c * 4, (other ? second.payload : first.payload) + at * 16, b < kBlocks);
                if (c % 16 == 0) team::copyOperand<16>(stage.exponents[thread / kExpertTileColumns] + c, (other ? second.exponents : first.exponents) + at, b < kBlocks);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int d = 0; d < ExpertTileScratch::kDepth; ++d) load(d);
    float part[kGroups][4] = {};
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) sum[g][e] = 0;
    const int own = lane / 4, pair = warp * 8 + 2 * (lane % 4);
#pragma unroll 1
    for (int chunk = 0; chunk < kChunks; ++chunk)
    {
        asm volatile("cp.async.wait_group %0;" ::"n"(ExpertTileScratch::kDepth - 1) : "memory");
        __syncthreads();
        const ExpertStage &stage = scratch.stages[chunk % ExpertTileScratch::kDepth];
#pragma unroll 1
        for (int k = 0; k < kStage; ++k)
        {
            const int block = chunk * kStage + k;
            if (block >= kBlocks) break;
            std::uint32_t low, high;
            cuda_native_quantised::nibble_lut_decode_word<kNativeQuantisedMXFP4Codebook>(stage.weights[k][(warp * 8 + lane / 4) * 4 + lane % 4], low, high);
            const float weightScale0 = scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(stage.exponents[k][pair])),
                        weightScale1 = scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(stage.exponents[k][pair + 1]));
            const bool closes = (block + 1) % kPerPart == 0 || block + 1 == kBlocks;
#pragma unroll
            for (int g = 0; g < kGroups; ++g)
            {
                if (g * 16 < live)
                {
                    std::uint32_t x[4];
                    team::readA(x, stage.codes[k] + g * 16 * 8, lane);
                    const float activationScale0 = stage.scales[k][g * 16 + own], activationScale1 = stage.scales[k][g * 16 + own + 8];
                    int dot[4];
                    team::multiply(dot, x, low, high);
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        part[g][e] = moe_accumulate_rn(part[g][e], device_native_quantised_contract::singleScaleBlock(dot[e], e % 2 ? weightScale1 : weightScale0, e / 2 ? activationScale1 : activationScale0));
                        if (closes)
                        {
                            sum[g][e] = moe_accumulate_rn(sum[g][e], part[g][e]);
                            part[g][e] = 0;
                        }
                    }
                }
            }
        }
        __syncthreads();
        load(chunk + ExpertTileScratch::kDepth);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
}

/** @brief The admitted matrices of an expert on this card, from the layer's placement table. */
template <class G> __device__ __forceinline__ const DeviceMoEExpertDescriptorView &residentExpert(const ::llaminar2::cuda::moe::plan_body::AcquiredBank &held, int expert)
{
    const auto &bank = *held.source;
    const auto &e = bank.experts[expert];
    if (e.weight_format != DeviceMoEWeightFormat::NativeQuantised || !bank.local_compute_mask[expert] ||
        !(bank.resident_participant_mask[expert] & runtime_participant_bit(held.participant)) || e.local_slot < 0 || !deviceMoEExpertProjectionReady(e, DeviceMoEProjectionSet::CompleteExpert))
        __trap();
    return e;
}
__device__ __forceinline__ void requireExpertMatrix(const DeviceNativeQuantisedMatrixDesc &m, int outputs, int inputs)
{
    if (m.codebook_id != kNativeQuantisedMXFP4Codebook || m.metadata_layout || m.n != outputs || m.k != inputs ||
        ((reinterpret_cast<std::uintptr_t>(m.payload) | reinterpret_cast<std::uintptr_t>(m.scales)) & 15u))
        __trap();
}

/** @brief Gate, Up, SwiGLU and Q8 activation of 32 adjacent intermediate values for the rows of one tile; one block. */
template <class G>
__device__ __forceinline__ void expertGateUpTile(const PostGridArguments &a, const ::llaminar2::cuda::moe::plan_body::AcquiredBank &held, const ExpertTile &tile, int column,
                                                 ExpertTileScratch &scratch)
{
    const auto &expert = residentExpert<G>(held, tile.expert);
    requireExpertMatrix(expert.gate, G::expertWidth, G::hidden);
    requireExpertMatrix(expert.up, G::expertWidth, G::hidden);
    const int thread = static_cast<int>(threadIdx.x), lane = thread % 32, warp = thread / 32;
    if (thread < kExpertTileRows) scratch.source[thread] = thread < tile.rows ? a.routeOrder[tile.first + thread] / G::routes : -1;
    __syncthreads();
    float sum[kExpertTileRows / 16][4];
    expertProductTile<G::hidden, true>(a.inputCodes, a.inputScales, tile.rows, {expert.gate, column}, {expert.up, column}, scratch, sum);
#pragma unroll
    for (int g = 0; g < kExpertTileRows / 16; ++g)
#pragma unroll
        for (int e = 0; e < 4; ++e) scratch.sums[g * 16 + lane / 4 + e / 2 * 8][warp * 8 + 2 * (lane % 4) + e % 2] = sum[g][e];
    __syncthreads();
    for (int r = warp; r < tile.rows; r += static_cast<int>(kWarps))
        ::llaminar2::cuda::moe::publishExpertDecodeSwiGLUK32(scratch.sums[r][lane], scratch.sums[r][32 + lane],
                                                            atRow(a.activationCodes, tile.first + r, G::expertWidth) + column,
                                                            atRow(a.activationScales, tile.first + r, G::expertWidth / 32) + column / 32, lane, a.routedLimit);
    __syncthreads();
}
/** @brief 64 adjacent outputs for the rows of one tile, not weighted; one block. */
template <class G>
__device__ __forceinline__ void expertDownTile(const PostGridArguments &a, const ::llaminar2::cuda::moe::plan_body::AcquiredBank &held, const ExpertTile &tile, int column,
                                               ExpertTileScratch &scratch)
{
    static_assert(G::hidden % kExpertTileColumns == 0 && G::expertWidth % 32 == 0);
    const auto &expert = residentExpert<G>(held, tile.expert);
    requireExpertMatrix(expert.down, G::hidden, G::expertWidth);
    const int thread = static_cast<int>(threadIdx.x), lane = thread % 32, warp = thread / 32;
    if (thread < kExpertTileRows) scratch.source[thread] = thread < tile.rows ? tile.first + thread : -1;
    __syncthreads();
    float sum[kExpertTileRows / 16][4];
    expertProductTile<G::expertWidth, false>(a.activationCodes, a.activationScales, tile.rows, {expert.down, column}, {expert.down, column}, scratch, sum);
#pragma unroll
    for (int g = 0; g < kExpertTileRows / 16; ++g)
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
            const int r = g * 16 + lane / 4 + half * 8;
            if (r >= tile.rows) continue;
            float *const output = atRow(a.slots, a.routeOrder[tile.first + r], G::hidden) + column + warp * 8 + 2 * (lane % 4);
            output[0] = sum[g][2 * half];
            output[1] = sum[g][2 * half + 1];
        }
    __syncthreads();
}
} // namespace llaminar2::deepseek41::cuda_grid
