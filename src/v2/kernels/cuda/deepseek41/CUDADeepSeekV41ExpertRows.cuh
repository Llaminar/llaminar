/**
 * @file CUDADeepSeekV41ExpertRows.cuh
 * @brief Routed experts of a chunk: group the rows by expert, then multiply up to 64 rows with one read of an expert's weights.
 *
 * The order is fixed: expert, then row. Integer sets and counters produce it, so it does not depend on the grid. The products are exact
 * integer sums of 32 inputs on the tensor cores; each sum is scaled and added in the order of MoEProjectionNumericalContract. A row
 * therefore has the bytes that it has alone, in decode, and on the CPU.
 */
#pragma once

#include "CUDADeepSeekV41IntegerDot.cuh"
#include "CUDADeepSeekV41Tiles.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/moe/CUDAResidentDecodePlanBody.cuh"
#include "tensors/MXFP4Format.h"

namespace llaminar2::deepseek41::cuda_grid
{
inline constexpr int kExpertTileRows = 64, kExpertTileColumns = 128;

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
 * @name One block of 32 inputs
 * The contract adds `(a * w) * float(dot)`, every operation rounded, where a and w are the scales of the activation and of the weight. An
 * MXFP4 scale w is zero or a power of two. While a * w is a normal finite number, scaling by w commutes with rounding, so
 * `fma(a * float(dot), w, sum)` rounds the same number once and gives the same bits with one operation less.
 * @{ */
/** @return Whether all four exponents name zero or a scale from 2^-102 to 2^95. */
__device__ __forceinline__ bool commutingExponents(std::uint32_t word)
{
    bool all = true;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const unsigned e = word >> 8 * i & 255u;
        all &= e == 0 || e - 26u <= 197u;
    }
    return all;
}
/** @return Whether @p scale is zero or from 2^-24 to 65504, as a Q8 activation scale is. The product with any scale above is then normal, and finite after the dot. */
__device__ __forceinline__ bool commutingScale(float scale)
{
    const std::uint32_t bits = __float_as_uint(scale);
    return bits == 0 || bits - 0x33800000u <= 0x477fe000u - 0x33800000u;
}
template <bool Commutes> __device__ __forceinline__ float addBlock(float sum, float dot, float weightScale, float activationScale)
{
    if constexpr (Commutes) return __fmaf_rn(device_fp32_contract::multiply(activationScale, dot), weightScale, sum);
    else return moe_accumulate_rn(sum, device_fp32_contract::multiply(device_fp32_contract::multiply(activationScale, weightScale), dot));
}
/** @} */

/**
 * @brief Products of the tile's rows with 128 columns, of one matrix or of two with 64 columns each; one block.
 * @details Warp w owns columns [16w, 16w + 16). Of every sixteen rows and eight columns a lane receives rows `lane / 4` and
 * `lane / 4 + 8` and two columns.
 * @param sum Receives this lane's sums by group of sixteen rows, eight columns, and half and column.
 */
inline constexpr int kExpertRowGroups = kExpertTileRows / 16, kExpertColumnGroups = kExpertTileColumns / static_cast<int>(kWarps) / 8;
using ExpertSums = float[kExpertRowGroups][kExpertColumnGroups][4];
template <int Inputs, bool Pair>
__device__ __forceinline__ void expertProductTile(const std::int8_t *codes, const float *scales, int live, int liveColumns, const ExpertColumns &first, const ExpertColumns &second,
                                                  ExpertTileScratch &scratch, ExpertSums &sum)
{
    namespace team = ::llaminar2::cuda::moe::routed_imma_team;
    namespace scale = ::llaminar2::native_quantised_scale;
    constexpr int kBlocks = Inputs / 32, kStage = ExpertStage::kBlocks, kChunks = (kBlocks + kStage - 1) / kStage, kSpan = Pair ? kExpertTileColumns / 2 : kExpertTileColumns;
    constexpr int kPerPart = (kBlocks + MoEProjectionNumericalContract::ordered_k_partitions - 1) / MoEProjectionNumericalContract::ordered_k_partitions;
    const int thread = static_cast<int>(freshThread()), lane = thread % 32, warp = thread / 32;
    const auto load = [&](int chunk) {
        if (chunk >= kChunks) return;
        ExpertStage &stage = scratch.stages[chunk % ExpertTileScratch::kDepth];
#pragma unroll 1
        for (int i = thread; i < kStage * kExpertTileRows * 2; i += static_cast<int>(kThreads))
        {
            const int k = i / (kExpertTileRows * 2), b = chunk * kStage + k, r = i / 2 % kExpertTileRows, half = i % 2, row = scratch.source[r];
            const bool exists = row >= 0 && b < kBlocks;
            copySixteen(stage.codes[k] + team::swizzled(r, half * 4), codes + (exists ? static_cast<std::size_t>(row) * Inputs + b * 32 + half * 16 : 0), exists);
        }
        static_assert(kStage * kExpertTileRows == static_cast<int>(kThreads));
        {
            const int k = thread / kExpertTileRows, b = chunk * kStage + k, r = thread % kExpertTileRows, row = scratch.source[r];
            const bool exists = row >= 0 && b < kBlocks;
            team::copyOperand<4>(stage.scales[k] + r, scales + (exists ? static_cast<std::size_t>(row) * kBlocks + b : 0), exists);
        }
#pragma unroll 1
        for (int i = thread; i < kStage * kExpertTileColumns; i += static_cast<int>(kThreads))
        {
            const int k = i / kExpertTileColumns, b = chunk * kStage + k, c = i % kExpertTileColumns;
            const bool exists = b < kBlocks && c % kSpan < liveColumns;
            const bool other = Pair && c >= kSpan;
            const std::size_t at = exists ? static_cast<std::size_t>(b) * static_cast<std::size_t>(first.outputs) + static_cast<std::size_t>(c % kSpan) : 0;
            copySixteen(stage.weights[k] + c * 4, (other ? second.payload : first.payload) + at * 16, exists);
            if (c % 16 == 0) copySixteen(stage.exponents[k] + c, (other ? second.exponents : first.exponents) + at, exists);
        }
    };
    load(0);
    load(1);
    ExpertSums part = {};
#pragma unroll
    for (int g = 0; g < kExpertRowGroups; ++g)
#pragma unroll
        for (int j = 0; j < kExpertColumnGroups; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) sum[g][j][e] = 0;
    const int own = lane / 4, pair = 2 * (lane % 4);
#pragma unroll 1
    for (int chunk = 0; chunk < kChunks; ++chunk)
    {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        load(chunk + 1 < kChunks ? chunk + 1 : kChunks);
        const ExpertStage &stage = scratch.stages[chunk % ExpertTileScratch::kDepth];
        // This warp's exponents and all activation scales of the stage.
        const bool commutes = [&] {
            static_assert(kStage * kExpertTileColumns / static_cast<int>(kWarps) == 2 * 32 && kStage * kExpertTileRows == 8 * 32);
            bool all = lane >= 16 || commutingExponents(reinterpret_cast<const std::uint32_t *>(stage.exponents[lane / 4] + warp * (kExpertTileColumns / static_cast<int>(kWarps)))[lane % 4]);
#pragma unroll
            for (int i = 0; i < 8; ++i) all &= commutingScale((&stage.scales[0][0])[8 * lane + i]);
            return static_cast<bool>(__all_sync(kFullWarp, all));
        }();
        const auto compute = [&]<bool Commutes>() {
#pragma unroll 1
            for (int k = 0; k < kStage; ++k)
            {
                const int block = chunk * kStage + k;
                if (block >= kBlocks) break;
                std::uint32_t low[kExpertColumnGroups], high[kExpertColumnGroups];
                float weightScale[kExpertColumnGroups][2];
#pragma unroll
                for (int j = 0; j < kExpertColumnGroups; ++j)
                {
                    const int column = (warp * kExpertColumnGroups + j) * 8;
                    cuda_native_quantised::nibble_lut_decode_word<kNativeQuantisedMXFP4Codebook>(stage.weights[k][(column + own) * 4 + lane % 4], low[j], high[j]);
                    weightScale[j][0] = scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(stage.exponents[k][column + pair]));
                    weightScale[j][1] = scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(stage.exponents[k][column + pair + 1]));
                }
#pragma unroll
                for (int g = 0; g < kExpertRowGroups; ++g)
                    if (g * 16 < live)
                    {
                        std::uint32_t x[4];
                        team::readA(x, stage.codes[k] + g * 16 * 8, lane);
                        const float activationScale0 = stage.scales[k][g * 16 + own], activationScale1 = stage.scales[k][g * 16 + own + 8];
#pragma unroll
                        for (int j = 0; j < kExpertColumnGroups; ++j)
                        {
                            std::int32_t dot[4];
                            multiplyBiased(dot, x, low[j], high[j]);
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                part[g][j][e] = addBlock<Commutes>(part[g][j][e], unbiased(dot[e]), weightScale[j][e % 2], e / 2 ? activationScale1 : activationScale0);
                        }
                    }
                if ((block + 1) % kPerPart == 0 || block + 1 == kBlocks)
#pragma unroll
                    for (int g = 0; g < kExpertRowGroups; ++g)
#pragma unroll
                        for (int j = 0; j < kExpertColumnGroups; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                            {
                                sum[g][j][e] = moe_accumulate_rn(sum[g][j][e], part[g][j][e]);
                                part[g][j][e] = 0;
                            }
            }
        };
        if (commutes) compute.template operator()<true>();
        else compute.template operator()<false>();
    }
    __syncthreads();
}

/** @brief The admitted matrices of an expert on this card, from the layer's placement table. */
template <class G> __device__ __forceinline__ const DeviceMoEExpertDescriptorView &residentExpert(const ::llaminar2::cuda::moe::plan_body::AcquiredBank &held, int expert)
{
    const auto &bank = *held.source;
    const auto &e = bank.experts[expert];
    if (e.weight_format != DeviceMoEWeightFormat::NativeQuantised || !bank.local_compute_mask[expert] ||
        !(bank.resident_participant_mask[expert] & runtime_participant_bit(held.participant)) || e.local_slot < 0 ||
        !deviceMoEExpertProjectionReady(e, DeviceMoEProjectionSet::CompleteExpert))
        __trap();
    return e;
}
__device__ __forceinline__ void requireExpertMatrix(const DeviceNativeQuantisedMatrixDesc &m, int outputs, int inputs)
{
    if (m.codebook_id != kNativeQuantisedMXFP4Codebook || m.metadata_layout || m.n != outputs || m.k != inputs ||
        ((reinterpret_cast<std::uintptr_t>(m.payload) | reinterpret_cast<std::uintptr_t>(m.scales)) & 15u))
        __trap();
}

/** @brief Intermediate values and outputs of one tile: Gate and Up share its columns. */
inline constexpr int kGateColumns = kExpertTileColumns / 2, kDownColumns = kExpertTileColumns;
/** @brief Gate, Up, SwiGLU and Q8 activation of 64 adjacent intermediate values for the rows of one tile; one block. */
template <class G>
__device__ __forceinline__ void expertGateUpTile(const PostGridArguments &a, const ::llaminar2::cuda::moe::plan_body::AcquiredBank &held, const ExpertTile &tile, int column,
                                                 ExpertTileScratch &scratch)
{
    static_assert(G::expertWidth % 32 == 0);
    const auto &expert = residentExpert<G>(held, tile.expert);
    requireExpertMatrix(expert.gate, G::expertWidth, G::hidden);
    requireExpertMatrix(expert.up, G::expertWidth, G::hidden);
    const int thread = static_cast<int>(freshThread()), lane = thread % 32, warp = thread / 32, columns = min(kGateColumns, G::expertWidth - column);
    if (thread < kExpertTileRows) scratch.source[thread] = thread < tile.rows ? a.routeOrder[tile.first + thread] / G::routes : -1;
    __syncthreads();
    ExpertSums sum;
    expertProductTile<G::hidden, true>(a.inputCodes, a.inputScales, tile.rows, columns, {expert.gate, column}, {expert.up, column}, scratch, sum);
#pragma unroll
    for (int g = 0; g < kExpertRowGroups; ++g)
#pragma unroll
        for (int j = 0; j < kExpertColumnGroups; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) scratch.sums[g * 16 + lane / 4 + e / 2 * 8][(warp * kExpertColumnGroups + j) * 8 + 2 * (lane % 4) + e % 2] = sum[g][j][e];
    __syncthreads();
    const int packets = columns / 32;
#pragma unroll 1
    for (int item = warp; item < tile.rows * packets; item += static_cast<int>(kWarps))
    {
        const int r = item / packets, first = item % packets * 32;
        ::llaminar2::cuda::moe::publishExpertDecodeSwiGLUK32(scratch.sums[r][first + lane], scratch.sums[r][kGateColumns + first + lane],
                                                            atRow(a.activationCodes, tile.first + r, G::expertWidth) + column + first,
                                                            atRow(a.activationScales, tile.first + r, G::expertWidth / 32) + (column + first) / 32, lane, a.routedLimit);
    }
    __syncthreads();
}
/** @brief 128 adjacent outputs for the rows of one tile, each multiplied by the weight of its route; one block. */
template <class G>
__device__ __forceinline__ void expertDownTile(const PostGridArguments &a, const ::llaminar2::cuda::moe::plan_body::AcquiredBank &held, const ExpertTile &tile, int column,
                                               ExpertTileScratch &scratch)
{
    static_assert(G::hidden % 16 == 0);
    const auto &expert = residentExpert<G>(held, tile.expert);
    requireExpertMatrix(expert.down, G::hidden, G::expertWidth);
    const int thread = static_cast<int>(freshThread()), lane = thread % 32, warp = thread / 32, columns = min(kDownColumns, G::hidden - column);
    if (thread < kExpertTileRows) scratch.source[thread] = thread < tile.rows ? tile.first + thread : -1;
    __syncthreads();
    ExpertSums sum;
    expertProductTile<G::expertWidth, false>(a.activationCodes, a.activationScales, tile.rows, columns, {expert.down, column}, {expert.down, column}, scratch, sum);
#pragma unroll
    for (int g = 0; g < kExpertRowGroups; ++g)
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
            const int r = g * 16 + lane / 4 + half * 8;
            if (r >= tile.rows) continue;
            const int route = a.routeOrder[tile.first + r];
            float *const output = atRow(a.slots, route, G::hidden) + column;
            const float weight = a.routeWeights[route];
#pragma unroll
            for (int j = 0; j < kExpertColumnGroups; ++j)
            {
                const int c = (warp * kExpertColumnGroups + j) * 8 + 2 * (lane % 4);
                if (c < columns) *reinterpret_cast<float2 *>(output + c) = {moe_weight_route_rn(weight, sum[g][j][2 * half]), moe_weight_route_rn(weight, sum[g][j][2 * half + 1])};
            }
        }
    __syncthreads();
}
} // namespace llaminar2::deepseek41::cuda_grid
