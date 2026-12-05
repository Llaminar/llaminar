/**
 * @file ROCmResidentPackedExpertDecode.cuh
 * @brief Participant-local M1 Gate/Up and Down roles for a resident HIP expert program.
 *
 * The decoder reads the same admitted original descriptors as standalone
 * ROCm MoE. Each tile processes one live local or shared expert and one
 * output-column stripe. The caller owns materialized K32 input and output
 * slots and orders the roles with its own grid barriers. These leaves never
 * submit kernels or select work from the capacity of an arena.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/rocm/gemm/ROCmRetainedKpartProjection.cuh"
#include "kernels/rocm/gemm/ROCmResidentGroupedExpertTiles.cuh"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace llaminar2::rocm::moe
{
    /** @brief The resident HIP M1 tile has eight independent K-partition warps. */
    inline constexpr unsigned kResidentExpertDecodeThreads = 256u;
    /** @brief Each warp traverses the same live 32-column interval for its own K partition. */
    inline constexpr unsigned kResidentExpertDecodeColumns = 32u;
    /** @brief Exchange exact completed expert values or preweighted original top-k contributions. */
    enum class ResidentExpertDecodeDownPublication : std::uint8_t
    {
        UnweightedShared,
        PreweightedRoute,
        PreweightedTile,
    };
    /** @brief Table-wide original M1 partition count used by the ordinary decode path. */
    inline constexpr int kResidentExpertDecodePartitions = 64;

    /** @brief CTA-owned operands and one ascending window of the existing ordered K partitions. */
    struct ResidentExpertDecodeScratch
    {
        const std::int8_t *inputCodes;
        const float *inputScales;
        union Output
        {
            struct Pack { std::int8_t *codes; float *scales; } swiglu;
            struct Restore { float *values; ResidentExpertDecodeDownPublication kind; } down;
        } output;
        int column;
        float scalar; ///< Original one-role operand clamp or route coefficient.
        // POD table handles (no NSDMI): this scratch rides inside a resident grid union.
        const std::uint32_t *iq3s;
        const std::uint32_t *iq3xxs;
        const std::uint64_t *iq2s;
        const std::uint64_t *iq2xs;
        const std::uint64_t *iq2xxs;
        const std::uint64_t *iq1s;
        float first[kResidentExpertDecodeThreads / 32u][kResidentExpertDecodeColumns];
        float second[kResidentExpertDecodeThreads / 32u][kResidentExpertDecodeColumns];

        [[nodiscard]] __device__ ::llaminar2::rocm_q8_residual::NativeDecoder decoder() const
        { return ::llaminar2::rocm_q8_residual::NativeDecoder(
              ::llaminar2::NativeEmbeddingIQTables{iq3s, iq3xxs, iq2s, iq2xs, iq2xxs, iq1s}); }
    };

    /** @brief One original split-K partial with no reassociation across partitions. */
    __device__ __forceinline__ float residentDecodePartial(const DeviceNativeQuantisedMatrixDesc &weight,
        const std::int8_t *codes, const float *scales, int column, int part, int parts,
        ::llaminar2::rocm_q8_residual::NativeDecoder decoder)
    {
        const int blocks = weight.k / 32;
        const int width = (blocks + parts - 1) / parts;
        const int first = part * width;
        const int last = first + width < blocks ? first + width : blocks;
        if (first >= last) return 0.0f; // Original empty partition identity.
        float value = 0.0f;
        for (int b = first; b < last; ++b)
            value = __fadd_rn(value, retained_projection::retainedNativeQuantisedBlockDynamic(
                weight, static_cast<unsigned>(b), static_cast<unsigned>(column),
                reinterpret_cast<const std::int8_t *>(codes) + static_cast<std::size_t>(b) * 32u, scales[b], decoder));
        return value;
    }

    /** @brief Consume only the current tile's ready partitions in ascending stream order. */
    __device__ __forceinline__ float appendDecodePartitions(float sum,
        const float (&partial)[kResidentExpertDecodeThreads / 32u][kResidentExpertDecodeColumns],
        unsigned lane, int count)
    {
        for (int p = 0; p < count; ++p) sum = __fadd_rn(sum, partial[p][lane]);
        return sum;
    }

    /** @brief Original descriptor geometry contract (mirror of the shared dynamic check). */
    __device__ __forceinline__ bool residentDecodeShapeOk(const DeviceNativeQuantisedMatrixDesc &w, int n, int k)
    {
        if (!w.valid() || !w.source_identity_present || n <= 0 || k <= 0 || k % 32 || w.n != n || w.k != k)
            return false;
        return w.blocks_per_row == static_cast<unsigned>(k / 32);
    }

    /** @brief Validate original immutable operand and one complete useful output stripe. */
    __device__ __forceinline__ void requireResidentExpertDecodeTile(
        const DeviceNativeQuantisedMatrixDesc &weight, const std::int8_t *codes, const float *scales, int firstColumn)
    {
        if (blockDim.x != kResidentExpertDecodeThreads || blockDim.y != 1u || blockDim.z != 1u ||
            !codes || !scales || reinterpret_cast<std::uintptr_t>(codes) % 16u ||
            firstColumn < 0 || firstColumn >= weight.n || firstColumn % kResidentExpertDecodeColumns ||
            weight.n % kResidentExpertDecodeColumns || weight.k <= 0 || weight.k % 32 ||
            !residentDecodeShapeOk(weight, weight.n, weight.k))
            __builtin_trap();
    }

    /** @brief Execute the original clamp-aware SwiGLU Q8 stripe for one M1 gate/up pair. */
    __device__ __forceinline__ void executeResidentExpertDecodeGateUpTile(
        const DeviceNativeQuantisedMatrixDesc &gate, const DeviceNativeQuantisedMatrixDesc &up,
        ResidentExpertDecodeScratch &scratch)
    {
        const auto *const inputCodes = scratch.inputCodes;
        const auto *const inputScales = scratch.inputScales;
        const auto firstColumn = scratch.column;
        const auto operandLimit = scratch.scalar;
        const auto [outputCodes, outputScales] = scratch.output.swiglu;
        requireResidentExpertDecodeTile(gate, inputCodes, inputScales, firstColumn);
        const auto iq4 = [](std::uint8_t codebook) {
            return codebook == 4u || codebook == kNativeQuantisedIQ4XSSourceScaleCodebook;
        };
        if (!residentDecodeShapeOk(up, gate.n, gate.k) ||
            (gate.codebook_id != up.codebook_id && !(iq4(gate.codebook_id) && iq4(up.codebook_id))) ||
            !outputCodes || reinterpret_cast<std::uintptr_t>(outputCodes) % 16u || !outputScales ||
            !::std::isfinite(operandLimit) || operandLimit < 0.f)
            __builtin_trap();
        constexpr int parts = kResidentExpertDecodePartitions;
        constexpr int warps = kResidentExpertDecodeThreads / 32u;
        const auto lane = threadIdx.x & 31u;
        const auto warp = static_cast<int>(threadIdx.x >> 5u);
        const int column = firstColumn + static_cast<int>(lane);
        float g = 0.0f, u = 0.0f;
        #pragma unroll 1
        for (int base = 0; base < parts; base += warps)
        {
            if (base + warp < parts)
            {
                scratch.first[warp][lane] = residentDecodePartial(gate, inputCodes, inputScales, column, base + warp, parts,
                    scratch.decoder());
                scratch.second[warp][lane] = residentDecodePartial(up, inputCodes, inputScales, column, base + warp, parts,
                    scratch.decoder());
            }
            __syncthreads();
            if (!warp)
            {
                const int count = parts - base < warps ? parts - base : warps;
                g = appendDecodePartitions(g, scratch.first, lane, count);
                u = appendDecodePartitions(u, scratch.second, lane, count);
            }
            __syncthreads();
        }
        if (!warp)
        {
            float gv = g, uv = u;
            if (operandLimit > 0.0f)
                llaminar2::device_swiglu_contract::clampOperands(gv, uv, operandLimit);
            const float value = llaminar2::device_swiglu_contract::swigluValue(gv, uv);
            publishResidentExpertK32(value, outputCodes + firstColumn, outputScales + firstColumn / 32,
                static_cast<int>(lane));
        }
        __syncthreads();
    }

    /** @brief Execute one complete Down stripe with the original route or shared publication. */
    __device__ __forceinline__ void executeResidentExpertDecodeDownTile(
        const DeviceNativeQuantisedMatrixDesc &down, ResidentExpertDecodeScratch &scratch)
    {
        const auto *const inputCodes = scratch.inputCodes;
        const auto *const inputScales = scratch.inputScales;
        const auto firstColumn = scratch.column;
        const auto routeWeight = scratch.scalar;
        const auto [output, publication] = scratch.output.down;
        requireResidentExpertDecodeTile(down, inputCodes, inputScales, firstColumn);
        if (!output ||
            (publication != ResidentExpertDecodeDownPublication::PreweightedRoute &&
             publication != ResidentExpertDecodeDownPublication::UnweightedShared &&
             publication != ResidentExpertDecodeDownPublication::PreweightedTile))
            __builtin_trap();
        constexpr int parts = kResidentExpertDecodePartitions;
        constexpr int warps = kResidentExpertDecodeThreads / 32u;
        const auto lane = threadIdx.x & 31u;
        const auto warp = static_cast<int>(threadIdx.x >> 5u);
        const int column = firstColumn + static_cast<int>(lane);
        const bool preweighted = publication != ResidentExpertDecodeDownPublication::UnweightedShared;
        float value = 0.0f;
        // In the narrow preweighted case the existing serial entry publishes
        // one ordered K32 sum. The broader and unweighted cases preserve every
        // split-K partial and its original final fold.
        if (preweighted && down.k / 32 <= parts)
        {
            auto decoder = scratch.decoder();
            if (!warp)
                for (int b = 0; b < down.k / 32; ++b)
                    value = __fadd_rn(value, retained_projection::retainedNativeQuantisedBlockDynamic(
                        down, static_cast<unsigned>(b), static_cast<unsigned>(column),
                        reinterpret_cast<const std::int8_t *>(inputCodes) + static_cast<std::size_t>(b) * 32u,
                        inputScales[b], decoder));
        }
        else
        {
            for (int base = 0; base < parts; base += warps)
            {
                if (base + warp < parts)
                    scratch.first[warp][lane] = residentDecodePartial(down, inputCodes, inputScales, column,
                        base + warp, parts, scratch.decoder());
                __syncthreads();
                if (!warp)
                    value = appendDecodePartitions(value, scratch.first, lane, parts - base < warps ? parts - base : warps);
                __syncthreads();
            }
        }
        if (!warp)
            output[publication == ResidentExpertDecodeDownPublication::PreweightedTile ? lane : column] =
                preweighted ? __fmul_rn(routeWeight, value) : value;
        __syncthreads();
    }

    /**
     * @brief Publish the original clamp-aware SwiGLU Q8 packet for one live M1 expert stripe.
     * @param gate, up Original source descriptors acquired in the current placement epoch.
     * @param inputCodes, inputScales Exact K32 hidden row and its original FP32 scales.
     * @param firstColumn Aligned first intermediate column of this live stripe.
     * @param operandLimit Original expert SwiGLU policy (zero if unclamped).
     * @param outputCodes, outputScales Original slot's complete SwiGLU bank; not a compact-tile base.
     * @param scratch CTA-exclusive scratch through the role's final join.
     */
    __device__ __forceinline__ void publishResidentPackedExpertDecodeGateUpTile(
        const DeviceNativeQuantisedMatrixDesc &gate, const DeviceNativeQuantisedMatrixDesc &up,
        const std::int8_t *inputCodes, const float *inputScales, int firstColumn, float operandLimit,
        std::int8_t *outputCodes, float *outputScales, ResidentExpertDecodeScratch &scratch,
        ::llaminar2::NativeEmbeddingIQTables tables = {})
    {
        if (threadIdx.x == 0u)
        {
            scratch.inputCodes = inputCodes;
            scratch.inputScales = inputScales;
            scratch.output.swiglu = {outputCodes, outputScales};
            scratch.column = firstColumn;
            scratch.scalar = operandLimit;
            scratch.iq3s = tables.iq3s;
            scratch.iq3xxs = tables.iq3xxs;
            scratch.iq2s = tables.iq2s;
            scratch.iq2xs = tables.iq2xs;
            scratch.iq2xxs = tables.iq2xxs;
            scratch.iq1s = tables.iq1s;

        }
        __syncthreads();
        executeResidentExpertDecodeGateUpTile(gate, up, scratch);
    }

    /**
     * @brief Materialize one complete live M1 Down stripe in the original slot.
     * @param down Original prepared Down descriptor for this exact expert.
     * @param inputCodes, inputScales SwiGLU packet bank after its grid-wide producer frontier.
     * @param firstColumn Aligned first model column in this live stripe.
     * @param publication Original unweighted shared or preweighted routed publication contract.
     * @param routeWeight Original router product factor (not used by the shared contract).
     * @param output Original FP32 slot base, not shifted by the caller.
     * @param scratch CTA-exclusive storage reused only after all readers join.
     */
    __device__ __forceinline__ void publishResidentPackedExpertDecodeDownTile(
        const DeviceNativeQuantisedMatrixDesc &down, const std::int8_t *inputCodes, const float *inputScales,
        int firstColumn, ResidentExpertDecodeDownPublication publication, float routeWeight,
        float *output, ResidentExpertDecodeScratch &scratch,
        ::llaminar2::NativeEmbeddingIQTables tables = {})
    {
        if (threadIdx.x == 0u)
        {
            scratch.inputCodes = inputCodes;
            scratch.inputScales = inputScales;
            scratch.output.down = {output, publication};
            scratch.column = firstColumn;
            scratch.scalar = routeWeight;
            scratch.iq3s = tables.iq3s;
            scratch.iq3xxs = tables.iq3xxs;
            scratch.iq2s = tables.iq2s;
            scratch.iq2xs = tables.iq2xs;
            scratch.iq2xxs = tables.iq2xxs;
            scratch.iq1s = tables.iq1s;

        }
        __syncthreads();
        executeResidentExpertDecodeDownTile(down, scratch);
    }
} // namespace llaminar2::rocm::moe
