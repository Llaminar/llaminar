/**
 * @file CUDADeepSeekV41TensorTiles.cuh
 * @brief Products of FP32 rows with BF16 operands on the tensor cores.
 *
 * An FP32 value is split into three BF16 pieces whose sum is the value, so no activation is rounded. The arithmetic of one output is fixed:
 *   part(s)  = the inputs [64 s, 64 s + 64), sixteen at a time in ascending order; each sixteen adds the products of the smallest
 *              piece, then of the middle one, then of the largest one to one FP32 accumulator that starts at zero;
 *   output   = ((part(0) + part(1)) + part(2)) + ...
 * An output does not depend on the rows and columns beside it. Two tiles compute it: a wide one that shares the operands among many rows,
 * and a deep one that spreads the parts of a single row over a block. Decode and prefill therefore give the same bytes.
 */
#pragma once

#include "CUDADeepSeekV41Common.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
inline constexpr int kStageInputs = 64, kPieces = 3, kUnit = 8; ///< A unit is eight BF16 values, what one ldmatrix lane reads.
inline constexpr int kWideOutputs = 128;                        ///< Outputs of a wide tile, sixteen per warp.

/** @brief BF16 pieces of a value, largest first: a value has 24 significant bits, and every rounding leaves at least eight fewer. */
struct ThreePieces
{
    std::uint16_t v[kPieces];
    __device__ __forceinline__ explicit ThreePieces(float x)
    {
#pragma unroll
        for (int p = 0; p < kPieces; ++p)
        {
            v[p] = v4qat::encodeBF16(x);
            x = __fsub_rn(x, v4qat::decodeBF16(v[p]));
        }
    }
};
/** @brief Place of a unit in its row. Eight rows of one ldmatrix then use different memory banks. */
__device__ __forceinline__ int swizzledUnit(int row, int unit) { return unit ^ (row & 7); }

/** @name Tensor core instructions
 * @{ */
/** @brief Fragment of sixteen rows by sixteen inputs. @p rows points to the first row, whose units are swizzled. */
__device__ __forceinline__ void readRows(std::uint32_t (&a)[4], const std::uint16_t *rows, int stride, int step, int lane)
{
    const int row = lane & 15, unit = 2 * step + (lane >> 4);
    const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(rows + row * stride + swizzledUnit(row, unit) * kUnit));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
}
/** @brief Fragment of sixteen inputs by eight outputs, stored by output. */
__device__ __forceinline__ void readOutputs(std::uint32_t (&b)[2], const std::uint16_t *outputs, int stride, int first, int step, int lane)
{
    const int output = first + (lane & 7), unit = 2 * step + (lane >> 3 & 1);
    const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(outputs + output * stride + swizzledUnit(output, unit) * kUnit));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(address));
}
/** @brief The same fragment of operands that are stored by input. */
__device__ __forceinline__ void readInputs(std::uint32_t (&b)[2], const std::uint16_t *inputs, int stride, int firstOutput, int step, int lane)
{
    const int input = 16 * step + (lane & 15);
    const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(inputs + input * stride + swizzledUnit(input, firstOutput / kUnit) * kUnit));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(address));
}
__device__ __forceinline__ void multiplyAdd(float (&c)[4], const std::uint32_t (&a)[4], const std::uint32_t (&b)[2])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
/** @} */

/** @name Wide tile
 * @{ */
/** @brief How the second operand lies in shared memory. */
enum class OperandOrder : std::uint8_t { ByOutput, ByInput };
/** @brief Shared memory of a wide tile. The operands of the next 64 inputs arrive while the block computes the current ones. */
template <int Rows> struct alignas(16) WideScratch
{
    float arriving[Rows][kStageInputs];
    std::uint16_t rows[kPieces][Rows][kStageInputs];
    std::uint16_t operand[2][kWideOutputs * kStageInputs]; ///< [outputs, inputs] or [inputs, outputs], each unit at its swizzled place.
};
/** @brief Start a copy of sixteen bytes to shared memory, or of zeros. */
__device__ __forceinline__ void copySixteen(void *target, const void *source, bool exists)
{
    const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(target));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(source), "r"(exists ? 16 : 0) : "memory");
}
/**
 * @brief Products of up to @p Rows rows with up to 128 outputs; one block.
 * @param rowAt `rowAt(row)` is the address of a row of @p inputs FP32 values, aligned to sixteen bytes; whole vectors are read.
 * @param loadOperand `loadOperand(stage, target)` stores this thread's share of a stage's second operand, or starts its copies.
 * @param store `store(row, output, value)`.
 */
template <int Rows, OperandOrder Order, class RowAt, class LoadOperand, class Store>
__device__ __forceinline__ void wideTensorTile(int inputs, int liveRows, int liveOutputs, WideScratch<Rows> &scratch, RowAt rowAt, LoadOperand loadOperand, Store store)
{
    static_assert(Rows % 16 == 0 && (Rows * kStageInputs / 4) % static_cast<int>(kThreads) == 0);
    constexpr int kGroups = Rows / 16, kColumns = kWideOutputs / static_cast<int>(kWarps) / 8, kLoads = Rows * kStageInputs / 4 / static_cast<int>(kThreads),
                  kOperandStride = Order == OperandOrder::ByOutput ? kStageInputs : kWideOutputs;
    const int thread = static_cast<int>(freshThread()), lane = thread & 31, warp = thread >> 5, stages = (inputs + kStageInputs - 1) / kStageInputs;
    const auto load = [&](int s) {
        if (s < stages)
        {
#pragma unroll 1
            for (int i = 0; i < kLoads; ++i)
            {
                const int item = i * static_cast<int>(kThreads) + thread, row = item / (kStageInputs / 4), k = item % (kStageInputs / 4) * 4;
                const bool exists = row < liveRows && s * kStageInputs + k < inputs;
                copySixteen(scratch.arriving[row] + k, rowAt(exists ? row : 0) + (exists ? s * kStageInputs + k : 0), exists);
            }
            loadOperand(s, scratch.operand[s % 2]);
        }
    };
    // Split the rows that have arrived. Values behind the last input may be anything but must count as zero.
    const auto split = [&](int s) {
#pragma unroll 1
        for (int i = 0; i < kLoads; ++i)
        {
            const int item = i * static_cast<int>(kThreads) + thread, row = item / (kStageInputs / 4), k = item % (kStageInputs / 4) * 4, left = inputs - s * kStageInputs - k;
            const float4 x = *reinterpret_cast<const float4 *>(scratch.arriving[row] + k);
            const ThreePieces p0(left > 0 ? x.x : 0.0f), p1(left > 1 ? x.y : 0.0f), p2(left > 2 ? x.z : 0.0f), p3(left > 3 ? x.w : 0.0f);
            const int at = swizzledUnit(row, k / kUnit) * kUnit + k % kUnit;
#pragma unroll
            for (int p = 0; p < kPieces; ++p)
                *reinterpret_cast<uint2 *>(scratch.rows[p][row] + at) = {p0.v[p] | static_cast<unsigned>(p1.v[p]) << 16, p2.v[p] | static_cast<unsigned>(p3.v[p]) << 16};
        }
    };
    __syncthreads();
    load(0);
    float total[kGroups][kColumns][4] = {};
#pragma unroll 1
    for (int s = 0; s < stages; ++s)
    {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        split(s);
        __syncthreads();
        load(s + 1);
        const std::uint16_t *const operand = scratch.operand[s % 2];
        float part[kGroups][kColumns][4] = {};
        const int steps = min(kStageInputs / 16, (inputs - s * kStageInputs + 15) / 16);
#pragma unroll 1
        for (int step = 0; step < steps; ++step)
        {
            std::uint32_t b[kColumns][2];
#pragma unroll
            for (int j = 0; j < kColumns; ++j)
                if constexpr (Order == OperandOrder::ByOutput) readOutputs(b[j], operand, kOperandStride, (warp * kColumns + j) * 8, step, lane);
                else readInputs(b[j], operand, kOperandStride, (warp * kColumns + j) * 8, step, lane);
#pragma unroll
            for (int g = 0; g < kGroups; ++g)
                if (g * 16 < liveRows)
#pragma unroll
                    for (int p = kPieces - 1; p >= 0; --p)
                    {
                        std::uint32_t a[4];
                        readRows(a, scratch.rows[p][g * 16], kStageInputs, step, lane);
#pragma unroll
                        for (int j = 0; j < kColumns; ++j) multiplyAdd(part[g][j], a, b[j]);
                    }
        }
#pragma unroll
        for (int g = 0; g < kGroups; ++g)
#pragma unroll
            for (int j = 0; j < kColumns; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) total[g][j][e] = __fadd_rn(total[g][j][e], part[g][j][e]);
    }
#pragma unroll
    for (int g = 0; g < kGroups; ++g)
#pragma unroll
        for (int j = 0; j < kColumns; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int row = g * 16 + lane / 4 + e / 2 * 8, output = (warp * kColumns + j) * 8 + lane % 4 * 2 + e % 2;
                if (row < liveRows && output < liveOutputs) store(row, output, total[g][j][e]);
            }
    __syncthreads();
}
/** @brief Start this thread's copies of 64 inputs of @p live BF16 rows with @p inputs values each. */
__device__ __forceinline__ void copyWeights(const std::uint16_t *weights, int inputs, int live, int stage, std::uint16_t *target)
{
    constexpr int kItems = kWideOutputs * kStageInputs / kUnit;
#pragma unroll
    for (int i = 0; i < kItems / static_cast<int>(kThreads); ++i)
    {
        const int item = i * static_cast<int>(kThreads) + static_cast<int>(freshThread()), output = item / (kStageInputs / kUnit), unit = item % (kStageInputs / kUnit),
                  k = stage * kStageInputs + unit * kUnit;
        const bool exists = output < live && k < inputs;
        copySixteen(target + output * kStageInputs + swizzledUnit(output, unit) * kUnit,
                    weights + (exists ? static_cast<std::size_t>(output) * static_cast<std::size_t>(inputs) + static_cast<std::size_t>(k) : 0), exists);
    }
}
/** @} */

/** @name Deep tiles
 * For a decode step. Every warp computes whole parts by itself, so a tile waits for memory once or twice instead of once per part.
 * @{ */
inline constexpr int kDeepStages = 128; ///< Parts of the longest row: 8,192 inputs of the released output projection.
struct alignas(16) DeepScratch
{
    struct alignas(16) Warp
    {
        std::uint16_t row[kPieces][kStageInputs];
        std::uint16_t weights[2][8 * kStageInputs];
    } warp[kWarps];
    float parts[kDeepStages][8];
};
/** @brief Eight outputs of one row; warp w computes the parts w, w + 8, ... @p store takes `(output, value)`. */
template <class Store>
__device__ __forceinline__ void deepTensorTile(const float *row, const std::uint16_t *weights, int inputs, int liveOutputs, DeepScratch &scratch, Store store)
{
    const int thread = static_cast<int>(freshThread()), lane = thread & 31, warp = thread >> 5, stages = (inputs + kStageInputs - 1) / kStageInputs;
    if (stages > kDeepStages) __trap();
    auto &own = scratch.warp[warp];
    // The weights of the next part are on their way while this one is computed.
    const auto fetch = [&](int s) {
        if (s >= stages) return;
#pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int output = 4 * i + lane / 8, from = s * kStageInputs + lane % 8 * kUnit;
            const bool exists = output < liveOutputs && from < inputs;
            copySixteen(own.weights[s / static_cast<int>(kWarps) % 2] + output * kStageInputs + swizzledUnit(output, lane % 8) * kUnit,
                        weights + (exists ? static_cast<std::size_t>(output) * static_cast<std::size_t>(inputs) + static_cast<std::size_t>(from) : 0), exists);
        }
    };
    __syncthreads();
    fetch(warp);
#pragma unroll 1
    for (int s = warp; s < stages; s += static_cast<int>(kWarps))
    {
        const int k = s * kStageInputs + 2 * lane;
        const float2 values = k < inputs ? *reinterpret_cast<const float2 *>(row + k) : make_float2(0, 0);
        const ThreePieces x(values.x), y(values.y);
#pragma unroll
        for (int p = 0; p < kPieces; ++p) *reinterpret_cast<std::uint32_t *>(own.row[p] + 2 * lane) = x.v[p] | static_cast<unsigned>(y.v[p]) << 16;
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncwarp();
        fetch(s + static_cast<int>(kWarps));
        const std::uint16_t *const arrived = own.weights[s / static_cast<int>(kWarps) % 2];
        float part[4] = {};
        const int steps = min(kStageInputs / 16, (inputs - s * kStageInputs + 15) / 16);
#pragma unroll 1
        for (int step = 0; step < steps; ++step)
        {
            std::uint32_t b[2];
            readOutputs(b, arrived, kStageInputs, 0, step, lane);
#pragma unroll
            for (int p = kPieces - 1; p >= 0; --p)
            {
                // Only row 0 of the sixteen exists; the lanes that hold the others have zeros.
                std::uint32_t a[4] = {};
                if (lane < 4)
                {
                    const auto *pairs = reinterpret_cast<const std::uint32_t *>(own.row[p] + 16 * step);
                    a[0] = pairs[lane];
                    a[2] = pairs[4 + lane];
                }
                multiplyAdd(part, a, b);
            }
        }
        if (lane < 4)
        {
            scratch.parts[s][2 * lane] = part[0];
            scratch.parts[s][2 * lane + 1] = part[1];
        }
        __syncwarp();
    }
    __syncthreads();
    if (thread < liveOutputs)
    {
        float total = 0;
#pragma unroll 1
        for (int s = 0; s < stages; ++s) total = __fadd_rn(total, scratch.parts[s][thread]);
        store(thread, total);
    }
    __syncthreads();
}

struct alignas(16) DeepHeadScratch
{
    static constexpr int kStages = 16;
    struct alignas(16) Warp
    {
        std::uint16_t rows[kPieces][16][kStageInputs];
        std::uint16_t operand[kStageInputs * 8]; ///< [8 outputs, inputs] or [inputs, 8 outputs].
    } warp[kWarps];
    float parts[kStages][16][8];
};
/**
 * @brief Sixteen rows with eight outputs; warp w computes the parts w and w + 8. The arguments are those of wideTensorTile.
 * @param loadUnit `loadUnit(stage, line, unit, target)` stores one unit; a line is one of the eight outputs or one of the 64 inputs of the part.
 */
template <OperandOrder Order, class RowAt, class LoadUnit, class Store>
__device__ __forceinline__ void deepHeadTile(int inputs, int liveOutputs, DeepHeadScratch &scratch, RowAt rowAt, LoadUnit loadUnit, Store store)
{
    const int thread = static_cast<int>(freshThread()), lane = thread & 31, warp = thread >> 5, stages = (inputs + kStageInputs - 1) / kStageInputs;
    if (stages > DeepHeadScratch::kStages) __trap();
    auto &own = scratch.warp[warp];
    __syncthreads();
#pragma unroll 1
    for (int s = warp; s < stages; s += static_cast<int>(kWarps))
    {
#pragma unroll 1
        for (int item = lane; item < 16 * kStageInputs / 4; item += 32)
        {
            const int row = item / (kStageInputs / 4), k = item % (kStageInputs / 4) * 4, from = s * kStageInputs + k, left = inputs - from;
            const float4 x = left > 0 ? *reinterpret_cast<const float4 *>(rowAt(row) + from) : make_float4(0, 0, 0, 0);
            const ThreePieces p0(x.x), p1(left > 1 ? x.y : 0.0f), p2(left > 2 ? x.z : 0.0f), p3(left > 3 ? x.w : 0.0f);
            const int at = swizzledUnit(row, k / kUnit) * kUnit + k % kUnit;
#pragma unroll
            for (int p = 0; p < kPieces; ++p)
                *reinterpret_cast<uint2 *>(own.rows[p][row] + at) = {p0.v[p] | static_cast<unsigned>(p1.v[p]) << 16, p2.v[p] | static_cast<unsigned>(p3.v[p]) << 16};
        }
#pragma unroll 1
        for (int item = lane; item < kStageInputs; item += 32)
            if constexpr (Order == OperandOrder::ByOutput) loadUnit(s, item / 8, item % 8, own.operand + item / 8 * kStageInputs + swizzledUnit(item / 8, item % 8) * kUnit);
            else loadUnit(s, item, 0, own.operand + item * kUnit);
        __syncwarp();
        float part[4] = {};
        const int steps = min(kStageInputs / 16, (inputs - s * kStageInputs + 15) / 16);
#pragma unroll 1
        for (int step = 0; step < steps; ++step)
        {
            std::uint32_t b[2];
            if constexpr (Order == OperandOrder::ByOutput) readOutputs(b, own.operand, kStageInputs, 0, step, lane);
            else
            {
                const auto address = static_cast<std::uint32_t>(__cvta_generic_to_shared(own.operand + (16 * step + (lane & 15)) * kUnit));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(address));
            }
#pragma unroll
            for (int p = kPieces - 1; p >= 0; --p)
            {
                std::uint32_t a[4];
                readRows(a, own.rows[p][0], kStageInputs, step, lane);
                multiplyAdd(part, a, b);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) scratch.parts[s][lane / 4 + e / 2 * 8][lane % 4 * 2 + e % 2] = part[e];
        __syncwarp();
    }
    __syncthreads();
    if (thread < 16 * 8 && thread % 8 < liveOutputs)
    {
        float total = 0;
#pragma unroll 1
        for (int s = 0; s < stages; ++s) total = __fadd_rn(total, scratch.parts[s][thread / 8][thread % 8]);
        store(thread / 8, thread % 8, total);
    }
    __syncthreads();
}
/** @} */
} // namespace llaminar2::deepseek41::cuda_grid
