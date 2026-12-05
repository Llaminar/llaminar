/**
 * @file ROCmDeepSeekV4FloatingPrefillExperts.cuh
 * @brief Participant-local floating whole-expert prefill inside the resident post grid (HIP).
 *
 * The acquired original owner supplies a compact stable grouping and typed
 * FP32/FP16/BF16 weights. Warps evaluate the exact grouped floating arithmetic
 * without a top-k activation copy. The two waves share the original FP32
 * SwiGLU and compact Down banks; both are bounded by the device publication.
 */
#pragma once

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/rocm/moe/ROCmOriginalFloatingExpertDot.cuh"
#include <hip/hip_cooperative_groups.h>

namespace llaminar2::deepseek4::rocm::post_attention
{
    /** @brief The original typed grouped-slot and projection operands for one physical floating family. */
    struct NativeFloatingPrefillExperts
    {
        const int *counts, *offsets, *slots;
        const float *ids, *weights, *hidden;
        const DeviceMoEFloatingMatrixDesc *gate, *up, *down;
        float *swiglu, *output;
        DeviceMoEWeightFormat format;
        int experts, topK, width, intermediate;
        float operandLimit;
    };

    /** @return The original expert owning a live grouped slot; malformed grouping traps before operand reads. */
    __device__ __forceinline__ int floatingPrefillGroupedExpert(const NativeFloatingPrefillExperts &a,
        int grouped, unsigned liveRows, int &row)
    {
        const int slot = a.slots[grouped];
        if (slot < 0 || static_cast<unsigned>(slot) >= liveRows * static_cast<unsigned>(a.topK)) __builtin_trap();
        row = slot / a.topK;
        const auto id = a.ids[slot];
        if (!(id >= 0.f && id < static_cast<float>(a.experts))) __builtin_trap();
        const int expert = static_cast<int>(id);
        if (static_cast<float>(expert) != id || grouped < a.offsets[expert] ||
            grouped - a.offsets[expert] >= a.counts[expert]) __builtin_trap();
        return expert;
    }

    /**
     * @brief Evaluate only published local grouped slots, preserving original FP32 SwiGLU and Down folds.
     * @param a Original runtime grouping and prepared physical floating operands.
     * @param rows The exact positive token prefix approved by the parent.
     * @param grid Same cooperative group that published the original owner grouping.
     * @pre The group-plan publication, including descriptor slots, is joined for all participants.
     */
    __device__ __forceinline__ void publishNativeFloatingPrefillExperts(const NativeFloatingPrefillExperts &a,
        unsigned rows, cooperative_groups::grid_group grid)
    {
        namespace warp = device_moe_floating_warp;
        using ::llaminar2::rocm::moe::original_floating::projectWarp;
        const int offset = a.offsets[a.experts - 1], count = a.counts[a.experts - 1];
        const auto maximum = static_cast<unsigned>(a.topK) * rows;
        if (offset < 0 || count < 0 || static_cast<unsigned>(offset) > maximum ||
            static_cast<unsigned>(count) > maximum - static_cast<unsigned>(offset)) __builtin_trap();
        const auto live = static_cast<std::size_t>(offset + count);
        if (!live) return;

        const auto worker = blockIdx.x * warp::columns_per_block + threadIdx.x / warp::width;
        const auto stride = gridDim.x * warp::columns_per_block;
        const bool owner = threadIdx.x % warp::width == 0u;
        for (std::size_t item = worker; item < live * a.intermediate; item += stride)
        {
            const int slot = static_cast<int>(item / a.intermediate);
            const int col = static_cast<int>(item % a.intermediate);
            int row;
            const auto expert = floatingPrefillGroupedExpert(a, slot, rows, row);
            const auto gate = a.gate[expert], up = a.up[expert];
            if (gate.n != a.intermediate || up.n != a.intermediate || gate.k != a.width || up.k != a.width) __builtin_trap();
            const auto *const input = a.hidden + static_cast<std::size_t>(row) * a.width;
            const auto v = projectWarp<true>(gate, up, col, a.format, [&](int k) { return input[k]; });
            if (owner)
                a.swiglu[item] = device_swiglu_contract::swigluValue(v.first, v.second, a.operandLimit);
        }
        grid.sync(); // The complete clamped FP32 activation row is the original Down operand.
        for (std::size_t item = worker; item < live * a.width; item += stride)
        {
            const int slot = static_cast<int>(item / a.width);
            const int col = static_cast<int>(item % a.width);
            int row;
            const auto down = a.down[floatingPrefillGroupedExpert(a, slot, rows, row)];
            if (down.n != a.width || down.k != a.intermediate) __builtin_trap();
            const auto *const input = a.swiglu + static_cast<std::size_t>(slot) * a.intermediate;
            const auto v = projectWarp<false>(down, {}, col, a.format, [&](int k) { return input[k]; }).first;
            if (owner)
            {
                const auto term = device_fp32_contract::multiply(a.weights[slot], v);
                // Canonical single-route scalar (even when it stays compact);
                // the later row fold sums these in original router order.
                a.output[item] = device_fp32_contract::add(0.0f, term);
            }
        }
        grid.sync();
    }
}
