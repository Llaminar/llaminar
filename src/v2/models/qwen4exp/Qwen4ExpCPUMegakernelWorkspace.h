/**
 * @file Qwen4ExpCPUMegakernelWorkspace.h
 * @brief Shared named workspace contract for retained Qwen4Exp CPU megakernels.
 *
 * Retained M=1 CPU megakernel stages (main GDN/QSA/FFN and MTP0 draft) share
 * one rounded-activation scratch bank and one L3-hot routed-FFN scratch slab
 * inside the participant's serial workspace family. Keeping the exact names
 * and byte geometry in one header ensures WorkspaceMemoryEstimator quotes the
 * exact same physical footprint that graph construction requests — including
 * when --no-mtp omits the compact verifier family envelope.
 */
#pragma once

#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "tensors/BlockStructures.h"
#include <algorithm>
#include <cstddef>
#include <string>

namespace llaminar2
{
    inline const std::string kCPUMegakernelRoundedA = "cpu_megakernel_rounded_a";
    inline const std::string kCPUMegakernelFFNRoutedScratch = "cpu_megakernel_ffn_routed_scratch";

    inline constexpr std::size_t alignUp64(std::size_t bytes) noexcept
    {
        return (bytes + 63u) & ~std::size_t{63u};
    }

    /**
     * @brief Shared FFN routed scratch byte offsets inside one 64-byte-aligned
     *        device workspace slab reused across all CPU FFN megakernel layers.
     */
    struct CPUMegakernelFFNRoutedLayout final
    {
        std::size_t gate_offset = 0;
        std::size_t up_offset = 0;
        std::size_t down_offset = 0;
        std::size_t swiglu_q8_offset = 0;
        std::size_t splitk_offset = 0;
        std::size_t total_bytes = 0;

        static CPUMegakernelFFNRoutedLayout compute(
            std::size_t top_k, std::size_t inter, std::size_t d_model) noexcept
        {
            CPUMegakernelFFNRoutedLayout l{};
            std::size_t cur = 0;
            l.gate_offset = cur;
            cur = llaminar2::alignUp64(cur + top_k * inter * sizeof(float));
            l.up_offset = cur;
            cur = llaminar2::alignUp64(cur + top_k * inter * sizeof(float));
            l.down_offset = cur;
            cur = llaminar2::alignUp64(cur + top_k * d_model * sizeof(float));
            l.swiglu_q8_offset = cur;
            // Reserve (top_k + 1) SwiGLU Q8_1 rows so shared_expert can fuse as route `top_k`.
            cur = llaminar2::alignUp64(cur + (top_k + 1u) * ((inter + 31u) / 32u) * sizeof(Q8_1Block));
            l.splitk_offset = cur;
            cur = llaminar2::alignUp64(
                cur + cpu::native_quantised::CPUNativeQuantisedGemmKernel::kStandaloneMoESplitKScratchFloats *
                          sizeof(float));
            l.total_bytes = cur;
            return l;
        }
    };

    /**
     * @brief Exact named workspace requirements of retained Qwen4Exp CPU megakernels.
     * @param max_float_k Largest FP32 activation row width rounded into kCPUMegakernelRoundedA.
     * @param top_k Model top-k routed experts per token.
     * @param expert_intermediate Local/whole routed expert intermediate width.
     * @param d_model Model hidden width.
     * @param has_routed Whether this participant owns any routed expert FFN megakernel.
     */
    inline WorkspaceRequirements qwen4ExpCPUMegakernelWorkspaceRequirements(
        std::size_t max_float_k,
        std::size_t top_k,
        std::size_t expert_intermediate,
        std::size_t d_model,
        bool has_routed)
    {
        WorkspaceRequirements reqs;
        if (max_float_k > 0u)
        {
            reqs.buffers.emplace_back(
                kCPUMegakernelRoundedA, max_float_k * sizeof(float), 64);
        }
        if (has_routed && top_k > 0u && expert_intermediate > 0u && d_model > 0u)
        {
            const auto layout = CPUMegakernelFFNRoutedLayout::compute(top_k, expert_intermediate, d_model);
            reqs.buffers.emplace_back(
                kCPUMegakernelFFNRoutedScratch, layout.total_bytes, 64);
        }
        return reqs;
    }
} // namespace llaminar2
