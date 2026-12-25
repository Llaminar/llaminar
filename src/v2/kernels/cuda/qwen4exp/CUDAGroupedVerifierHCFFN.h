/**
 * @file CUDAGroupedVerifierHCFFN.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA M = 1..16 Grouped Verifier HC+MoE FFN.
 */
#pragma once

#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "backends/DeviceId.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_hc_ffn
{
    using grouped_verifier::kMaxVerifierRows;
    using grouped_verifier::VerifierProjection;
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;
    using retained_prefill_hc_ffn::PrefillHCFFNCodebookShard;
    using retained_prefill_hc_ffn::selectPrefillHCFFNCodebookShard;

    /** @brief Complete immutable M = 1..16 HC+MoE FFN Grouped Verifier invocation. */
    struct GroupedVerifierHCFFNInvocation
    {
        int row_capacity = 16;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        int num_experts = 512;
        int top_k = 10;
        int routed_intermediate = 160;
        int shared_intermediate = 256;
        float hc_eps = 1e-6f;
        float ffn_eps = 1e-6f;
        bool norm_topk_prob = true;
        bool ffn_norm_subtract_one = false;

        bool has_previous_write = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *hc_norm_gain = nullptr;
        float *hc_normalized_out = nullptr;
        PrefillMatrixOperand hc_injection{};
        VerifierProjection hc_injection_quant{};
        float *hc_injection_out = nullptr;
        VerifierProjection hc_down{};
        float *hc_activated_down_out = nullptr;
        DeviceNativeQuantisedMatrixDesc hc_up_weights{};
        PrefillMatrixOperand hc_up_float{}; ///< Non-Absent when hc_up is FP16/BF16/FP32.
        float *hc_read_logits_out = nullptr;
        float *hc_mixed_out = nullptr;
        const float *ffn_norm_gain = nullptr;
        float *ffn_normalized_out = nullptr;

        PrefillMatrixOperand router_weights_alt{};
        float *routing_indices_out = nullptr;
        float *routing_weights_out = nullptr;

        VerifierProjection shared_gate{};
        VerifierProjection shared_up{};
        VerifierProjection shared_down{};
        const float *shared_gate_inp = nullptr;
        float *shared_output = nullptr;

        DeviceMoELayerRuntime *runtime_layer = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_gate_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_up_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_down_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_gate_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_up_descs = nullptr;
        const DeviceMoEFloatingMatrixDesc *direct_floating_down_descs = nullptr;
        DeviceMoEWeightFormat direct_floating_format = DeviceMoEWeightFormat::NativeQuantised;
        const std::uint8_t *direct_local_mask = nullptr;
        std::uint64_t routed_gate_up_codebook_mask = 0;
        std::uint64_t routed_down_codebook_mask = 0;
        bool routed_has_floating = false;
        int routed_gate_up_k_partitions = 16;
        int routed_down_k_partitions = 1;

        float *route_partials = nullptr;
        float *routed_out = nullptr;
        float *combined_out = nullptr;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[18] = {};
    };

    /** @brief Compute exact 64B-aligned overlaid scratch offsets for M=1..16 HC+MoE FFN Verifier. */
    [[nodiscard]] inline std::size_t populateCUDAGroupedVerifierHCFFNScratchOffsets(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        std::size_t (&off)[18]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t E = static_cast<std::size_t>(num_experts);
        const std::size_t K = static_cast<std::size_t>(top_k);
        const std::size_t Fr = static_cast<std::size_t>(routed_intermediate);
        const std::size_t Fs = static_cast<std::size_t>(shared_intermediate);
        const std::size_t MK = M * K;

        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) { off[idx] = cur; cur = alignUp64(cur + bytes); };
        alloc(0,  M * (4u * H) * sizeof(std::int8_t));
        alloc(1,  M * (4u * H / 32u) * sizeof(float));
        alloc(2,  M * R * sizeof(std::int8_t));
        alloc(3,  M * (R / 32u) * sizeof(float));
        alloc(4,  M * R * sizeof(std::int8_t));
        alloc(5,  M * (R / 32u) * sizeof(float));
        alloc(6,  M * H * sizeof(std::int8_t));
        alloc(7,  M * (H / 32u) * sizeof(float));
        alloc(8,  0u);
        alloc(9,  M * sizeof(float));
        alloc(10, M * E * sizeof(float));
        alloc(11, E * sizeof(std::uint32_t));
        alloc(12, (E + 1u) * sizeof(std::uint32_t));
        alloc(13, E * sizeof(std::int32_t));
        alloc(14, (MK + 8u) * sizeof(std::int32_t));
        alloc(15, std::max(M * Fs, MK * Fr) * sizeof(std::int8_t));
        alloc(16, std::max(M * (Fs / 32u), MK * (Fr / 32u)) * sizeof(float));
        alloc(17, std::max(M * Fs, MK * Fr) * 2u * sizeof(float));
        return cur;
    }

    [[nodiscard]] inline std::size_t groupedVerifierHCFFNScratchBytes(
        int row_capacity, int hidden, int low_rank, int num_experts, int top_k,
        int routed_intermediate, int shared_intermediate) noexcept
    {
        std::size_t off[18]{};
        return populateCUDAGroupedVerifierHCFFNScratchOffsets(
            row_capacity, hidden, low_rank, num_experts, top_k, routed_intermediate, shared_intermediate, off);
    }

    struct GroupedVerifierHCFFNAdmission
    {
        GroupedVerifierHCFFNInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        PrefillHCFFNCodebookShard shard = PrefillHCFFNCodebookShard::GeneralCompat;
        bool uses_m1_kernel = false;
    };

    [[nodiscard]] GroupedVerifierHCFFNAdmission prepareCUDAGroupedVerifierHCFFN(
        DeviceId device, GroupedVerifierHCFFNInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDAGroupedVerifierHCFFN(
        const GroupedVerifierHCFFNAdmission &admission, void *stream, std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
