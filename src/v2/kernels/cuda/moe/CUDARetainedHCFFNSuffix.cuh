/**
 * @file CUDARetainedHCFFNSuffix.cuh
 * @brief Device-sized split-K Gate/Up and cooperative Down suffix kernels for all 18 codebooks.
 *
 * Included by CUDARetainedHCFFNSuffixShard0.cu and CUDARetainedHCFFNSuffixShard1.cu so
 * each translation unit stays compact, compiles in parallel with zero register spills,
 * and supports arbitrary local routed/shared intermediate widths (320, 640, etc.) and
 * every NativeQuantised codebook including dynamic ExpandedInt8Min / IQ4XSSourceScale promotion.
 */
#pragma once

#include "CUDAMoENativeQuantisedDecodeHelpers.cuh"

namespace llaminar2::cuda::moe::retained_suffix_detail
{
    constexpr int kRetainedRouteCounts = 2;
    constexpr uint8_t kRetainedSuffixDynamicCodebook = 0xFFu;

    /** @brief Exact device-wide clock for optional suffix profiling. */
    __device__ __forceinline__ std::uint64_t suffixRouteClock()
    {
        std::uint64_t tick;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick));
        return tick;
    }

    /** @brief General all-19-codebook single-matrix K32 helper (inlined ONLY in 0xFFu dynamic entry -> STACK:0). */
    static __device__ __forceinline__ float retainedSuffixSingleMatrixGeneral(
        const DeviceNativeQuantisedMatrixDesc& desc,
        int column,
        const int8_t* codes,
        const float* scales,
        int n,
        int b_start,
        int b_end)
    {
        return native_quantised_dot_desc_range_dynamic<NativeMoEDotOrder::VerifierWideGrid>(
            desc, column, codes, scales, n, desc.k, b_start, b_end);
    }

#if CUDART_VERSION >= 12080
    /**
     * @brief Get the allocation target for the selected exact Gate/Up suffix.
     * @tparam GateCodebook Physical routed codebook of this entry.
     * @details Codebooks 4 and 24 and the dynamic and 12 entries use two CTAs on
     * every target. SM80 and SM89 cannot keep the exact IQ2_XXS suffix in 64
     * registers either; preserve the physical kernel and let native occupancy
     * size its launch.
     */
    template<uint8_t GateCodebook>
    inline constexpr int kSuffixGateUpTargetCTAs =
        GateCodebook == kRetainedSuffixDynamicCodebook || GateCodebook == 12u ||
        GateCodebook == 4u || GateCodebook == 24u
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 890)
        || GateCodebook == native_formats::IQ2_XXS.codebook_id
#endif
        ? 2 : 3;

    /**
     * @brief High-occupancy 10-warp split-Gate/Up + single-barrier double-buffered SwiGLU Q8 kernel.
     *
     * Each CTA owns 2 canonical partitions x 5 K32 blocks = 10 warps (320 threads). Within each
     * warp, lanes 0..15 evaluate Gate and lanes 16..31 evaluate Up for the same 16 contiguous
     * output columns (100% L1-broadcast activation reuse, 16 guaranteed-live tasks per 32-column
     * SwiGLU packet -> 160 guaranteed-live CTAs = 2x SM occupancy with zero idle CTAs when
     * local_count == 0, and half the per-thread register pressure). Double-buffered shared partials
     * cut synchronization from 3 barriers/task to 1 barrier/task so warps 1..9 overlap the next
     * task's GDDR6X weight loads with warp 0's split-K publication and SwiGLU quantization.
     * Preserves exact ascending VerifierWideGrid `__fadd_rn` order across all 19 codebooks.
     */
    template<uint8_t GateCodebook>
    __global__ __launch_bounds__(
        llaminar2::cuda::moe::retained_suffix_gate_up_threads,
        kSuffixGateUpTargetCTAs<GateCodebook>)
    void retainedQFNM1SuffixGateUp(const __grid_constant__ RetainedM1HCFFN args)
    {
        using namespace llaminar2::cuda::moe;
        constexpr bool kDynamic = (GateCodebook == kRetainedSuffixDynamicCodebook);
        constexpr auto Q8Codebook = native_formats::Q8_0.codebook_id;
        constexpr auto Q6Codebook = native_formats::Q6_K.codebook_id;
        constexpr auto IQ4XS = llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook;
        constexpr bool is_iq4_family =
            !kDynamic &&
            (GateCodebook == native_formats::IQ4_NL.codebook_id ||
             GateCodebook == IQ4XS);
        constexpr int partitions = llaminar2::CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
        constexpr int packets = kQFNDecodeGateUpPackets;
        static_assert(packets == 5, "10-warp SuffixGateUp maps 2 partitions x 5 K32 blocks");
        constexpr auto order = NativeMoEDotOrder::VerifierWideGrid;

        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned part_in_cta = warp >= 5u ? 1u : 0u;
        const unsigned k_in_part = warp - part_in_cta * 5u;
        const bool is_up = lane >= 16u;
        const unsigned half_lane = lane & 15u;
        const unsigned routed_width = static_cast<unsigned>(args.routed_width);
        const unsigned routed_packets = routed_width / 32u;
        const unsigned shared_width = static_cast<unsigned>(args.shared.gate.n);
        const unsigned shared_packets = shared_width / 32u;
        const unsigned local_count = static_cast<unsigned>(args.route_order[0]);
        const unsigned total_routed_packets = local_count * routed_packets;
        const unsigned total_packets = total_routed_packets + shared_packets;

        const bool resident_loop = args.suffix_resident_loop != 0u;
        // Dynamically coarsen split-K when local_count provides enough half-packets to fill the
        // grid: cuts barriers, __threadfence(), and suffix_done atomics 2x-4x while issuing 2-4
        // consecutive K-partition pairs per warp in scalar registers (zero local-memory traffic)
        // with zero idle CTAs even when local_count == 0.
        unsigned pairs_per_task = 1u;
        if (resident_loop)
        {
            if (total_packets * 4u >= gridDim.x)
                pairs_per_task = 4u;      // 2 K-splits x 2 col-halves = 4 subtasks/packet
            else if (total_packets * 8u >= gridDim.x)
                pairs_per_task = 2u;      // 4 K-splits x 2 col-halves = 8 subtasks/packet
        }
        const unsigned k_splits_dyn = retained_suffix_gate_up_k_splits / pairs_per_task;
        const unsigned subtasks_per_packet = k_splits_dyn * 2u;
        const unsigned total_tasks = resident_loop
            ? total_packets * subtasks_per_packet
            : 1u;
        const unsigned task_begin = resident_loop ? blockIdx.x : 0u;
        const unsigned task_stride = resident_loop ? gridDim.x : 1u;

        // [2][8 partitions (up to 4 pairs)][5 K-blocks][32 lanes] = 10,240 B SMEM (fits 3-4 CTAs/SM).
        __shared__ float blk_gu[2][8][packets][32];

        if (args.profile_ns && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            args.profile_ns[7] = suffixRouteClock();

        unsigned buf = 0u;
        for (unsigned task = task_begin; task < total_tasks; task += task_stride, buf ^= 1u)
        {
            const unsigned sub_task = resident_loop ? (task & (subtasks_per_packet - 1u)) : blockIdx.x;
            const unsigned split_group = sub_task >> 1;
            const unsigned col_half = sub_task & 1u;
            const unsigned packet_id = resident_loop ? (task / subtasks_per_packet) : blockIdx.y;

            const bool is_shared = packet_id >= total_routed_packets;
            const unsigned expert_idx = is_shared ? local_count : (packet_id / routed_packets);
            const unsigned pkt = is_shared ? (packet_id - total_routed_packets) : (packet_id % routed_packets);
            const int column = static_cast<int>(pkt * 32u + col_half * 16u + half_lane);
            const int width = static_cast<int>(is_shared ? shared_width : routed_width);

            const auto& desc = is_shared
                ? (is_up ? args.shared.up : args.shared.gate)
                : (is_up ? args.selected[expert_idx].up : args.selected[expert_idx].gate);

            const unsigned split_begin = split_group * pairs_per_task;
            const unsigned out_col = (is_up ? 32u : 0u) + col_half * 16u + half_lane;

            auto eval_k_block = [&](int k_packet) __attribute__((always_inline)) -> float {
                if constexpr (kDynamic)
                {
                    return retainedSuffixSingleMatrixGeneral(
                        desc, column, args.hidden_codes, args.hidden_scales, width, k_packet, k_packet + 1);
                }
                else if (is_shared)
                {
                    if (desc.codebook_id == Q8Codebook)
                        return native_quantised_dot_admitted_range<Q8Codebook, order, 0, 1>(
                            desc, column, args.hidden_codes, args.hidden_scales, width, k_packet, k_packet + 1);
                    return native_quantised_dot_admitted_range<Q6Codebook, order, 0, 1>(
                        desc, column, args.hidden_codes, args.hidden_scales, width, k_packet, k_packet + 1);
                }
                else if constexpr (is_iq4_family)
                {
                    if (desc.codebook_id == GateCodebook)
                        return native_quantised_dot_admitted_range<GateCodebook, order, 0, 1>(
                            desc, column, args.hidden_codes, args.hidden_scales, width, k_packet, k_packet + 1);
                    constexpr uint8_t OtherIQ4 = (GateCodebook == IQ4XS)
                        ? native_formats::IQ4_NL.codebook_id : IQ4XS;
                    return native_quantised_dot_admitted_range<OtherIQ4, order, 0, 1>(
                        desc, column, args.hidden_codes, args.hidden_scales, width, k_packet, k_packet + 1);
                }
                else
                {
                    return native_quantised_dot_admitted_range<GateCodebook, order, 0, 1>(
                        desc, column, args.hidden_codes, args.hidden_scales, width, k_packet, k_packet + 1);
                }
            };

            // Evaluate all pairs_per_task K-blocks directly into double-buffered SMEM (zero
            // local-memory arrays -> STL+LDL=0) and collapse all pairs behind ONE __syncthreads().
            const unsigned base_k = (split_begin * 2u + part_in_cta) * packets + k_in_part;
            const unsigned num_parts = pairs_per_task * 2u;
#pragma unroll 1
            for (unsigned pair_i = 0u; pair_i < pairs_per_task; ++pair_i)
            {
                const float val = eval_k_block(static_cast<int>(base_k + pair_i * (2u * packets)));
                blk_gu[buf][pair_i * 2u + part_in_cta][k_in_part][lane] = val;
            }
            __syncthreads();

            if (warp == 0u)
            {
                const unsigned part_base = split_begin * 2u;
#pragma unroll 1
                for (unsigned p_cta = 0u; p_cta < num_parts; ++p_cta)
                {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < packets; ++k)
                        sum = __fadd_rn(sum, blk_gu[buf][p_cta][k][lane]);
                    const unsigned out_part = part_base + p_cta;
                    const std::size_t base = (static_cast<std::size_t>(packet_id) * partitions + out_part) * 64u;
                    args.suffix_partials[base + out_col] = sum;
                }
                __threadfence();
                unsigned completed = (lane == 0u) ? atomicAdd(args.suffix_done + packet_id, 1u) : 0u;
                completed = __shfl_sync(0xffffffffu, completed, 0);
                if (completed == subtasks_per_packet - 1u)
                {
                    float sum_gate = 0.0f, sum_up = 0.0f;
                    const float* packet_partials = args.suffix_partials + static_cast<std::size_t>(packet_id) * partitions * 64u;
#pragma unroll
                    for (int k = 0; k < partitions; ++k)
                    {
                        sum_gate = __fadd_rn(sum_gate, __ldcg(packet_partials + static_cast<std::size_t>(k) * 64u + lane));
                        sum_up = __fadd_rn(sum_up, __ldcg(packet_partials + static_cast<std::size_t>(k) * 64u + 32u + lane));
                    }
                    int8_t* dst_codes = is_shared ? args.shared_workspace.down_codes
                        : args.routed_workspace.down_codes + static_cast<std::size_t>(expert_idx) * routed_width;
                    float* dst_scales = is_shared ? args.shared_workspace.down_scales
                        : args.routed_workspace.down_scales + static_cast<std::size_t>(expert_idx) * routed_packets;
                    publish_decode_swiglu_q8(sum_gate, sum_up, dst_codes + pkt * 32u, dst_scales + pkt, static_cast<int>(lane));
                    if (args.profile_ns && lane == 0)
                        atomicMax(reinterpret_cast<unsigned long long*>(args.profile_ns + 8),
                            static_cast<unsigned long long>(suffixRouteClock()));
                }
            }
        }
    }

    /**
     * @brief High-occupancy 16-column cooperative Down + remote-slot zeroing for arbitrary widths.
     *
     * Grid is `(hidden / 16, 1)` in resident-loop mode with `160` threads = `10` half-warps x `16`
     * contiguous columns. Double-buffered `block_vals[2]` cuts per-expert barriers from 2 to 1 so
     * half-warps 1..9 overlap the next expert's GDDR6X loads with half-warp 0's fold and store.
     * Uses VerifierWideGrid fast sm_86 decoders across all 19 codebooks (N = hidden % 32 == 0).
     */
    template<uint8_t DownCodebook>
    __global__ __launch_bounds__(
        llaminar2::cuda::moe::retained_suffix_down_threads,
        DownCodebook == kRetainedSuffixDynamicCodebook ? 2 : 4)
    void retainedQFNM1SuffixDown(const __grid_constant__ RetainedM1HCFFN args)
    {
        using namespace llaminar2::cuda::moe;
        constexpr bool kDynamic = (DownCodebook == kRetainedSuffixDynamicCodebook);
        constexpr auto Q8Codebook = native_formats::Q8_0.codebook_id;
        constexpr auto Q6Codebook = native_formats::Q6_K.codebook_id;
        constexpr auto IQ4XS = llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook;
        constexpr bool is_iq4_family =
            !kDynamic &&
            (DownCodebook == native_formats::IQ4_NL.codebook_id ||
             DownCodebook == IQ4XS);
        constexpr int hidden = kQFNDecodeGateUpK;
        constexpr int kPartitions = llaminar2::CUDAMoEBatchInvariantPolicy::down_k_partitions;
        constexpr auto order = NativeMoEDotOrder::VerifierWideGrid;

        const unsigned half_warp = threadIdx.x >> 4; // 0..9
        const unsigned half_lane = threadIdx.x & 15u; // 0..15
        if (args.profile_ns && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
            args.profile_ns[9] = suffixRouteClock();
        const int column = static_cast<int>(blockIdx.x * 16u + half_lane);
        const int local_count = args.route_order[0];
        const bool resident_loop = args.suffix_resident_loop != 0u;
        const int expert_begin = resident_loop ? 0 : static_cast<int>(blockIdx.y);
        const int expert_end = resident_loop ? (local_count + 1) : (expert_begin + 1);

        // [2 double-buf][2 batched routed experts][16 partitions][16 cols] = 4,096 B SMEM.
        __shared__ float block_vals[2][2][kPartitions][16];
        unsigned buf = 0u;
        auto eval_routed_expert = [&](int e_idx, unsigned slot_in_buf) __attribute__((always_inline)) {
            const int width = args.routed_width;
            const int blocks = width / 32;
            const int blocks_per_part = (blocks + kPartitions - 1) / kPartitions;
            const int active_parts = (blocks + blocks_per_part - 1) / blocks_per_part;
            const auto* codes = args.routed_workspace.down_codes + static_cast<std::size_t>(e_idx) * width;
            const auto* scales = args.routed_workspace.down_scales + static_cast<std::size_t>(e_idx) * blocks;
            const auto& down_desc = args.selected[e_idx].down;
            if constexpr (kDynamic)
            {
#pragma unroll 1
                for (int p = static_cast<int>(half_warp); p < active_parts; p += 10)
                {
                    const int b_start = p * blocks_per_part;
                    const int b_end = min(blocks, b_start + blocks_per_part);
                    block_vals[buf][slot_in_buf][p][half_lane] = retainedSuffixSingleMatrixGeneral(
                        down_desc, column, codes, scales, hidden, b_start, b_end);
                }
            }
            else if constexpr (is_iq4_family)
            {
                const bool matches_primary = down_desc.codebook_id == DownCodebook;
                constexpr uint8_t OtherIQ4 = (DownCodebook == IQ4XS)
                    ? native_formats::IQ4_NL.codebook_id : IQ4XS;
                for (int p = static_cast<int>(half_warp); p < active_parts; p += 10)
                {
                    const int b_start = p * blocks_per_part;
                    const int b_end = min(blocks, b_start + blocks_per_part);
                    block_vals[buf][slot_in_buf][p][half_lane] = matches_primary
                        ? native_quantised_dot_admitted_range<DownCodebook, order, 0, 1>(
                              down_desc, column, codes, scales, hidden, b_start, b_end)
                        : native_quantised_dot_admitted_range<OtherIQ4, order, 0, 1>(
                              down_desc, column, codes, scales, hidden, b_start, b_end);
                }
            }
            else
            {
                for (int p = static_cast<int>(half_warp); p < active_parts; p += 10)
                {
                    const int b_start = p * blocks_per_part;
                    const int b_end = min(blocks, b_start + blocks_per_part);
                    block_vals[buf][slot_in_buf][p][half_lane] = native_quantised_dot_admitted_range<DownCodebook,
                        order, 0, 1>(down_desc, column, codes, scales, hidden, b_start, b_end);
                }
            }
        };

        auto publish_routed_expert = [&](int e_idx, unsigned slot_in_buf) __attribute__((always_inline)) {
            const int blocks = args.routed_width / 32;
            const int blocks_per_part = (blocks + kPartitions - 1) / kPartitions;
            const int active_parts = (blocks + blocks_per_part - 1) / blocks_per_part;
            float contribution = 0.0f;
            for (int p = 0; p < active_parts; ++p)
                contribution = moe_accumulate_rn(contribution, block_vals[buf][slot_in_buf][p][half_lane]);
            const bool direct_k32 =
                args.router.local_policy == llaminar2::RoutedExpertRowExecutionPolicy::IntermediateShardLocal &&
                blocks == 10;
            if (!direct_k32 && active_parts < kPartitions)
                contribution = moe_accumulate_rn(contribution, 0.0f);
            const int slot = args.route_order[kRetainedRouteCounts + e_idx];
            const bool weight_routes = args.route_publication == RetainedM1RoutePublication::Preweighted;
            const auto* runtime = reinterpret_cast<const DeviceMoELayerRuntimeView*>(args.router.runtime);
            args.routed_contributions[slot * hidden + column] = weight_routes
                ? moe_weight_route_rn(runtime->topk_weights[slot], contribution) : contribution;
        };

        int expert_idx = expert_begin;
        while (expert_idx < expert_end)
        {
            const bool is_shared = expert_idx == local_count;
            if (is_shared)
            {
                const int width = args.shared.down.k;
                const int blocks = width / 32;
                const int blocks_per_part = (blocks + kPartitions - 1) / kPartitions;
                const int active_parts = (blocks + blocks_per_part - 1) / blocks_per_part;
                if constexpr (kDynamic)
                {
#pragma unroll 1
                    for (int p = static_cast<int>(half_warp); p < active_parts; p += 10)
                    {
                        const int b_start = p * blocks_per_part;
                        const int b_end = min(blocks, b_start + blocks_per_part);
                        block_vals[buf][0][p][half_lane] = retainedSuffixSingleMatrixGeneral(
                            args.shared.down, column, args.shared_workspace.down_codes,
                            args.shared_workspace.down_scales, hidden, b_start, b_end);
                    }
                }
                else
                {
                    const bool shared_q8 = args.shared.down.codebook_id == Q8Codebook;
                    for (int p = static_cast<int>(half_warp); p < active_parts; p += 10)
                    {
                        const int b_start = p * blocks_per_part;
                        const int b_end = min(blocks, b_start + blocks_per_part);
                        block_vals[buf][0][p][half_lane] = shared_q8
                            ? native_quantised_dot_admitted_range<Q8Codebook, order, 0, 1>(args.shared.down, column,
                                  args.shared_workspace.down_codes, args.shared_workspace.down_scales, hidden, b_start, b_end)
                            : native_quantised_dot_admitted_range<Q6Codebook, order, 0, 1>(args.shared.down, column,
                                  args.shared_workspace.down_codes, args.shared_workspace.down_scales, hidden, b_start, b_end);
                    }
                }
                __syncthreads();

                const int remote_count = args.router.top_k - local_count;
                for (int r = static_cast<int>(half_warp); r < remote_count; r += 10)
                {
                    const int slot = args.route_order[kRetainedRouteCounts + local_count + r];
                    args.routed_contributions[slot * hidden + column] = 0.0f;
                }
                if (half_warp == 0u)
                {
                    float raw = 0.0f;
                    for (int p = 0; p < active_parts; ++p)
                        raw = moe_accumulate_rn(raw, block_vals[buf][0][p][half_lane]);
                    if (active_parts < kPartitions)
                        raw = moe_accumulate_rn(raw, 0.0f);
                    const bool gate_shared = args.shared_publication == RetainedM1SharedPublication::GatedComplete;
                    const float shared_factor = gate_shared ? *args.shared_gate_factor : 1.0f;
                    args.shared_contribution[column] = gate_shared
                        ? llaminar2::device_fp32_contract::multiply(shared_factor, raw) : raw;
                }
                ++expert_idx;
                buf ^= 1u;
                continue;
            }

            // Batch 2 routed experts behind 1 barrier to double per-warp GDDR6X MLP and halve
            // __syncthreads() traffic while half-warps 0 and 1 publish both slots concurrently.
            const bool has_second = (expert_idx + 1 < expert_end) && (expert_idx + 1 < local_count);
            eval_routed_expert(expert_idx, 0u);
            if (has_second)
                eval_routed_expert(expert_idx + 1, 1u);
            __syncthreads();

            if (half_warp == 0u)
                publish_routed_expert(expert_idx, 0u);
            else if (has_second && half_warp == 1u)
                publish_routed_expert(expert_idx + 1, 1u);

            expert_idx += has_second ? 2 : 1;
            buf ^= 1u;
        }
        if (args.profile_ns && threadIdx.x == 0u)
            atomicMax(reinterpret_cast<unsigned long long*>(args.profile_ns + 10),
                static_cast<unsigned long long>(suffixRouteClock()));
    }
#endif
} // namespace llaminar2::cuda::moe::retained_suffix_detail
