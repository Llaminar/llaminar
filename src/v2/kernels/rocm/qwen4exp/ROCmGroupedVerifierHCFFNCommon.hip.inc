/**
 * @file ROCmGroupedVerifierHCFFNCommon.hip.inc
 * @brief Shared kernel template body for ROCm Grouped MTP Verifier Post-Attention HC+FFN+MoE shards.
 *
 * Implements exact 0-ULP serial-M1 grouped verification across 1..16 rows with:
 *   - Phases 1-3: Exact HC prefix (ResidualWrite + BranchRMSNorm + Injection + HC_Down + TwoTermQ8 HC_Up + ResidualRead)
 *   - Phase 4a: Exact 0-ULP FP16/FP32/BF16 MoE router logits (with multi-row L1 weight reuse) + SharedGateDot
 *   - Phase 4b: Exact 0-ULP `router_native::selectProbabilities` Top-K + live placement-bank local check
 *   - Phase 4c: Compact unique active-expert directory in LDS (reusing MoE expert weights across hitting rows!)
 *   - Phase 5: Compact multi-row Routed Gate/Up + Shared Gate/Up -> SwiGLU + SingleQ8 (zero intermediate FP32 round-trip)
 *   - Phase 6: Compact multi-row Routed Down (with exact route weighting) + Shared Down
 *   - Phase 7: Deterministic ascending RouteFold + SharedGateAdd + zero-tail clear for inactive rows
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedDecodeEquivalentMath.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"
#include "kernels/rocm/moe/ROCmOriginalRouterPhase.hip.inc"
#include "kernels/rocm/moe/ROCmSharedExpertGateAddBody.cuh"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    using namespace grouped_verifier;
    using native_runtime_abi::DeviceMoELayerRuntimeView;
    using native_runtime_abi::DeviceMoEPlacementBankView;
    using native_runtime_abi::kDeviceMoEMaxExperts;
    using native_runtime_abi::kDeviceMoEMaxTopK;

    /** @brief Overlaid scratch bank pointers bound once at kernel entry. */
    struct VerifierHCFFNScratch
    {
        VerifierHCScratch hc;
        float *router_logits;             ///< [M_cap, E]
        float *shared_gate_vals;          ///< [M_cap]
        std::int32_t *slot_expert_id;     ///< [M_cap * top_k]
        float *slot_weight;               ///< [M_cap * top_k]
        std::uint8_t *slot_is_local;      ///< [M_cap * top_k]
        std::uint32_t *num_active_experts;///< [1]
        std::int32_t *active_expert_ids;  ///< [M_cap * top_k]
        std::int32_t *active_slot_counts; ///< [M_cap * top_k]
        std::int16_t *active_slots;       ///< [M_cap * top_k, M_cap]
        std::int8_t *routed_q8;           ///< [M_cap * top_k, Fr]
        float2 *routed_meta;              ///< [M_cap * top_k, Fr / 32]
        std::int8_t *shared_q8;           ///< [M_cap, Fs]
        float2 *shared_meta;              ///< [M_cap, Fs / 32]
        float *shared_raw;                ///< [M_cap, H]
    };

    __host__ __device__ __forceinline__ std::size_t computeHCFFNScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate) noexcept
    {
        const std::size_t m = static_cast<std::size_t>(row_capacity > 0 ? row_capacity : 1);
        const std::size_t h = static_cast<std::size_t>(hidden > 0 ? hidden : 64);
        const std::size_t e = static_cast<std::size_t>(num_experts > 0 ? num_experts : 1);
        const std::size_t tk = static_cast<std::size_t>(top_k > 0 ? top_k : 1);
        const std::size_t slots = m * tk;
        const std::size_t fr = static_cast<std::size_t>(routed_intermediate > 0 ? routed_intermediate : 32);
        const std::size_t fs = static_cast<std::size_t>(shared_intermediate > 0 ? shared_intermediate : 32);

        std::size_t off = hcPrefixScratchBytes(row_capacity, hidden, low_rank);
        off += align64(m * e * sizeof(float));
        off += align64(m * sizeof(float));
        off += align64(slots * sizeof(std::int32_t));
        off += align64(slots * sizeof(float));
        off += align64(slots * sizeof(std::uint8_t));
        off += align64(sizeof(std::uint32_t));
        off += align64(slots * sizeof(std::int32_t));
        off += align64(slots * sizeof(std::int32_t));
        off += align64(slots * m * sizeof(std::int16_t));
        off += align64(slots * fr * sizeof(std::int8_t));
        off += align64(slots * (fr / 32u) * sizeof(float2));
        off += align64(m * fs * sizeof(std::int8_t));
        off += align64(m * (fs / 32u) * sizeof(float2));
        off += align64(m * h * sizeof(float));
        return off;
    }

    __device__ __forceinline__ VerifierHCFFNScratch bindHCFFNScratch(
        void *base,
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate) noexcept
    {
        VerifierHCFFNScratch sc{};
        std::size_t off = 0;
        sc.hc = bindHCScratch(base, row_capacity, hidden, low_rank, off);
        auto *raw = static_cast<std::uint8_t *>(base);
        const std::size_t m = static_cast<std::size_t>(row_capacity);
        const std::size_t h = static_cast<std::size_t>(hidden);
        const std::size_t e = static_cast<std::size_t>(num_experts);
        const std::size_t tk = static_cast<std::size_t>(top_k);
        const std::size_t slots = m * tk;
        const std::size_t fr = static_cast<std::size_t>(routed_intermediate);
        const std::size_t fs = static_cast<std::size_t>(shared_intermediate);

        sc.router_logits = reinterpret_cast<float *>(raw + off);
        off += align64(m * e * sizeof(float));
        sc.shared_gate_vals = reinterpret_cast<float *>(raw + off);
        off += align64(m * sizeof(float));
        sc.slot_expert_id = reinterpret_cast<std::int32_t *>(raw + off);
        off += align64(slots * sizeof(std::int32_t));
        sc.slot_weight = reinterpret_cast<float *>(raw + off);
        off += align64(slots * sizeof(float));
        sc.slot_is_local = reinterpret_cast<std::uint8_t *>(raw + off);
        off += align64(slots * sizeof(std::uint8_t));
        sc.num_active_experts = reinterpret_cast<std::uint32_t *>(raw + off);
        off += align64(sizeof(std::uint32_t));
        sc.active_expert_ids = reinterpret_cast<std::int32_t *>(raw + off);
        off += align64(slots * sizeof(std::int32_t));
        sc.active_slot_counts = reinterpret_cast<std::int32_t *>(raw + off);
        off += align64(slots * sizeof(std::int32_t));
        sc.active_slots = reinterpret_cast<std::int16_t *>(raw + off);
        off += align64(slots * m * sizeof(std::int16_t));
        sc.routed_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(slots * fr * sizeof(std::int8_t));
        sc.routed_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(slots * (fr / 32u) * sizeof(float2));
        sc.shared_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(m * fs * sizeof(std::int8_t));
        sc.shared_meta = reinterpret_cast<float2 *>(raw + off);
        off += align64(m * (fs / 32u) * sizeof(float2));
        sc.shared_raw = reinterpret_cast<float *>(raw + off);
        return sc;
    }

    /** @brief Overlaid 8.5 KB LDS union for HC+Router+ActiveGrouping+MoE phases. */
    union VerifierHCFFNShared
    {
        struct
        {
            float fold[2048];      ///< 8 KB exact split-K partition fold / HC scratch.
            float gate_tile[4][32];///< 512 B gate outputs for 4-row parallel SwiGLU+Q8 epilogue.
        } proj;
        router_native::RouterSelectionShared router_sel; ///< 2240 B exact original router selection LDS.
        struct
        {
            std::int16_t expert_to_bucket[kDeviceMoEMaxExperts]; ///< 1 KB active expert lookup.
            std::int32_t bucket_count;
        } group;
        float warp_sums[16];
    };

    /** @brief Exact 0-ULP MoE SwiGLU-Q8 width-32 quantizer using canonical deterministic reciprocal. */
    __device__ __forceinline__ void quantizeBlock32MoEExact(
        float val,
        std::int8_t *dst_q8,
        float2 *dst_meta,
        std::size_t elem_off,
        std::size_t blk_off) noexcept
    {
        float maximum = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = fmaxf(maximum, __shfl_xor(maximum, mask, 32));
        const float scale = rocm::decode_equivalent::q8Scale(maximum);
        const int q = rocm::decode_equivalent::quantizeQ8FromScale(val, scale);
        dst_q8[elem_off] = static_cast<std::int8_t>(q);
        int sum = q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sum += __shfl_xor(sum, mask, 32);
        if ((threadIdx.x & 31u) == 0u)
            dst_meta[blk_off] = make_float2(scale, static_cast<float>(sum));
    }

    /**
     * @brief Exact 0-ULP single 32-column tile projection over `r_count <= 4` indirect input rows.
     *
     * Loads & decodes weight block `(b, col)` ONCE and dots against all `r_count` rows in registers,
     * folds across ascending `0..kb-1` partitions via `rocm_native_quantised_accumulate_rn`, and
     * returns the final exact FP32 value on lanes `p_lane < r_count` (`c_local = tid & 31`).
     */
    template <int FixedCB>
    __device__ __forceinline__ float exactTileIndirectProj4(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int col_base,
        int N,
        int K,
        int r_count,
        const int (&src_rows)[4],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold) noexcept // >= 2048 floats
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int c_local = tid & 31;
        const int p_lane = tid >> 5; // 0..7
        const int col = col_base + c_local;
        const int bpr = K >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;
        const std::uint32_t kind = prefill_universal::codebookContributionKind(
            (FixedCB >= 0) ? FixedCB : static_cast<int>(__builtin_amdgcn_readfirstlane(desc.codebook_id)));

        if (actual_parts <= 16)
        {
            for (int p = p_lane; p < actual_parts; p += 8)
            {
                const int b0 = p * bpp;
                const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int b = b0; b < b1; ++b)
                {
                    const auto blk = decodeVerifierBlock<FixedCB, false, true>(
                        decoder, desc, static_cast<std::uint32_t>(b),
                        static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                    auto readA0 = [&](int r) __attribute__((always_inline)) {
                        const std::size_t off =
                            static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                            static_cast<std::size_t>(b) * 32u;
                        return *reinterpret_cast<const int4 *>(x_q8 + off);
                    };
                    auto readA1 = [&](int r) __attribute__((always_inline)) {
                        const std::size_t off =
                            static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                            static_cast<std::size_t>(b) * 32u + 16u;
                        return *reinterpret_cast<const int4 *>(x_q8 + off);
                    };
                    auto readMeta = [&](int r) __attribute__((always_inline)) {
                        return x_meta[static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) +
                                      static_cast<std::size_t>(b)];
                    };
                    prefill_universal::universalAccumulateRows<4>(
                        acc, r_count, blk, kind, readA0, readA1, readMeta);
                }
                if (actual_parts == 1)
                {
                    for (int r = 0; r < r_count; ++r)
                        lds_fold[r * 32 + c_local] = acc[r];
                }
                else
                {
                    for (int r = 0; r < r_count; ++r)
                        lds_fold[(r * actual_parts + p) * 32 + c_local] = acc[r];
                }
            }
            __syncthreads();
            float out = 0.0f;
            if (p_lane < r_count)
            {
                if (actual_parts == 1)
                {
                    out = lds_fold[p_lane * 32 + c_local];
                }
                else
                {
                    const int base = p_lane * actual_parts * 32 + c_local;
                    for (int p = 0; p < actual_parts; ++p)
                        out = rocm_native_quantised_accumulate_rn(out, lds_fold[base + p * 32]);
                }
            }
            __syncthreads();
            return out;
        }
        else
        {
            float my_out = 0.0f;
            for (int r = 0; r < r_count; ++r)
            {
                const int row = src_rows[r];
                for (int p = p_lane; p < actual_parts; p += 8)
                {
                    const int b0 = p * bpp;
                    const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                    float acc1[1] = {0.0f};
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto blk = decodeVerifierBlock<FixedCB, false, true>(
                            decoder, desc, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                        auto readA0 = [&](int) __attribute__((always_inline)) {
                            return *reinterpret_cast<const int4 *>(
                                x_q8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                                static_cast<std::size_t>(b) * 32u);
                        };
                        auto readA1 = [&](int) __attribute__((always_inline)) {
                            return *reinterpret_cast<const int4 *>(
                                x_q8 + static_cast<std::size_t>(row) * static_cast<std::size_t>(K) +
                                static_cast<std::size_t>(b) * 32u + 16u);
                        };
                        auto readMeta = [&](int) __attribute__((always_inline)) {
                            return x_meta[static_cast<std::size_t>(row) * static_cast<std::size_t>(bpr) +
                                          static_cast<std::size_t>(b)];
                        };
                        prefill_universal::universalAccumulateRows<1>(
                            acc1, 1, blk, kind, readA0, readA1, readMeta);
                    }
                    lds_fold[p * 32 + c_local] = acc1[0];
                }
                __syncthreads();
                if (p_lane == r)
                {
                    float tot = 0.0f;
                    for (int p = 0; p < actual_parts; ++p)
                        tot = rocm_native_quantised_accumulate_rn(tot, lds_fold[p * 32 + c_local]);
                    my_out = tot;
                }
                __syncthreads();
            }
            return my_out;
        }
    }

    /**
     * @brief Exact 0-ULP FP32/FP16/BF16 router logits across `live` rows matching M1 serial decode.
     *
     * For FP16 (`d_model % 2 == 0`): uses `kROCmFP16RouterKParts = 8`, `router_fp16_pack_hidden_pair`,
     * `router_fp16_fdot2_pair`, and `router_fp16_reduce_kparts8`, processing 4 experts x up to 8 rows
     * per CTA so each expert's FP16 weight row is L1-broadcast across all 8 rows!
     */
    __device__ __forceinline__ void computeRouterLogitsExact(
        const VerifierMatrixOperand &router_w,
        const float *mixed_out,
        float *logits_out,
        int live,
        int E,
        int H,
        float *lds_red) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        if (router_w.encoding == WeightEncoding::FP16 && (H & 1) == 0)
        {
            const int pair_count = H >> 1;
            const int part_pairs = (pair_count + router_native::kROCmFP16RouterKParts - 1) /
                                   router_native::kROCmFP16RouterKParts;
            const int group = tid >> 3;   // 0..31 (4 experts x 8 rows)
            const int p = tid & 7;        // 0..7 K-partition lane
            const int e_off = group & 3;  // 0..3
            const int r_slot = group >> 2;// 0..7
            const int k0 = p * part_pairs;
            const int k1 = (k0 + part_pairs < pair_count) ? (k0 + part_pairs) : pair_count;
            const auto *gate_base = static_cast<const __half *>(router_w.floating_weights);
            const int expert_tiles = (E + 3) >> 2;

            for (int et = static_cast<int>(blockIdx.x); et < expert_tiles; et += static_cast<int>(grid_size))
            {
                const int e = et * 4 + e_off;
                if (e < E)
                {
                    const auto *w2 = reinterpret_cast<const __half2 *>(
                        gate_base + static_cast<std::size_t>(e) * static_cast<std::size_t>(H));
                    for (int r_base = 0; r_base < live; r_base += 8)
                    {
                        const int row = r_base + r_slot;
                        float part_sum = 0.0f;
                        if (row < live)
                        {
                            const float *hx = mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                            for (int i = k0; i < k1; ++i)
                            {
                                part_sum = router_native::router_fp16_fdot2_pair(
                                    router_native::router_fp16_pack_hidden_pair(hx[i << 1], hx[(i << 1) + 1]),
                                    *reinterpret_cast<const std::uint32_t *>(&w2[i]),
                                    part_sum);
                            }
                        }
                        const float tot = router_native::router_fp16_reduce_kparts8(part_sum);
                        if (p == 0 && row < live)
                            logits_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(E) + static_cast<std::size_t>(e)] = tot;
                    }
                }
            }
            return;
        }

        // Exact M1 128-lane-team FP32 / BF16 / odd-K FP16 router projection (2 teams per 256-thread CTA)
        const int total_tasks = live * E;
        const int team = tid >> 7;        // 0 or 1
        const int tid128 = tid & 127;     // 0..127
        const int lane = tid128 % warpSize;
        const int warp_in_team = tid128 / warpSize;
        const int waves_per_team = 128 / warpSize;
        for (int task_base = static_cast<int>(blockIdx.x) * 2;
             task_base < total_tasks;
             task_base += static_cast<int>(grid_size) * 2)
        {
            const int task = task_base + team;
            const bool active = (task < total_tasks);
            const int row = active ? (task / E) : 0;
            const int e = active ? (task - row * E) : 0;
            float sum = 0.0f;
            if (active)
            {
                const float *hx = mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                if (router_w.encoding == WeightEncoding::FP32)
                {
                    const float *w = static_cast<const float *>(router_w.floating_weights) +
                                     static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                    if ((H & 3) == 0)
                    {
                        const int d4 = H >> 2;
                        const auto *x4 = reinterpret_cast<const float4 *>(hx);
                        const auto *w4 = reinterpret_cast<const float4 *>(w);
                        for (int i = tid128; i < d4; i += 128)
                        {
                            const float4 xv = x4[i];
                            const float4 wv = w4[i];
                            sum += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                        }
                    }
                    else
                    {
                        for (int i = tid128; i < H; i += 128)
                            sum += hx[i] * w[i];
                    }
                }
                else if (router_w.encoding == WeightEncoding::BF16)
                {
                    const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                    for (int i = tid128; i < H; i += 128)
                        sum += hx[i] * __uint_as_float(static_cast<std::uint32_t>(w[i]) << 16u);
                }
                else if (router_w.encoding == WeightEncoding::FP16)
                {
                    const auto *w = static_cast<const __half *>(router_w.floating_weights) +
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                    for (int i = tid128; i < H; i += 128)
                        sum += router_native::router_fp16_operand(hx[i]) * __half2float(w[i]);
                }
            }
            sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
            if (lane == 0) lds_red[team * 8 + warp_in_team] = sum;
            __syncthreads();
            if (warp_in_team == 0)
            {
                float bsum = (lane < waves_per_team) ? lds_red[team * 8 + lane] : 0.0f;
                bsum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(bsum);
                if (lane == 0 && active)
                    logits_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(E) + static_cast<std::size_t>(e)] = bsum;
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent cooperative grouped verifier Post-Attention HC+Router+Shared+Routed MoE megakernel.
     *
     * @tparam HcCB       HC down/up codebook (19 for Q8_0, or -1 universal).
     * @tparam ShGuCB     Shared Gate/Up codebook (19/8, or -1 universal).
     * @tparam ShDnCB     Shared Down codebook (19/8, or -1 universal).
     * @tparam RoutedGuCB Routed Gate/Up codebook (5/7/8/12/13/19/24, or -1 universal).
     * @tparam RoutedDnCB Routed Down codebook (4/6/7/8/19/26, or -1 universal).
     */
    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads, 2)
    void groupedVerifierHCFFNKernel(GroupedVerifierHCFFNInvocation inv)
    {
        __shared__ VerifierHCFFNShared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int E = __builtin_amdgcn_readfirstlane(inv.num_experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        // Validate live placement-epoch execution bank on all launches (even live == 0).
        const auto *rt = reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime_layer);
        const std::uint32_t exec_bank_idx = router_native::runtime_require_decode_execution_bank(rt);
        const DeviceMoEPlacementBankView *banks = router_native::runtime_placement_banks(rt);
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = banks[exec_bank_idx];

        // Live-work empty replay: zero inactive output rows cleanly and exit.
        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(H);
            for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(grid_size) * kThreads)
            {
                if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                inv.combined_out[idx] = 0.0f;
            }
            return;
        }

        const VerifierHCFFNScratch sc = bindHCFFNScratch(inv.scratch, cap, H, R, E, top_k, Fr, Fs);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: Exact 0-ULP HC Prefix -> mixed_out + mixed_q8 + mixed_meta
        //             (MoE mixed_q8 uses exact deterministic five-Newton reciprocal)
        // =====================================================================
        executeVerifierHCPrefix<HcCB, HcCB, true>(
            inv.hc, sc.hc, live, decoder, shared.proj.fold, barrier_phase);

        // =====================================================================
        // Phase 4a: Exact 0-ULP Router Logits [live, E] + SharedGateDot [live]
        // =====================================================================
        computeRouterLogitsExact(
            inv.router_weights, inv.hc.mixed_out, sc.router_logits, live, E, H, shared.proj.fold);
        for (int row = static_cast<int>(blockIdx.x); row < live; row += static_cast<int>(grid_size))
        {
            const float gv = moe_shared_gate::gateValue256(
                inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H),
                inv.shared_gate_inp, H, shared.warp_sums);
            if (tid == 0)
                sc.shared_gate_vals[row] = gv;
            __syncthreads();
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 4b: Exact 0-ULP Softmax + Top-K Selection + Local Bank Check
        // =====================================================================
        for (int row = static_cast<int>(blockIdx.x); row < live; row += static_cast<int>(grid_size))
        {
            float *row_logits = sc.router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E);
            router_native::selectProbabilities<false, 256, false>(
                row_logits, row_logits, E, top_k, inv.norm_topk_prob, shared.router_sel);
            if (tid < top_k)
            {
                const int slot = row * top_k + tid;
                const int eid = shared.router_sel.selected_ids[tid];
                const float wt = shared.router_sel.selected_weights[tid];
                inv.routing_indices_out[slot] = static_cast<float>(eid);
                inv.routing_weights_out[slot] = wt;
                sc.slot_expert_id[slot] = eid;
                sc.slot_weight[slot] = wt;
                const auto sel = router_native::runtime_intermediate_shard_row(rt, bank, eid);
                sc.slot_is_local[slot] =
                    (sel.disposition == MoEIntermediateShardRowDisposition::Local) ? std::uint8_t{1} : std::uint8_t{0};
            }
            __syncthreads();
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 4c: Compact Unique Active-Expert Directory on CTA 0 (~0.5 us)
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            for (int e = tid; e < E; e += kThreads)
                shared.group.expert_to_bucket[e] = -1;
            __syncthreads();
            if (tid == 0)
            {
                const int total_slots = live * top_k;
                int n_active = 0;
                for (int slot = 0; slot < total_slots; ++slot)
                {
                    if (!sc.slot_is_local[slot])
                        continue;
                    const int eid = sc.slot_expert_id[slot];
                    int bucket = static_cast<int>(shared.group.expert_to_bucket[eid]);
                    if (bucket < 0)
                    {
                        bucket = n_active++;
                        shared.group.expert_to_bucket[eid] = static_cast<std::int16_t>(bucket);
                        sc.active_expert_ids[bucket] = eid;
                        sc.active_slot_counts[bucket] = 0;
                    }
                    const int pos = sc.active_slot_counts[bucket];
                    sc.active_slots[bucket * cap + pos] = static_cast<std::int16_t>(slot);
                    sc.active_slot_counts[bucket] = pos + 1;
                }
                *sc.num_active_experts = static_cast<std::uint32_t>(n_active);
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        const int n_active = static_cast<int>(__builtin_amdgcn_readfirstlane(*sc.num_active_experts));
        const int c_local = tid & 31;
        const int p_lane = tid >> 5;

        // =====================================================================
        // Phase 5: Multi-Row Compact Routed Gate/Up + Shared Gate/Up -> SwiGLU + SingleQ8
        // =====================================================================
        {
            const int fr_blocks = Fr >> 5;
            const int fs_blocks = Fs >> 5;
            const int routed_tiles = n_active * fr_blocks;
            const int total_tiles = routed_tiles + fs_blocks;

            for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(grid_size))
            {
                if (tile < routed_tiles)
                {
                    const int u = tile / fr_blocks;
                    const int blk = tile - u * fr_blocks;
                    const int col_base = blk << 5;
                    const int eid = __builtin_amdgcn_readfirstlane(sc.active_expert_ids[u]);
                    const int count = __builtin_amdgcn_readfirstlane(sc.active_slot_counts[u]);
                    const auto &ed = bank.experts[eid];

                    for (int r0 = 0; r0 < count; r0 += 4)
                    {
                        const int rc = (count - r0 < 4) ? (count - r0) : 4;
                        int src_rows[4] = {0, 0, 0, 0};
                        int dst_slots[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = static_cast<int>(sc.active_slots[u * cap + r0 + r]);
                                dst_slots[r] = sl;
                                src_rows[r] = sl / top_k;
                            }
                        }
                        const float gv = exactTileIndirectProj4<RoutedGuCB>(
                            ed.gate, inv.routed_gate_k_partitions, col_base, Fr, H,
                            rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta, decoder, shared.proj.fold);
                        if (p_lane < rc)
                            shared.proj.gate_tile[p_lane][c_local] = gv;
                        __syncthreads();
                        const float uv = exactTileIndirectProj4<RoutedGuCB>(
                            ed.up, inv.routed_up_k_partitions, col_base, Fr, H,
                            rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta, decoder, shared.proj.fold);
                        if (p_lane < rc)
                        {
                            const float sw = rocm::decode_equivalent::swigluValue(
                                shared.proj.gate_tile[p_lane][c_local], uv);
                            const int sl = dst_slots[p_lane];
                            const std::size_t elem_off =
                                static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) +
                                static_cast<std::size_t>(col_base + c_local);
                            const std::size_t blk_off =
                                static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) +
                                static_cast<std::size_t>(blk);
                            quantizeBlock32MoEExact(sw, sc.routed_q8, sc.routed_meta, elem_off, blk_off);
                        }
                        __syncthreads();
                    }
                }
                else
                {
                    const int blk = tile - routed_tiles;
                    const int col_base = blk << 5;
                    for (int r0 = 0; r0 < live; r0 += 4)
                    {
                        const int rc = (live - r0 < 4) ? (live - r0) : 4;
                        const int src_rows[4] = {r0, r0 + 1, r0 + 2, r0 + 3};
                        const float gv = exactTileIndirectProj4<ShGuCB>(
                            inv.shared_gate.quantised, inv.shared_gate.k_partitions, col_base, Fs, H,
                            rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta, decoder, shared.proj.fold);
                        if (p_lane < rc)
                        {
                            shared.proj.gate_tile[p_lane][c_local] = gv;
                            if (inv.shared_gate_scratch)
                            {
                                inv.shared_gate_scratch[
                                    static_cast<std::size_t>(r0 + p_lane) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + c_local)] = gv;
                            }
                        }
                        __syncthreads();
                        const float uv = exactTileIndirectProj4<ShGuCB>(
                            inv.shared_up.quantised, inv.shared_up.k_partitions, col_base, Fs, H,
                            rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta, decoder, shared.proj.fold);
                        if (p_lane < rc)
                        {
                            const int row = r0 + p_lane;
                            if (inv.shared_up_scratch)
                            {
                                inv.shared_up_scratch[
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + c_local)] = uv;
                            }
                            const float sw = rocm::decode_equivalent::swigluValue(
                                shared.proj.gate_tile[p_lane][c_local], uv);
                            const std::size_t elem_off =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                static_cast<std::size_t>(col_base + c_local);
                            const std::size_t blk_off =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(fs_blocks) +
                                static_cast<std::size_t>(blk);
                            quantizeBlock32MoEExact(sw, sc.shared_q8, sc.shared_meta, elem_off, blk_off);
                        }
                        __syncthreads();
                    }
                }
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 6: Multi-Row Compact Routed Down + Shared Down
        // =====================================================================
        {
            const int h_blocks = H >> 5;
            const int routed_tiles = n_active * h_blocks;
            const int total_tiles = routed_tiles + h_blocks;

            for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(grid_size))
            {
                if (tile < routed_tiles)
                {
                    const int u = tile / h_blocks;
                    const int blk = tile - u * h_blocks;
                    const int col_base = blk << 5;
                    const int eid = __builtin_amdgcn_readfirstlane(sc.active_expert_ids[u]);
                    const int count = __builtin_amdgcn_readfirstlane(sc.active_slot_counts[u]);
                    const auto &ed = bank.experts[eid];

                    for (int r0 = 0; r0 < count; r0 += 4)
                    {
                        const int rc = (count - r0 < 4) ? (count - r0) : 4;
                        int slots[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < rc)
                                slots[r] = static_cast<int>(sc.active_slots[u * cap + r0 + r]);
                        }
                        const float raw = exactTileIndirectProj4<RoutedDnCB>(
                            ed.down, inv.routed_down_k_partitions, col_base, H, Fr,
                            rc, slots, sc.routed_q8, sc.routed_meta, decoder, shared.proj.fold);
                        if (p_lane < rc)
                        {
                            const int sl = slots[p_lane];
                            const float weighted = rocm_native_quantised_weight_route_rn(sc.slot_weight[sl], raw);
                            inv.route_partials[
                                static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) +
                                static_cast<std::size_t>(col_base + c_local)] = weighted;
                        }
                        __syncthreads();
                    }
                }
                else
                {
                    const int blk = tile - routed_tiles;
                    const int col_base = blk << 5;
                    for (int r0 = 0; r0 < live; r0 += 4)
                    {
                        const int rc = (live - r0 < 4) ? (live - r0) : 4;
                        const int rows[4] = {r0, r0 + 1, r0 + 2, r0 + 3};
                        const float raw = exactTileIndirectProj4<ShDnCB>(
                            inv.shared_down.quantised, inv.shared_down.k_partitions, col_base, H, Fs,
                            rc, rows, sc.shared_q8, sc.shared_meta, decoder, shared.proj.fold);
                        if (p_lane < rc)
                        {
                            const int row = r0 + p_lane;
                            const float val = rocm_native_quantised_accumulate_rn(
                                0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                            sc.shared_raw[
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                static_cast<std::size_t>(col_base + c_local)] = val;
                        }
                        __syncthreads();
                    }
                }
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 7: Deterministic Ascending RouteFold + SharedGateAdd + Inactive Zero Tail
        // =====================================================================
        {
            const std::size_t total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(H);
            for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(grid_size) * kThreads)
            {
                const int row = static_cast<int>(idx / static_cast<std::size_t>(H));
                const int col = static_cast<int>(idx - static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                if (row < live)
                {
                    float routed = 0.0f;
                    const int slot_base = row * top_k;
                    for (int route = 0; route < top_k; ++route)
                    {
                        const int sl = slot_base + route;
                        const float contrib = sc.slot_is_local[sl]
                            ? inv.route_partials[static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) +
                                                 static_cast<std::size_t>(col)]
                            : 0.0f;
                        routed = rocm_native_quantised_accumulate_rn(routed, contrib);
                    }
                    const float sh_gated = device_fp32_contract::multiply(
                        sc.shared_gate_vals[row], sc.shared_raw[idx]);
                    if (inv.routed_out) inv.routed_out[idx] = routed;
                    if (inv.shared_output) inv.shared_output[idx] = sh_gated;
                    inv.combined_out[idx] = device_fp32_contract::add(routed, sh_gated);
                }
                else
                {
                    if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                    if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                    inv.combined_out[idx] = 0.0f;
                }
            }
        }
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
