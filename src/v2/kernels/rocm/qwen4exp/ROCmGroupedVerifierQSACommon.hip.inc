/**
 * @file ROCmGroupedVerifierQSACommon.hip.inc
 * @brief Shared kernel template bodies for ROCm Grouped MTP Verifier QSA Pre/Post megakernel shards.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/qwen4exp/QwenSparseTerminalCounters.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    using namespace grouped_verifier;

    /** @brief Direct split store epilogue for Wq: [row, h * 512 + d] -> Q (0..255) & fa_gate (256..511). */
    struct SplitQGateStore
    {
        float *Q = nullptr;
        float *fa_gate = nullptr;
        int q_row_stride = 0; ///< local_q_heads * 256
        __device__ __forceinline__ void operator()(int row, int col, float val) const noexcept
        {
            const int head = col >> 9;
            const int local = col & 511;
            const std::size_t dst_off =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(q_row_stride) +
                static_cast<std::size_t>(head) * 256u +
                static_cast<std::size_t>(local & 255);
            if (local < 256)
                Q[dst_off] = val;
            else
                fa_gate[dst_off] = val;
        }
    };

    /** @brief Shared LDS union for QSA Pre-Attention (8 KB total). */
    union VerifierQSAPreShared
    {
        float fold[2048];
        struct
        {
            float head_buf[256];
            float sg_sq[2];
        } norm;
    };

    /** @brief Always-inline checked UINT64 counter add matching QwenSparseWorkCounterRow::metric. */
    __device__ __forceinline__ void addWorkCounterChecked(
        std::int32_t *control,
        int words,
        qwen4exp::QwenSparseWorkCounter kind,
        std::uint64_t delta) noexcept
    {
        if (!control && words == 0)
            return;
        if (!control || words != sampling_math::kDeviceGenerationControlCount ||
            (reinterpret_cast<std::uintptr_t>(control) % alignof(std::uint64_t)) != 0u)
        {
            __builtin_trap();
        }
        auto *ptr = reinterpret_cast<unsigned long long *>(control + static_cast<int>(kind));
        const unsigned long long prev = atomicAdd(ptr, static_cast<unsigned long long>(delta));
        if (static_cast<std::uint64_t>(prev) > UINT64_MAX - delta)
            __builtin_trap();
    }

    /**
     * @brief Exact portable 0-ULP 256-dim RMSNorm + optional split-half RoPE matching
     *        ROCmRetainedQSA::qsaROCmWave64NormAndRoPE on both wave64 (gfx906) and wave32 (gfx1100).
     */
    __device__ __forceinline__ void qsaNormAndRoPE256(
        float *head_ptr,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        int rotary_dim,
        float neg_log_theta,
        float *lds_head,
        float *lds_sq,
        bool write_fp16_kv,
        void *kv_dst) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        float4 v{};
        float sq = 0.0f;
        if (tid < 64)
        {
            v = *reinterpret_cast<const float4 *>(head_ptr + tid * 4);
            if (gamma)
            {
                sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#if defined(__GFX9__)
#pragma unroll
                for (int off = 32; off > 0; off >>= 1)
                    sq += __shfl_xor(sq, off);
#else
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sq += __shfl_xor(sq, off, 32);
                if ((tid & 31) == 0)
                    lds_sq[tid >> 5] = sq;
#endif
            }
        }
#if !defined(__GFX9__)
        __syncthreads();
#endif
        if (tid < 64)
        {
            if (gamma)
            {
#if defined(__GFX9__)
                const float total_sq = sq;
#else
                const float total_sq = lds_sq[0] + lds_sq[1];
#endif
                const float inv_rms = rsqrtf(total_sq * (1.0f / 256.0f) + eps);
                const float4 g = *reinterpret_cast<const float4 *>(gamma + tid * 4);
                v.x = v.x * inv_rms * g.x;
                v.y = v.y * inv_rms * g.y;
                v.z = v.z * inv_rms * g.z;
                v.w = v.w * inv_rms * g.w;
            }
            if (do_rope)
                *reinterpret_cast<float4 *>(lds_head + tid * 4) = v;
        }
        __syncthreads();
        if (tid < 64)
        {
            if (do_rope)
            {
                const int half_rotary = rotary_dim >> 1;
                const int half_lanes = half_rotary >> 2;
                if (tid < 2 * half_lanes)
                {
                    const bool is_low = (tid < half_lanes);
                    const int partner_lane = is_low ? (tid + half_lanes) : (tid - half_lanes);
                    const float4 pv = *reinterpret_cast<const float4 *>(lds_head + partner_lane * 4);
                    const int pair_base = (is_low ? tid : (tid - half_lanes)) * 4;
                    float vals[4] = {v.x, v.y, v.z, v.w};
                    const float pvals[4] = {pv.x, pv.y, pv.z, pv.w};
                    float out[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                    {
                        const int pair = pair_base + c;
                        const float exponent = (2.0f * static_cast<float>(pair)) / static_cast<float>(rotary_dim);
                        const float angle = static_cast<float>(pos) * expf(neg_log_theta * exponent);
                        const float cv = __cosf(angle);
                        const float sv = __sinf(angle);
                        out[c] = is_low ? (vals[c] * cv - pvals[c] * sv) : (pvals[c] * sv + vals[c] * cv);
                    }
                    v = make_float4(out[0], out[1], out[2], out[3]);
                }
            }
            *reinterpret_cast<float4 *>(head_ptr + tid * 4) = v;
            if (write_fp16_kv)
            {
                auto *dst_h = reinterpret_cast<__half *>(kv_dst) + tid * 4;
                dst_h[0] = __float2half_rn(v.x);
                dst_h[1] = __float2half_rn(v.y);
                dst_h[2] = __float2half_rn(v.z);
                dst_h[3] = __float2half_rn(v.w);
            }
        }
        __syncthreads();
    }

    /**
     * @brief Persistent cooperative grouped verifier QSA Pre-Attention megakernel.
     *
     * @tparam HcCB  Fixed codebook for HC down/up and Q8_0 qsa_key/query (19), or -1 for all-19 universal.
     * @tparam QkvCB Fixed codebook for Wq/Wk/Wv (19/8/7/5), or -1 for all-19 universal.
     */
    template <int HcCB, int QkvCB>
    __global__ __launch_bounds__(kThreads, (HcCB >= 0 && QkvCB >= 0) ? 3 : 2)
    void groupedVerifierQSAPreKernel(GroupedVerifierQSAPreInvocation inv)
    {
        __shared__ VerifierQSAPreShared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        // =====================================================================
        // Step 0: Exact prepareReplay + snapshotPrior on CTA 0 (runs even for live == 0!)
        //         Skipped for Dense FA (MTP predictor) when has_qsa_indexer == false.
        // =====================================================================
        int prefix = 0;
        int ring_head = 0;
        int cap = 1;
        if (inv.has_qsa_indexer)
        {
            prefix = __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens);
            ring_head = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
            cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
            if (blockIdx.x == 0u)
            {
                const int first_pos = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;
                if (ring_head < 0 || ring_head >= cap || prefix < 0 || prefix > cap ||
                    live < 0 || live > inv.row_capacity ||
                    static_cast<long long>(prefix) + live > cap ||
                    first_pos < prefix ||
                    static_cast<long long>(first_pos) + live > 0x7fffffffLL)
                {
                    __builtin_trap();
                }
                const int origin = (ring_head >= prefix) ? (ring_head - prefix) : (ring_head - prefix + cap);
                if (tid == 0)
                    *inv.replay_out = {prefix, live, first_pos - prefix};
                if (tid < inv.row_capacity)
                {
                    if (tid >= live)
                    {
                        inv.row_params_out[tid] = {};
                    }
                    else
                    {
                        if (inv.position_ids_device && inv.position_ids_device[tid] != first_pos + tid)
                            __builtin_trap();
                        inv.row_params_out[tid] = {prefix + tid + 1, cap, first_pos + tid, 0, origin, cap};
                    }
                }
                if (inv.has_snapshot_prior)
                {
                    const int prior_rows = live ? (prefix % 4) : 0;
                    if (tid < 128)
                    {
                        for (int r = 0; r < prior_rows; ++r)
                            inv.transaction_prior->partial[r * 128 + tid] = inv.accepted_partial[r * 128 + tid];
                    }
                    if (tid == 0)
                    {
                        inv.transaction_prior->replay = {prefix, live, first_pos - prefix};
                        inv.transaction_prior->row_capacity = inv.row_capacity;
                        *inv.prior_traffic = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                        addWorkCounterChecked(
                            inv.prior_work_counters.control, inv.prior_work_counters.words,
                            qwen4exp::QwenSparseWorkCounter::PriorHeader, 16u);
                        addWorkCounterChecked(
                            inv.prior_work_counters.control, inv.prior_work_counters.words,
                            qwen4exp::QwenSparseWorkCounter::PriorPayload,
                            static_cast<std::uint64_t>(prior_rows) * 128u * sizeof(float));
                    }
                }
                if (live == 0 && inv.has_retain_candidates && tid == 0)
                {
                    if (inv.retained_copied_bytes)
                        *inv.retained_copied_bytes = 0u;
                }
            }
        }
        if (live == 0)
            return;

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: Exact 0-ULP HC Prefix -> mixed_out + mixed_q8 + mixed_meta
        // =====================================================================
        executeVerifierHCPrefix<HcCB, HcCB>(
            inv.hc, hc_sc, live, decoder, shared.fold, barrier_phase);

        // =====================================================================
        // Phase 4: Wq (direct split Q/fa_gate) + Wk + Wv + qsa_key + optional qsa_query
        // =====================================================================
        const int H = inv.hc.hidden;
        const int q_stride = inv.local_q_heads * 256;
        const int kv_stride = inv.local_kv_heads * 256;

        orderedQuantisedProjMultiRow<QkvCB, false>(
            inv.wq.quantised, inv.wq.k_partitions, live, inv.wq.n, H,
            hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
            SplitQGateStore{inv.Q_out, inv.fa_gate_out, q_stride});
        orderedQuantisedProjMultiRow<QkvCB, false>(
            inv.wk.quantised, inv.wk.k_partitions, live, kv_stride, H,
            hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
            DirectRowMajorStore{inv.K_out, kv_stride});
        orderedQuantisedProjMultiRow<QkvCB, false>(
            inv.wv.quantised, inv.wv.k_partitions, live, kv_stride, H,
            hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
            DirectRowMajorStore{inv.V_out, kv_stride});

        if (inv.has_qsa_indexer)
        {
            if (inv.qsa_key.encoding == WeightEncoding::NativeQuantised)
            {
                orderedQuantisedProjMultiRow<HcCB, false>(
                    inv.qsa_key.quantised, inv.qsa_key.k_partitions, live, 128, H,
                    hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                    DirectRowMajorStore{inv.raw_key_out, 128});
            }
            else
            {
                floatingProjMultiRow(inv.qsa_key, live, inv.hc.mixed_out, inv.raw_key_out, shared.fold);
            }

            const bool run_query = inv.has_query_proj &&
                                   (!inv.query_ranking_only_guard ||
                                    (prefix + live > qwen4exp::QwenSparseFirstRankingLogicalRow));
            if (run_query)
            {
                if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                {
                    orderedQuantisedProjMultiRow<HcCB, false>(
                        inv.qsa_query.quantised, inv.qsa_query.k_partitions, live, 512, H,
                        hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                        DirectRowMajorStore{inv.query_out, 512});
                }
                else
                {
                    floatingProjMultiRow(inv.qsa_query, live, inv.hc.mixed_out, inv.query_out, shared.fold);
                }
            }
        }
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 5: Q/K RMSNorm + 64-dim RoPE + Verifier FP16 KV Append (NO ring advance)
        //          + RetainCandidates
        // =====================================================================
        {
            const int total_q_heads = live * inv.local_q_heads;
            const int total_kv_heads = live * inv.local_kv_heads;
            const int total_heads = total_q_heads + total_kv_heads;
            for (int task = static_cast<int>(blockIdx.x); task < total_heads; task += static_cast<int>(grid_size))
            {
                if (task < total_q_heads)
                {
                    const int row = task / inv.local_q_heads;
                    const int h = task - row * inv.local_q_heads;
                    const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                    float *q_head = inv.Q_out +
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                    static_cast<std::size_t>(h) * 256u;
                    qsaNormAndRoPE256(
                        q_head, inv.q_norm_gamma, inv.qk_norm_eps,
                        true, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                        shared.norm.head_buf, shared.norm.sg_sq, false, nullptr);
                }
                else
                {
                    const int kv_task = task - total_q_heads;
                    const int row = kv_task / inv.local_kv_heads;
                    const int kh = kv_task - row * inv.local_kv_heads;
                    const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                    const bool write_kv = inv.has_qsa_indexer;
                    std::size_t kv_off = 0u;
                    if (write_kv)
                    {
                        const int slot = (ring_head + row) % cap;
                        kv_off =
                            static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                            static_cast<std::size_t>(kh) * inv.kv_head_stride_bytes;
                    }
                    float *k_head = inv.K_out +
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                    static_cast<std::size_t>(kh) * 256u;
                    qsaNormAndRoPE256(
                        k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                        !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                        shared.norm.head_buf, shared.norm.sg_sq,
                        write_kv, write_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr);

                    if (write_kv && tid < 64)
                    {
                        const float *v_head = inv.V_out +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                              static_cast<std::size_t>(kh) * 256u;
                        const float4 vv = *reinterpret_cast<const float4 *>(v_head + tid * 4);
                        auto *dst_v = reinterpret_cast<__half *>(
                                          static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                      tid * 4;
                        dst_v[0] = __float2half_rn(vv.x);
                        dst_v[1] = __float2half_rn(vv.y);
                        dst_v[2] = __float2half_rn(vv.z);
                        dst_v[3] = __float2half_rn(vv.w);
                    }
                    __syncthreads();
                }
            }
        }

        if (inv.has_retain_candidates)
        {
            const int total_floats = live * 128;
            for (int idx = static_cast<int>(blockIdx.x) * kThreads + tid;
                 idx < total_floats;
                 idx += static_cast<int>(grid_size) * kThreads)
            {
                inv.retained_raw_key_out[idx] = inv.raw_key_out[idx];
            }
            if (blockIdx.x == 0u && tid == 0)
            {
                const std::uint64_t bytes = static_cast<std::uint64_t>(total_floats) * sizeof(float);
                if (inv.retained_copied_bytes)
                    *inv.retained_copied_bytes = bytes;
                addWorkCounterChecked(
                    inv.retain_work_counters.control, inv.retain_work_counters.words,
                    qwen4exp::QwenSparseWorkCounter::CandidatePayload, bytes);
            }
        }
    }

    /**
     * @brief Persistent cooperative grouped verifier QSA Post-Attention megakernel.
     *        Exact sigmoid fa_gate * attn + SingleQ8 -> exact serial-M1 Wo projection.
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads, (WoCB == 19) ? 4 : ((WoCB >= 0) ? 3 : 2))
    void groupedVerifierQSAPostKernel(GroupedVerifierQSAPostInvocation inv)
    {
        __shared__ float lds_fold[2048];
        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(static_cast<std::size_t>(inv.row_capacity) *
                       static_cast<std::size_t>(inv.feature_dim) * sizeof(std::int8_t));
        auto *attn_meta = reinterpret_cast<float2 *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;
        unsigned barrier_phase = 0u;

        {
            const int blocks_per_row = inv.feature_dim >> 5;
            const int total_blocks = live * blocks_per_row;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            const int sg_count = kThreads >> 5;
            for (int blk_base = static_cast<int>(blockIdx.x) * sg_count;
                 blk_base < total_blocks;
                 blk_base += static_cast<int>(grid_size) * sg_count)
            {
                const int blk = blk_base + sg;
                if (blk < total_blocks)
                {
                    const std::size_t elem = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
                    const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
                    const float gated = sig * inv.attn_in_out[elem];
                    inv.attn_in_out[elem] = gated;
                    quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk));
                }
            }
        }
        gridBarrier(bar, grid_size, barrier_phase);

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        orderedQuantisedProjMultiRow<WoCB, false>(
            inv.wo.quantised, inv.wo.k_partitions, live, inv.hidden, inv.feature_dim,
            attn_q8, attn_meta, decoder, lds_fold,
            DirectRowMajorStore{inv.attn_proj_out, inv.hidden});
    }

} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
