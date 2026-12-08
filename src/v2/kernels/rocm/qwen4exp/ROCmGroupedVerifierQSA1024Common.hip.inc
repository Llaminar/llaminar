/**
 * @file ROCmGroupedVerifierQSA1024Common.hip.inc
 * @brief Single-launch 1024-thread (60 CTAs = 1 CTA/CU on MI50, 64 KB LDS) persistent
 *        cooperative megakernel bodies for ROCm Grouped MTP Verifier QSA Pre/Post
 *        (and Dense FA MTP0_rope) across M = 1..16 live rows.
 *
 * Key silicon advantages (0-ULP bit-identical to serial M=1, 0B spills on gfx906 & gfx1100):
 *   - QSA Pre:
 *     - Step 0: exact `prepareReplay + snapshotPrior` on CTA 0 (even when live == 0).
 *     - Phases 1..3: `executeVerifierHCPrefix1024Q8<true, false>` (concurrent FP32 & Q8_0
 *       `hc_attn_inject`, 1.00x-HBM2 wave-coalesced HC_Down & HC_Up, 60-CTA barriers).
 *     - Phase 4:
 *       - `M = 1` (`MTP0_rope` 7x/step): 1-shot LDS + `64`-col single-row `slc`-only engine
 *         (`56` tiles <= `60` CUs = ONE single wave!).
 *       - `M = 2..16`: 1-shot 25.6 KB LDS + `1.00x`-HBM2 wave-coalesced `16`-col dual/single-tile
 *         `slc`-only `Wq/Wk/Wv` + staggered 4-team `8`-row `1.00x`-HBM2 `BF16` `qsa_key/query`!
 *     - Phase 5: 60-CU-wide wave64-private (ZERO LDS, ZERO barriers on gfx906!) QK RMSNorm +
 *       RoPE + FP16 KV append + 1024-thread `RetainCandidates`.
 *   - QSA Post:
 *     - Phase 1: 60-CU-balanced `sigmoid(fa_gate) * attn` + `quantizeBlock32Exact`.
 *     - Phase 2: 1-shot LDS + `slc`-only `64`-col (`M=1`) / `16`-col dual-tile (`M=2..16`) `Wo`.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"
#include "kernels/rocm/common/ROCmKernargField.h"
#include "kernels/qwen4exp/QwenSparseTerminalCounters.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_qsa::detail
{
    using namespace grouped_verifier;

    /** @brief Unified Q/K/V store epilogue (eliminates 3x template code bloat in QSA Phase 4). */
    struct QSAQkvStore1024
    {
        float *primary = nullptr;
        float *fa_gate = nullptr;
        int stride = 0;
        bool split_q_gate = false;
        __device__ __forceinline__ void operator()(int row, int col, float val) const noexcept
        {
            if (__builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_q_gate)))
            {
                const int head = col >> 9;
                const int local = col & 511;
                const std::size_t dst_off =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) +
                    static_cast<std::size_t>(head) * 256u +
                    static_cast<std::size_t>(local & 255);
                if (local < 256)
                    primary[dst_off] = val;
                else
                    fa_gate[dst_off] = val;
            }
            else
            {
                primary[static_cast<std::size_t>(row) * static_cast<std::size_t>(stride) +
                        static_cast<std::size_t>(col)] = val;
            }
        }
    };

    /** @brief Always-inline checked UINT64 counter add matching QwenSparseWorkCounterRow::metric. */
    __device__ __forceinline__ void addWorkCounterChecked1024(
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

    /** @brief Overlaid 60 KB LDS union for 1024-thread persistent QSA Pre verifier (1 CTA/CU). */
    union VerifierQSA1024Shared
    {
        alignas(16) std::uint8_t raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B
        float prefix[kPrefix1024LdsFloats];
        struct
        {
            float head_buf[8][256]; // 8,192 B (portable !__GFX9__ wave32 path)
            float sg_sq[8][2];      //    64 B
        } norm;
    };
    static_assert(sizeof(VerifierQSA1024Shared) <= 65536u, "VerifierQSA1024Shared must fit in 64 KB LDS");

#if defined(__GFX9__)
    /**
     * @brief Zero-LDS, zero-barrier exact 0-ULP 256-dim RMSNorm + optional split-half RoPE
     *        running inside a single wave64 (`lane = tid & 63`).
     */
    __device__ __forceinline__ void qsaNormAndRoPE256Wave64(
        float *head_ptr,
        const float *gamma,
        float eps,
        bool do_rope,
        int pos,
        int rotary_dim,
        float neg_log_theta,
        bool write_fp16_kv,
        void *kv_dst,
        int lane) noexcept
    {
        float4 v = *reinterpret_cast<const float4 *>(head_ptr + lane * 4);
        if (gamma)
        {
            float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
            for (int off = 32; off > 0; off >>= 1)
                sq += __shfl_xor(sq, off);
            const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
            const float4 g = *reinterpret_cast<const float4 *>(gamma + lane * 4);
            v.x = v.x * inv_rms * g.x;
            v.y = v.y * inv_rms * g.y;
            v.z = v.z * inv_rms * g.z;
            v.w = v.w * inv_rms * g.w;
        }
        if (do_rope)
        {
            const int half_rotary = rotary_dim >> 1;
            const int half_lanes = half_rotary >> 2;
            const bool in_rot = (lane < 2 * half_lanes);
            const bool is_low = (lane < half_lanes);
            const int partner_lane = in_rot ? (is_low ? (lane + half_lanes) : (lane - half_lanes)) : lane;
            const float4 pv = make_float4(
                __shfl(v.x, partner_lane, 64),
                __shfl(v.y, partner_lane, 64),
                __shfl(v.z, partner_lane, 64),
                __shfl(v.w, partner_lane, 64));
            if (in_rot)
            {
                const int pair_base = (is_low ? lane : (lane - half_lanes)) * 4;
                const float vals[4] = {v.x, v.y, v.z, v.w};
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
        *reinterpret_cast<float4 *>(head_ptr + lane * 4) = v;
        if (write_fp16_kv)
        {
            auto *dst_h2 = reinterpret_cast<uint2 *>(kv_dst) + lane;
            *dst_h2 = make_uint2(packHalf2BitsExact(v.x, v.y), packHalf2BitsExact(v.z, v.w));
        }
    }
#else
    /** @brief Portable wave32 (gfx1100) 8-head/CTA exact 0-ULP 256-dim RMSNorm + optional RoPE. */
    __device__ __forceinline__ void qsaNormAndRoPE256Slot(
        bool active,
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
        void *kv_dst,
        int lane) noexcept
    {
        float4 v{};
        if (active)
        {
            v = *reinterpret_cast<const float4 *>(head_ptr + lane * 4);
            if (gamma)
            {
                float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sq += __shfl_xor(sq, off, 32);
                if ((lane & 31) == 0)
                    lds_sq[lane >> 5] = sq;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (active)
        {
            if (gamma)
            {
                const float total_sq = lds_sq[0] + lds_sq[1];
                const float inv_rms = rsqrtf(total_sq * (1.0f / 256.0f) + eps);
                const float4 g = *reinterpret_cast<const float4 *>(gamma + lane * 4);
                v.x = v.x * inv_rms * g.x;
                v.y = v.y * inv_rms * g.y;
                v.z = v.z * inv_rms * g.z;
                v.w = v.w * inv_rms * g.w;
            }
            if (do_rope)
                *reinterpret_cast<float4 *>(lds_head + lane * 4) = v;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (active)
        {
            if (do_rope)
            {
                const int half_rotary = rotary_dim >> 1;
                const int half_lanes = half_rotary >> 2;
                if (lane < 2 * half_lanes)
                {
                    const bool is_low = (lane < half_lanes);
                    const int partner_lane = is_low ? (lane + half_lanes) : (lane - half_lanes);
                    const float4 pv = *reinterpret_cast<const float4 *>(lds_head + partner_lane * 4);
                    const int pair_base = (is_low ? lane : (lane - half_lanes)) * 4;
                    const float vals[4] = {v.x, v.y, v.z, v.w};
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
            *reinterpret_cast<float4 *>(head_ptr + lane * 4) = v;
            if (write_fp16_kv)
            {
                auto *dst_h2 = reinterpret_cast<uint2 *>(kv_dst) + lane;
                *dst_h2 = make_uint2(packHalf2BitsExact(v.x, v.y), packHalf2BitsExact(v.z, v.w));
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
#endif

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative QSA Pre-Attention
     *        (and Dense FA MTP0_rope) megakernel.
     */
    template <int HcCB, int QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPre1024Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "1024-thread fast QSA Pre requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB>, "1024-thread fast QSA Pre requires fast QKV codebook");

        __shared__ VerifierQSA1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;

        // =====================================================================
        // Step 0: Exact prepareReplay + snapshotPrior on CTA 0 (runs even for live == 0!)
        // =====================================================================
        if (inv.has_qsa_indexer && bid == 0)
        {
            const int prefix0 = __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens);
            const int ring_head0 = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
            const int cap0 = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
            const int first_pos = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;
            if (ring_head0 < 0 || ring_head0 >= cap0 || prefix0 < 0 || prefix0 > cap0 ||
                live < 0 || live > inv.row_capacity ||
                static_cast<long long>(prefix0) + live > cap0 ||
                first_pos < prefix0 ||
                static_cast<long long>(first_pos) + live > 0x7fffffffLL)
            {
                __builtin_trap();
            }
            const int origin = (ring_head0 >= prefix0) ? (ring_head0 - prefix0) : (ring_head0 - prefix0 + cap0);
            if (tid == 0)
                *inv.replay_out = {prefix0, live, first_pos - prefix0};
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
                    inv.row_params_out[tid] = {prefix0 + tid + 1, cap0, first_pos + tid, 0, origin, cap0};
                }
            }
            if (inv.has_snapshot_prior)
            {
                const int prior_rows = live ? (prefix0 % 4) : 0;
                if (tid < 128)
                {
                    for (int r = 0; r < prior_rows; ++r)
                        inv.transaction_prior->partial[r * 128 + tid] = inv.accepted_partial[r * 128 + tid];
                }
                if (tid == 0)
                {
                    inv.transaction_prior->replay = {prefix0, live, first_pos - prefix0};
                    inv.transaction_prior->row_capacity = inv.row_capacity;
                    *inv.prior_traffic = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                    addWorkCounterChecked1024(
                        inv.prior_work_counters.control, inv.prior_work_counters.words,
                        qwen4exp::QwenSparseWorkCounter::PriorHeader, 16u);
                    addWorkCounterChecked1024(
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
        if (live == 0)
            return;

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: 60x1024 Exact 0-ULP HC Prefix -> mixed_out + mixed_q8/meta
        // =====================================================================
        executeVerifierHCPrefix1024Q8<true, false>(
            inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // =====================================================================
        // Phase 4: Zero-Duplicate-Quarter-Wave Balanced-Col slc-Only Wq/Wk/Wv (SGPR Act Broadcast!)
        //          + 4-Team 8-Row BF16 qsa_key/query
        // =====================================================================
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
        bool p4_wrote = true;
        {
            const bool run_key = inv.has_qsa_indexer;
            const bool run_query =
                inv.has_qsa_indexer && inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
            const int t_key_f = run_key ? 32 : 0;
            const int t_qry_f = run_query ? 128 : 0;
            const int t_bf = t_key_f + t_qry_f;

            const int n_tot = wq_n + 2 * kv_stride;
            constexpr int kMaxChunk = (QkvCB == 19) ? kBalancedMaxChunkColsQ8 : kBalancedMaxChunkColsQuant;
            int c_begin = (bid * n_tot) / gdim;
            int c_end = ((bid + 1) * n_tot) / gdim;
            if (gdim >= 3 && wq_n > 0 && kv_stride > 0)
            {
                // Matrix-aligned CTA split eliminates boundary-straddling chunks (e.g. 44 Q + 8 K + 8 V, or 54 Q + 3 K + 3 V)!
                int kv_ctas = (gdim * kv_stride + n_tot - 1) / n_tot;
                if (kv_ctas < 1) kv_ctas = 1;
                if (kv_ctas * 2 >= gdim) kv_ctas = (gdim - 1) >> 1;
                const int q_ctas = gdim - 2 * kv_ctas;
                if (bid < q_ctas)
                {
                    c_begin = (bid * wq_n) / q_ctas;
                    c_end = ((bid + 1) * wq_n) / q_ctas;
                }
                else if (bid < q_ctas + kv_ctas)
                {
                    const int kb = bid - q_ctas;
                    c_begin = wq_n + (kb * kv_stride) / kv_ctas;
                    c_end = wq_n + ((kb + 1) * kv_stride) / kv_ctas;
                }
                else
                {
                    const int vb = bid - q_ctas - kv_ctas;
                    c_begin = wq_n + kv_stride + (vb * kv_stride) / kv_ctas;
                    c_end = wq_n + kv_stride + ((vb + 1) * kv_stride) / kv_ctas;
                }
            }
            p4_wrote = (c_begin < c_end) || (t_bf > 0);
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            if (live == 1)
            {
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, 1, H, lds_raw, lds_q8, lds_meta);
                const int t_q = (wq_n + 63) >> 6;
                const int t_kv = (kv_stride + 63) >> 6;
                const int t_tot = t_q + 2 * t_kv;
                p4_wrote = (bid < t_tot) || (t_bf > 0);
#pragma unroll 1
                for (int t = bid; t < t_tot; t += gdim)
                {
                    const bool is_q = (t < t_q);
                    const bool is_k = (!is_q && t < t_q + t_kv);
                    const int local_t = is_q ? t : (is_k ? (t - t_q) : (t - t_q - t_kv));
                    const int my_n = is_q ? wq_n : kv_stride;
                    const auto up = fast_cb::hoistUniformPlanes(
                        is_q ? inv.wq.quantised : (is_k ? inv.wk.quantised : inv.wv.quantised),
                        static_cast<std::uint32_t>(my_n));
                    const int kp = is_q ? inv.wq.k_partitions : (is_k ? inv.wk.k_partitions : inv.wv.k_partitions);
                    const QSAQkvStore1024 st{
                        is_q ? inv.Q_out : (is_k ? inv.K_out : inv.V_out),
                        inv.fa_gate_out,
                        is_q ? q_stride : kv_stride,
                        is_q};
                    denseQuantisedProjSingleRow64Tile1024<QkvCB>(
                        up, kp, 0, local_t * 64, my_n, H, lds_q8, lds_meta, decoder, lds_fold, st);
                    if (t + gdim < t_tot)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else if (c_begin < c_end)
            {
                const int r_step = stageMaxRows1024(H);
#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += r_step)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < r_step) ? (live - r_base) : r_step);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, r_base, r_cnt, H, lds_raw, lds_q8, lds_meta);
                    int c_cur = c_begin;
#pragma unroll 1
                    while (c_cur < c_end)
                    {
                        const bool is_q = (c_cur < wq_n);
                        const bool is_k = (!is_q && c_cur < wq_n + kv_stride);
                        const int m_base = is_q ? 0 : (is_k ? wq_n : (wq_n + kv_stride));
                        const int m_end = is_q ? wq_n : (is_k ? (wq_n + kv_stride) : n_tot);
                        const int my_n = is_q ? wq_n : kv_stride;
                        const int seg_end = (c_end < m_end) ? c_end : m_end;
                        const int seg_len = seg_end - c_cur;
                        const int n_sub = (seg_len + kMaxChunk - 1) / kMaxChunk;
                        const int step = (seg_len + n_sub - 1) / n_sub;
                        const auto up = fast_cb::hoistUniformPlanes(
                            is_q ? inv.wq.quantised : (is_k ? inv.wk.quantised : inv.wv.quantised),
                            static_cast<std::uint32_t>(my_n));
                        const int kp = is_q ? inv.wq.k_partitions : (is_k ? inv.wk.k_partitions : inv.wv.k_partitions);
                        const QSAQkvStore1024 st{
                            is_q ? inv.Q_out : (is_k ? inv.K_out : inv.V_out),
                            inv.fa_gate_out,
                            is_q ? q_stride : kv_stride,
                            is_q};
#pragma unroll 1
                        for (int sc = c_cur; sc < seg_end; sc += step)
                        {
                            const int chunk_n = (seg_end - sc < step) ? (seg_end - sc) : step;
                            denseQuantisedProjStagedChunk1024<QkvCB>(
                                up, kp, sc - m_base, chunk_n, r_base, r_cnt, H,
                                lds_q8, lds_meta, decoder, lds_fold, st);
                            if (sc + step < seg_end || seg_end < c_end)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                        c_cur = seg_end;
                    }
                    if (r_base + r_step < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            if (t_bf > 0)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
                const int t256 = tid & 255;
                float *team_lds = shared.prefix + team4 * 256;
                for (int bt = bid; bt < t_bf; bt += gdim)
                {
                    const bool is_key = (bt < t_key_f);
                    const auto &op = is_key ? inv.qsa_key : inv.qsa_query;
                    float *dst = is_key ? inv.raw_key_out : inv.query_out;
                    const int n_cols = is_key ? 128 : 512;
                    const int local_t = is_key ? bt : (bt - t_key_f);
                    const int c0 = local_t * 4;
                    if (__builtin_expect(op.encoding == WeightEncoding::BF16 && H == 2560, 1))
                    {
                        floatingProj4Cols8RowsBF161024(
                            op.floating_weights, n_cols, c0, live, inv.hc.mixed_out, dst, shared.prefix);
                    }
                    else
                    {
                        for (int r = 0; r < live; ++r)
                        {
                            floatingProj4TeamsTask1024(
                                op, r, c0 + team4, (c0 + team4 < n_cols),
                                inv.hc.mixed_out, dst, team_lds, t256);
                            if (r + 1 < live)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    if (bt + gdim < t_bf)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, p4_wrote);

        // =====================================================================
        // Phase 5: 60-CU-Wide Q/K RMSNorm + RoPE + FP16 KV Append + RetainCandidates
        // =====================================================================
        {
            const int total_q_heads = live * inv.local_q_heads;
            const int total_kv_heads = live * inv.local_kv_heads;
            const int total_heads = total_q_heads + total_kv_heads;
#if defined(__GFX9__)
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6); // 0..15
            const int lane = tid & 63;
            for (int base = 0; base < total_heads; base += gdim * 16)
            {
                const int task = base + wave * gdim + bid;
                if (task < total_heads)
                {
                    if (task < total_q_heads)
                    {
                        const int row = task / inv.local_q_heads;
                        const int h = task - row * inv.local_q_heads;
                        const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        float *q_head = inv.Q_out +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                        static_cast<std::size_t>(h) * 256u;
                        qsaNormAndRoPE256Wave64(
                            q_head, inv.q_norm_gamma, inv.qk_norm_eps,
                            true, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            false, nullptr, lane);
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
                            const int ring_head = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
                            const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                            const int slot = (ring_head + row) % cap;
                            kv_off =
                                static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                                static_cast<std::size_t>(kh) * inv.kv_head_stride_bytes;
                        }
                        float *k_head = inv.K_out +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                        static_cast<std::size_t>(kh) * 256u;
                        qsaNormAndRoPE256Wave64(
                            k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                            !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            write_kv, write_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                            lane);
                        if (write_kv)
                        {
                            const float *v_head = inv.V_out +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                                  static_cast<std::size_t>(kh) * 256u;
                            const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                            auto *dst_v2 = reinterpret_cast<uint2 *>(
                                               static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                           lane;
                            *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                        }
                    }
                }
            }
#else
            const int hslot = tid >> 6; // 0..15 (only 0..7 active for 8-head LDS)
            const int lane = tid & 63;
            for (int base = 0; base < total_heads; base += gdim * 8)
            {
                const int task = base + hslot * gdim + bid;
                const bool active = (hslot < 8) && (task < total_heads);
                const bool is_q = active && (task < total_q_heads);
                float *head_ptr = nullptr;
                const float *gamma = nullptr;
                bool do_rope = false;
                int pos = 0;
                bool write_kv = false;
                std::size_t kv_off = 0u;
                int kv_row = 0, kv_kh = 0;
                if (active)
                {
                    if (is_q)
                    {
                        const int row = task / inv.local_q_heads;
                        const int h = task - row * inv.local_q_heads;
                        pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        head_ptr = inv.Q_out +
                                   static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                   static_cast<std::size_t>(h) * 256u;
                        gamma = inv.q_norm_gamma;
                        do_rope = true;
                    }
                    else
                    {
                        const int kv_task = task - total_q_heads;
                        kv_row = kv_task / inv.local_kv_heads;
                        kv_kh = kv_task - kv_row * inv.local_kv_heads;
                        pos = inv.position_ids_device ? inv.position_ids_device[kv_row] : (inv.first_position + kv_row);
                        write_kv = inv.has_qsa_indexer;
                        if (write_kv)
                        {
                            const int ring_head = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
                            const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                            const int slot = (ring_head + kv_row) % cap;
                            kv_off =
                                static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                                static_cast<std::size_t>(kv_kh) * inv.kv_head_stride_bytes;
                        }
                        head_ptr = inv.K_out +
                                   static_cast<std::size_t>(kv_row) * static_cast<std::size_t>(kv_stride) +
                                   static_cast<std::size_t>(kv_kh) * 256u;
                        gamma = inv.k_norm_gamma;
                        do_rope = !inv.skip_k_rope;
                    }
                }
                const int safe_slot = (hslot < 8) ? hslot : 0;
                qsaNormAndRoPE256Slot(
                    active, head_ptr, gamma, inv.qk_norm_eps,
                    do_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                    shared.norm.head_buf[safe_slot], shared.norm.sg_sq[safe_slot],
                    write_kv, write_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                    lane);
                if (active && !is_q && write_kv)
                {
                    const float *v_head = inv.V_out +
                                          static_cast<std::size_t>(kv_row) * static_cast<std::size_t>(kv_stride) +
                                          static_cast<std::size_t>(kv_kh) * 256u;
                    const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                    auto *dst_v2 = reinterpret_cast<uint2 *>(
                                       static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                   lane;
                    *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                }
            }
#endif
        }

        if (inv.has_retain_candidates)
        {
            const int total_floats = live * 128;
            for (int idx = bid * kThreads1024 + tid; idx < total_floats; idx += gdim * kThreads1024)
                inv.retained_raw_key_out[idx] = inv.raw_key_out[idx];
            if (bid == 0 && tid == 0)
            {
                const std::uint64_t bytes = static_cast<std::uint64_t>(total_floats) * sizeof(float);
                if (inv.retained_copied_bytes)
                    *inv.retained_copied_bytes = bytes;
                addWorkCounterChecked1024(
                    inv.retain_work_counters.control, inv.retain_work_counters.words,
                    qwen4exp::QwenSparseWorkCounter::CandidatePayload, bytes);
            }
        }
    }

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative QSA Post-Attention
     *        megakernel: exact sigmoid fa_gate * attn + SingleQ8 -> 1.00x-HBM2 slc-only Wo projection.
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPost1024Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(fast_cb::kHasFastPath<WoCB>, "1024-thread fast QSA Post requires fast Wo codebook");
        __shared__ alignas(64) std::uint8_t lds_raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B <= 64 KB (1 CTA/CU)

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
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phase 1: 60-CU-Balanced sigmoid(fa_gate) * attn + SingleQ8
        // =====================================================================
        {
            const int blocks_per_row = F >> 5;
            const int total_blocks = live * blocks_per_row;
            const int sg = tid >> 5;
            const int lane = tid & 31;
            for (int base = 0; base < total_blocks; base += gdim * 32)
            {
                const int blk = base + sg * gdim + bid;
                if (blk < total_blocks)
                {
                    const std::size_t elem = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(lane);
                    const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
                    const float gated = sig * inv.attn_in_out[elem];
                    inv.attn_in_out[elem] = gated;
                    quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk));
                }
            }
            gridBarrier1024(bar, grid_size, barrier_phase, bid < total_blocks);
        }

        // =====================================================================
        // Phase 2: 1024B/Wave Contiguous Q8_0 / Quant Wo [H, F]
        // =====================================================================
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        const int c_begin = (bid * H) / gdim;
        const int c_end = ((bid + 1) * H) / gdim;
        const int my_cols = c_end - c_begin;
        if (live == 1 && my_cols > 0)
        {
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(attn_q8, attn_meta, 0, 1, F, lds_raw, lds_q8, lds_meta);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            // 60-CTA balanced 1-pass 64-col `M=1 Wo` (all 60/60 CUs active vs 40/60 tiles!).
            const int n_sub = (my_cols + 63) >> 6;
            const int step = (my_cols + n_sub - 1) / n_sub;
#pragma unroll 1
            for (int sc = c_begin; sc < c_end; sc += step)
            {
                const int end_c = (c_end < sc + step) ? c_end : (sc + step);
                denseQuantisedProjSingleRow64Tile1024<WoCB>(
                    up_wo, inv.wo.k_partitions, 0, sc, end_c, F,
                    lds_q8, lds_meta, decoder, lds_fold, st);
                if (sc + step < c_end)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        else if (live > 1 && my_cols > 0)
        {
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            const int max_chunk = denseBalancedMaxChunkCols<WoCB>(F, inv.wo.k_partitions);
            const int n_sub = (my_cols + max_chunk - 1) / max_chunk;
            const int step = (my_cols + n_sub - 1) / n_sub;
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            const int r_step = stageMaxRows1024(F);
#pragma unroll 1
            for (int r_base = 0; r_base < live; r_base += r_step)
            {
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live - r_base < r_step) ? (live - r_base) : r_step);
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(attn_q8, attn_meta, r_base, r_cnt, F, lds_raw, lds_q8, lds_meta);
#pragma unroll 1
                for (int sc = c_begin; sc < c_end; sc += step)
                {
                    const int chunk_n = (c_end - sc < step) ? (c_end - sc) : step;
                    denseQuantisedProjStagedChunk1024<WoCB>(
                        up_wo, inv.wo.k_partitions, sc, chunk_n, r_base, r_cnt, F,
                        lds_q8, lds_meta, decoder, lds_fold, st);
                    if (sc + step < c_end)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                if (r_base + r_step < live)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
    }

    /**
     * @brief L1I-compact (<= 32 KB), 4-barrier, 1.000x-HBM2 `glc|slc` MI50 QSA Pre megakernel for
     *        canonical grouped verification (`M <= 8`, `H = 2560`, `R = 320`, `gdim = 60`, `BF16` indexer).
     */
    template <int HcCB, int QkvCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPreCompact8Kernel(GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcCB == 19, "Compact8 QSA Pre requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB>, "Compact8 QSA Pre requires fast QKV codebook");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        __shared__ VerifierQSA1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        // Step 0: exact prepareReplay + snapshotPrior on CTA 0 (runs even for live == 0).
        // Phase-local volatile AS4 kernarg reads prevent LLVM from keeping Step-0/Phase-5 SGPRs
        // live across Phases 1..4 (eliminates prologue SGPR spills across QSA Pre!).
        if (__builtin_expect(bid == 0, 0))
        {
            using Inv = GroupedVerifierQSAPreInvocation;
            const auto *d_cached0 = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_cached_tokens)>();
            const auto *d_ring0 = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, d_ring_head)>();
            const int cap0 = __builtin_amdgcn_readfirstlane(
                phaseKernargField<Inv, int, offsetof(Inv, kv_token_capacity)>());
            const int row_cap0 = __builtin_amdgcn_readfirstlane(
                phaseKernargField<Inv, int, offsetof(Inv, row_capacity)>());
            const auto *pos_dev0 = phaseKernargField<Inv, const std::int32_t *, offsetof(Inv, position_ids_device)>();
            const int first_pos0 = phaseKernargField<Inv, int, offsetof(Inv, first_position)>();
            const int prefix0 = __builtin_amdgcn_readfirstlane(*d_cached0);
            const int ring_head0 = __builtin_amdgcn_readfirstlane(*d_ring0);
            const int first_pos = pos_dev0 ? pos_dev0[0] : first_pos0;
            if (ring_head0 < 0 || ring_head0 >= cap0 || prefix0 < 0 || prefix0 > cap0 ||
                live < 0 || live > row_cap0 ||
                static_cast<long long>(prefix0) + live > cap0 ||
                first_pos < prefix0 ||
                static_cast<long long>(first_pos) + live > 0x7fffffffLL)
            {
                __builtin_trap();
            }
            const int origin = (ring_head0 >= prefix0) ? (ring_head0 - prefix0) : (ring_head0 - prefix0 + cap0);
            if (tid == 0)
            {
                auto *replay_out0 = phaseKernargField<Inv, qwen4exp::QwenSparseReplay *, offsetof(Inv, replay_out)>();
                *replay_out0 = {prefix0, live, first_pos - prefix0};
            }
            if (tid < row_cap0)
            {
                auto *rp_out0 = phaseKernargField<Inv, attention::AttentionDeviceParams *, offsetof(Inv, row_params_out)>();
                if (tid >= live)
                {
                    rp_out0[tid] = {};
                }
                else
                {
                    if (pos_dev0 && pos_dev0[tid] != first_pos + tid)
                        __builtin_trap();
                    rp_out0[tid] = {prefix0 + tid + 1, cap0, first_pos + tid, 0, origin, cap0};
                }
            }
            if (phaseKernargField<Inv, bool, offsetof(Inv, has_snapshot_prior)>())
            {
                const int prior_rows = live ? (prefix0 % 4) : 0;
                auto *tx_prior0 = phaseKernargField<
                    Inv, qwen4exp::QwenSparseTransactionPrior *, offsetof(Inv, transaction_prior)>();
                if (tid < 128)
                {
                    const auto *acc_part0 = phaseKernargField<Inv, const float *, offsetof(Inv, accepted_partial)>();
                    for (int r = 0; r < prior_rows; ++r)
                        tx_prior0->partial[r * 128 + tid] = acc_part0[r * 128 + tid];
                }
                if (tid == 0)
                {
                    tx_prior0->replay = {prefix0, live, first_pos - prefix0};
                    tx_prior0->row_capacity = row_cap0;
                    auto *pt0 = phaseKernargField<Inv, qwen4exp::QwenSparsePriorTraffic *, offsetof(Inv, prior_traffic)>();
                    *pt0 = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                    const auto pwc_ctrl = phaseKernargField<
                        Inv, decltype(qwen4exp::QwenSparseWorkCounterRow::control),
                        offsetof(Inv, prior_work_counters) + offsetof(qwen4exp::QwenSparseWorkCounterRow, control)>();
                    const auto pwc_words = phaseKernargField<
                        Inv, decltype(qwen4exp::QwenSparseWorkCounterRow::words),
                        offsetof(Inv, prior_work_counters) + offsetof(qwen4exp::QwenSparseWorkCounterRow, words)>();
                    addWorkCounterChecked1024(pwc_ctrl, pwc_words, qwen4exp::QwenSparseWorkCounter::PriorHeader, 16u);
                    addWorkCounterChecked1024(
                        pwc_ctrl, pwc_words, qwen4exp::QwenSparseWorkCounter::PriorPayload,
                        static_cast<std::uint64_t>(prior_rows) * 128u * sizeof(float));
                }
            }
            if (live == 0 && phaseKernargField<Inv, bool, offsetof(Inv, has_retain_candidates)>() && tid == 0)
            {
                auto *ret_bytes0 = phaseKernargField<Inv, std::uint64_t *, offsetof(Inv, retained_copied_bytes)>();
                if (ret_bytes0)
                    *ret_bytes0 = 0u;
            }
        }
        if (live == 0)
            return;

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
        constexpr bool kNeedsIQ = (QkvCB == 12 || QkvCB == 13);
        const NativeEmbeddingIQTables empty_iq{};
        rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
        unsigned barrier_phase = 0u;

        // Phases 1-3: 100%-0-ULP Compact8 HC Prefix -> mixed_out + mixed_q8
        //             (FP32 Injection deferred to Phase 5 idle waves 4..7 -> 0 us critical path!)
        executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // Phase 4: Single-Pass 2x8w (120 groups, ZERO seam crossing!) Wq/Wk/Wv + Compact8 BF16 Indexer
        const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);

            bool used_fast_4096 = false;
            if constexpr (QkvCB == 19 || QkvCB == 8)
            {
                if (__builtin_expect(
                        wq_n == 3072 && kv_stride == 512 &&
                        inv.wq.k_partitions == 16 && inv.wk.k_partitions == 16 && inv.wv.k_partitions == 16, 1))
                {
                    const bool p1_is_q = (bid < 48);
                    const bool p1_is_k = (!p1_is_q && bid < 56);
                    const int p1_c0 = p1_is_q ? (bid << 6) : (p1_is_k ? ((bid - 48) << 6) : ((bid - 56) << 6));
                    fast_cb::UniformMatrixPlanes up_p1{};
                    if (p1_is_q)
                        up_p1 = fast_cb::hoistUniformPlanes(inv.wq.quantised, 3072u);
                    else if (p1_is_k)
                        up_p1 = fast_cb::hoistUniformPlanes(inv.wk.quantised, 512u);
                    else
                        up_p1 = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                    const auto up_p2 = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                    auto st_p1 = [&](int row, int col, float val) __attribute__((always_inline)) {
                        if (p1_is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t dst_off =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                static_cast<std::size_t>(head) * 256u +
                                static_cast<std::size_t>(local & 255);
                            if (local < 256)
                                inv.Q_out[dst_off] = val;
                            else
                                inv.fa_gate_out[dst_off] = val;
                        }
                        else
                        {
                            float *dst = p1_is_k ? inv.K_out : inv.V_out;
                            dst[static_cast<std::size_t>(row) * 512u + static_cast<std::size_t>(col)] = val;
                        }
                    };
                    auto st_p2 = [&](int row, int col, float val) __attribute__((always_inline)) {
                        inv.V_out[static_cast<std::size_t>(row) * 512u + static_cast<std::size_t>(col)] = val;
                    };
                    denseQuantisedProj1x16Full64Pack2w<QkvCB>(
                        up_p1, p1_c0, st_p1,
                        up_p2, 256, 256, st_p2,
                        live, lds_q8, lds_meta, lds_fold);
                    used_fast_4096 = true;
                }
            }
            if (!used_fast_4096)
            {
                const int n_tot = wq_n + (kv_stride << 1);
                const int g_q_est = __builtin_amdgcn_readfirstlane((120 * wq_n + (n_tot >> 1)) / n_tot);
                const int g_kv = __builtin_amdgcn_readfirstlane((120 - g_q_est) >> 1);
                const int g_q = 120 - (g_kv << 1);

                const int grp = __builtin_amdgcn_readfirstlane(wave >> 3); // 0..1
                const int my_gid = (bid << 1) | grp;
                const bool is_q = (my_gid < g_q);
                const bool is_k = (!is_q && my_gid < g_q + g_kv);
                const int my_n = is_q ? wq_n : kv_stride;
                const int local_g = is_q ? my_gid : (is_k ? (my_gid - g_q) : (my_gid - g_q - g_kv));
                const int g_den = is_q ? g_q : g_kv;
                const int c0 = __builtin_amdgcn_readfirstlane((local_g * my_n) / g_den);
                const int c1 = __builtin_amdgcn_readfirstlane(((local_g + 1) * my_n) / g_den);
                fast_cb::UniformMatrixPlanes up{};
                int kp = 1;
                if (is_q)
                {
                    up = fast_cb::hoistUniformPlanes(inv.wq.quantised, static_cast<std::uint32_t>(my_n));
                    kp = __builtin_amdgcn_readfirstlane(inv.wq.k_partitions);
                }
                else if (is_k)
                {
                    up = fast_cb::hoistUniformPlanes(inv.wk.quantised, static_cast<std::uint32_t>(my_n));
                    kp = __builtin_amdgcn_readfirstlane(inv.wk.k_partitions);
                }
                else
                {
                    up = fast_cb::hoistUniformPlanes(inv.wv.quantised, static_cast<std::uint32_t>(my_n));
                    kp = __builtin_amdgcn_readfirstlane(inv.wv.k_partitions);
                }
                auto store_qkv = [&](int row, int col, float val) __attribute__((always_inline)) {
                    if (is_q)
                    {
                        const int head = col >> 9;
                        const int local = col & 511;
                        const std::size_t dst_off =
                            static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                            static_cast<std::size_t>(head) * 256u +
                            static_cast<std::size_t>(local & 255);
                        if (local < 256)
                            inv.Q_out[dst_off] = val;
                        else
                            inv.fa_gate_out[dst_off] = val;
                    }
                    else
                    {
                        float *dst = is_k ? inv.K_out : inv.V_out;
                        dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                            static_cast<std::size_t>(col)] = val;
                    }
                };
                denseQuantisedProj2x8Compact8<QkvCB>(
                    up, kp, c0, c1 - c0, live, H, lds_q8, lds_meta, decoder, lds_fold, store_qkv);
            }

            const bool run_query =
                inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
            const int t_bf = 32 + (run_query ? 128 : 0);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            for (int bt = bid; bt < t_bf; bt += kGrid)
            {
                const bool is_key = (bt < 32);
                const void *fw = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                float *dst = is_key ? inv.raw_key_out : inv.query_out;
                const int n_cols = is_key ? 128 : 512;
                const int c0 = (is_key ? bt : (bt - 32)) << 2;
                floatingProj4Cols8RowsBF16Compact8(fw, n_cols, c0, live, inv.hc.mixed_out, dst, shared.prefix);
                if (bt + kGrid < t_bf)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        if (tid == 0)
            reinterpret_cast<std::uint32_t *>(shared.prefix + 256)[0] = 0u;
        gridBarrier1024<false>(hc_sc.bar, kGrid, barrier_phase, true);

        // Phase 5: 60-CU-Wide Wave64 Q/K RMSNorm + RoPE + FP16 KV Append + RetainCandidates
        //          + 100%-Overlapped Deferred 4-Wave FP32 Injection on idle waves 4..7!
        runDeferredFP32Injection4Wave1024(inv.hc, live, shared.prefix);
        {
            const int total_q_heads = live * inv.local_q_heads;
            const int total_kv_heads = live * inv.local_kv_heads;
            const int total_heads = total_q_heads + total_kv_heads;
            const int ring_head = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
            const int kv_cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
            for (int base = 0; base < total_heads; base += kGrid * 16)
            {
                const int task = base + wave * kGrid + bid;
                if (task < total_heads)
                {
                    if (task < total_q_heads)
                    {
                        const int row = task / inv.local_q_heads;
                        const int h = task - row * inv.local_q_heads;
                        const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        float *q_head = inv.Q_out +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(q_stride) +
                                        static_cast<std::size_t>(h) * 256u;
                        qsaNormAndRoPE256Wave64(
                            q_head, inv.q_norm_gamma, inv.qk_norm_eps,
                            true, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            false, nullptr, lane);
                    }
                    else
                    {
                        const int kv_task = task - total_q_heads;
                        const int row = kv_task / inv.local_kv_heads;
                        const int kh = kv_task - row * inv.local_kv_heads;
                        const int pos = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                        const int slot = (ring_head + row) % kv_cap;
                        const std::size_t kv_off =
                            static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                            static_cast<std::size_t>(kh) * inv.kv_head_stride_bytes;
                        float *k_head = inv.K_out +
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                        static_cast<std::size_t>(kh) * 256u;
                        qsaNormAndRoPE256Wave64(
                            k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                            !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            true, static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off, lane);
                        const float *v_head = inv.V_out +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                              static_cast<std::size_t>(kh) * 256u;
                        const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                        auto *dst_v2 = reinterpret_cast<uint2 *>(
                                           static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                       lane;
                        *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                    }
                }
            }
        }

        if (inv.has_retain_candidates)
        {
            const int total_floats = live * 128;
            for (int idx = bid * kThreads1024 + tid; idx < total_floats; idx += kGrid * kThreads1024)
                inv.retained_raw_key_out[idx] = inv.raw_key_out[idx];
            if (bid == 0 && tid == 0)
            {
                const std::uint64_t bytes = static_cast<std::uint64_t>(total_floats) * sizeof(float);
                if (inv.retained_copied_bytes)
                    *inv.retained_copied_bytes = bytes;
                addWorkCounterChecked1024(
                    inv.retain_work_counters.control, inv.retain_work_counters.words,
                    qwen4exp::QwenSparseWorkCounter::CandidatePayload, bytes);
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-compact, 1.000x-HBM2 `glc|slc` MI50 QSA Post megakernel (`M <= 8`, `H = 2560`, `F <= 2560`, `gdim = 60`).
     */
    template <int WoCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPostCompact8Kernel(GroupedVerifierQSAPostInvocation inv)
    {
        static_assert(fast_cb::kHasFastPath<WoCB>, "Compact8 QSA Post requires fast Wo codebook");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int kGrid = 60;
        __shared__ alignas(64) std::uint8_t lds_raw[kPrefix1024LdsFloats * sizeof(float)];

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
        const int bid = static_cast<int>(blockIdx.x);
        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        unsigned barrier_phase = 0u;

        // Phase 1: 60-CU-Balanced sigmoid(fa_gate) * attn + SingleQ8
        {
            const int total_blocks = live * (F >> 5);
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int base = 0; base < total_blocks; base += kGrid * 32)
            {
                const int blk = base + sg * kGrid + bid;
                if (blk < total_blocks)
                {
                    const std::size_t elem = static_cast<std::size_t>(blk) * 32u + static_cast<std::size_t>(wl);
                    const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
                    const float gated = sig * inv.attn_in_out[elem];
                    inv.attn_in_out[elem] = gated;
                    quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk));
                }
            }
            gridBarrier1024<false>(bar, kGrid, barrier_phase, bid < total_blocks);
        }

        // Phase 2: Single-Pass 1x16w Balanced 42..43 col/CTA Wo [2560, F]
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            constexpr bool kNeedsIQ = (WoCB == 12 || WoCB == 13);
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
            const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(attn_q8, attn_meta, 0, live, F, lds_raw, lds_q8, lds_meta);
            denseQuantisedProj1x16Compact8<WoCB>(
                up_wo, inv.wo.k_partitions, c0, c1 - c0, live, F,
                lds_q8, lds_meta, decoder, lds_fold, st);
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    /** @brief L1D+L2-cached 128-bit raw buffer load with uniform SGPR scalar offset (`aux = 0`). */
    __device__ __forceinline__ uint4 loadBufL1D4Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
    {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0);
        return make_uint4(
            static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
            static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
    }

    /** @brief L1D+L2-cached 32-bit raw buffer load with uniform SGPR scalar offset (`aux = 0`). */
    __device__ __forceinline__ std::uint32_t loadBufL1D32Soff(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
            rsrc, static_cast<int>(voff), static_cast<int>(soff), 0));
    }

    /**
     * @brief Uniform 128-bit constant-address-space (`address_space(4)`) scalar load (`s_load_dwordx4`).
     *
     * Caller MUST execute `s_dcache_inv` after any same-kernel global writes and thread `uniform_base`
     * through an inline-asm `"+s"` operand on that barrier so LLVM cannot hoist the constant load.
     */
    __device__ __forceinline__ int4 loadConstSmemI4(
        std::uintptr_t uniform_base, std::uint32_t uniform_byte_off) noexcept
    {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const i32x4 __attribute__((address_space(4))) *>(
            uniform_base + static_cast<std::uintptr_t>(uniform_byte_off));
        const i32x4 v = *p;
        return make_int4(v[0], v[1], v[2], v[3]);
    }

    /** @brief Uniform 32-bit constant-address-space (`address_space(4)`) scalar FP32 load (`s_load_dword`). */
    __device__ __forceinline__ float loadConstSmemF32(
        std::uintptr_t uniform_base, std::uint32_t uniform_byte_off) noexcept
    {
        const auto *p = reinterpret_cast<const float __attribute__((address_space(4))) *>(
            uniform_base + static_cast<std::uintptr_t>(uniform_byte_off));
        return *p;
    }
#endif

    /**
     * @brief L1I-resident (< 20 KB) M=1 DenseFA Pre megakernel for QFN MTP0 (`blk.48`, `row_capacity == 1`,
     *        `!has_qsa_indexer`, `H = 2560`, `R = 320`, `Q8_0` HC_Down/Up/QKV, `Absent`/`Q8_0`/`FP32` injection).
     *
     * Eliminates the 60 KB grouped-verifier L1I thrash and broken 1-lane Q8 injection by running:
     *   - P1: 4-CTA BranchRMSNorm (deferred `trunk_out`/`normalized_out` across Bar 1)
     *   - P2: 15-wave 5x3 Split-P `Pipe=3` `HC_Down` (`M=1` single-row 5.9 KB LDS)
     *   - P3a: 10-CTA `down_partials` fold || 100%-parallel 16-wave `Q8_0` (or 4-wave `FP32`) Injection on CTAs 10..13
     *   - P3b: 80-block Q8-aligned 8-wave `Pipe=3` `HC_Up` + `ResidualRead` + fused register-direct `MixedQ8`
     *   - P4: 120-group (`90` Q+gate + `15` K + `15` V) continuous 10-block `Pipe=2` `QKV`
     *   - P5: 8-CTA wave-0 Q/K RMSNorm + RoPE (0-ULP bit-identical to `groupedVerifierQSAPre1024Kernel<19,19>`).
     */
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierDenseFAM1Kernel(GroupedVerifierQSAPreInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        __shared__ VerifierQSA1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
        unsigned bp = 0u;

        // Phase 1: 4-CTA Immediate-Flush BranchRMSNorm (FlushInP1)
        const bool do_norm = (bid < 4);
        if (do_norm)
        {
            const std::size_t norm_base = static_cast<std::size_t>(bid) * 2560u;
            const float *bg = fast_cb::uniformPtr(inv.hc.norm_gain + norm_base);
            float *lds_vals = shared.prefix + 256;
            auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
            float4 my_g4{};
            float4 p4{};
            if (tid < 640)
            {
                const uint4 gu = fast_cb::loadG4<false>(bg + (tid << 2));
                my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                    __uint_as_float(gu.z), __uint_as_float(gu.w));
                if (inv.hc.has_previous_write)
                {
                    const float *rb = fast_cb::uniformPtr(inv.hc.prev_write_residual + norm_base);
                    const float *bb = fast_cb::uniformPtr(inv.hc.prev_write_block);
                    const uint4 rvu = fast_cb::loadG4<false>(rb + (tid << 2));
                    const uint4 bvu = fast_cb::loadG4<false>(bb + (tid << 2));
                    const float gate = qwen4exp::branch_norm_native::residualGate(
                        __uint_as_float(__builtin_amdgcn_readfirstlane(
                            fast_cb::loadG32<false>(inv.hc.prev_write_gates + bid))));
                    p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                    p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                    p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                    p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                    reinterpret_cast<float4 *>(inv.hc.trunk_out + norm_base)[tid] = p4;
                }
                else
                {
                    const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(inv.hc.trunk_out + norm_base) + (tid << 2));
                    p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                     __uint_as_float(svu.z), __uint_as_float(svu.w));
                }
                lds_vals4[tid] = p4;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            float partial = 0.0f;
            if (tid < 256)
            {
                float v0 = lds_vals[tid + 0 * 256], v1 = lds_vals[tid + 1 * 256];
                float v2 = lds_vals[tid + 2 * 256], v3 = lds_vals[tid + 3 * 256];
                float v4 = lds_vals[tid + 4 * 256], v5 = lds_vals[tid + 5 * 256];
                float v6 = lds_vals[tid + 6 * 256], v7 = lds_vals[tid + 7 * 256];
                float v8 = lds_vals[tid + 8 * 256], v9 = lds_vals[tid + 9 * 256];
                asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3), "+v"(v4),
                                  "+v"(v5), "+v"(v6), "+v"(v7), "+v"(v8), "+v"(v9));
                partial = fmaf(v0, v0, partial); partial = fmaf(v1, v1, partial);
                partial = fmaf(v2, v2, partial); partial = fmaf(v3, v3, partial);
                partial = fmaf(v4, v4, partial); partial = fmaf(v5, v5, partial);
                partial = fmaf(v6, v6, partial); partial = fmaf(v7, v7, partial);
                partial = fmaf(v8, v8, partial); partial = fmaf(v9, v9, partial);
            }
            (void)qwen4exp::branch_norm_native::squareSum<
                qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                partial, shared.prefix, static_cast<unsigned>(tid), tid < 256);
            if (tid < 640)
            {
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                    shared.prefix[0], 2560, inv.hc.hc_eps);
                float4 n4{};
                n4.x = qwen4exp::branch_norm_native::normalizedElement(p4.x, inv_rms, my_g4.x);
                n4.y = qwen4exp::branch_norm_native::normalizedElement(p4.y, inv_rms, my_g4.y);
                n4.z = qwen4exp::branch_norm_native::normalizedElement(p4.z, inv_rms, my_g4.z);
                n4.w = qwen4exp::branch_norm_native::normalizedElement(p4.w, inv_rms, my_g4.w);
                reinterpret_cast<float4 *>(inv.hc.normalized_out + norm_base)[tid] = n4;
                quantizeQuad8LaneExact(
                    n4, hc_sc.normQ8() + norm_base + static_cast<std::size_t>(tid << 2),
                    hc_sc.normMeta(), (norm_base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
            }
        }
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, do_norm);

        // Phase 2: 15-wave 5x3 Split-P Pipe=3 S32-Scale HC_Down.
        {
            constexpr int kDownStride = 87;
            const int pc0 = __builtin_amdgcn_readfirstlane((bid * 5120) / kGrid);
            const int pc1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 5120) / kGrid);
            const int pc_cnt = pc1 - pc0;
            const int p_min = __builtin_amdgcn_readfirstlane(pc0 / 320);
            const int p_max = __builtin_amdgcn_readfirstlane((pc1 - 1) / 320);
            const int blk_base = p_min * 20;
            const int blk_cnt = (p_max - p_min + 1) * 20;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_raw);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2048u);
            float *lds_terms = reinterpret_cast<float *>(lds_raw + 2560u);
            if (tid < (blk_cnt << 1))
                lds_q8_u4[tid] = fast_cb::loadG4<false>(
                    reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.normQ8())) + (blk_base << 1) + tid);
            if (tid < blk_cnt)
                lds_sc[tid] = __uint_as_float(
                    fast_cb::loadG32<false>(&fast_cb::uniformPtr(hc_sc.normMeta())[blk_base + tid].x));
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int lc = lane >> 1;
            const int hp = lane & 1;
            const int wg = __builtin_amdgcn_readfirstlane(wave / 3);
            const int wc = __builtin_amdgcn_readfirstlane(wave % 3);
            const int pc_loc = (wc << 5) + lc;
            if (wave < 15 && pc_loc < pc_cnt)
            {
                const int pc = pc0 + pc_loc;
                const int part = pc / 320;
                const int col = pc - part * 320;
                const int b_off = (part - p_min) * 20 + (wg << 2);
                const int g_blk0 = part * 20 + (wg << 2);
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_down.quantised.scales));
                auto ld = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(g_blk0 + j) * 320u + static_cast<std::uint32_t>(col);
                    wv = loadBufL1D4Soff(r_wp, (lin << 5u) | (static_cast<std::uint32_t>(hp) << 4u));
                    const std::uint32_t s32 = loadBufL1D32Soff(r_ws, (lin & ~1u) << 1u);
                    sv = (lin & 1u) ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float acc = 0.0f;
                auto cs = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[((b_off + j) << 1) + hp];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(wv.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(wv.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(wv.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(wv.w), d);
                    const int dm = pairSumXor1Prefix(d);
                    if (hp == 0)
                    {
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            dm, __half2float(__ushort_as_half(sv)), lds_sc[b_off + j]);
                        if (wg == 0)
                            acc = device_fp32_contract::add(acc, term);
                        else
                            lds_terms[((wg << 2) + j - 3) * kDownStride + pc_loc] = term;
                    }
                };
                uint4 w0{}, w1{}, w2{};
                std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                ld(0, w0, s0); ld(1, w1, s1); ld(2, w2, s2);
                cs(0, w0, s0); ld(3, w0, s0);
                cs(1, w1, s1); cs(2, w2, s2); cs(3, w0, s0);
                if (wg == 0 && hp == 0)
                    lds_terms[pc_loc] = acc;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < pc_cnt)
            {
                const float *fp = lds_terms + tid;
                float s = fp[0];
#pragma unroll 1
                for (int k = 1; k < 17; k += 4)
                {
                    float v0 = fp[(k + 0) * kDownStride], v1 = fp[(k + 1) * kDownStride];
                    float v2 = fp[(k + 2) * kDownStride], v3 = fp[(k + 3) * kDownStride];
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    s = device_fp32_contract::add(s, v0); s = device_fp32_contract::add(s, v1);
                    s = device_fp32_contract::add(s, v2); s = device_fp32_contract::add(s, v3);
                }
                hc_sc.hcDownPartials()[pc0 + tid] = s;
            }
        }
        gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);

        // Phase 3 (ZERO Bar 3!): In-CTA L2-hot 20 KB fold + /4-SiLU + TwoTermQ8 ->
        //                        balanced 42..43 ch/CTA 4-wave 1-lane/col S32 Pipe=2 HC_Up + ResidualRead!
        //                        (Q8_0/FP32 Injection overlapped on Phase 5 free CTAs 40..43 -> 0.00 us!)
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_p = reinterpret_cast<std::int8_t *>(lds_raw);
            auto *lds_r = reinterpret_cast<std::int8_t *>(lds_raw + 320u);
            const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
            const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 320u);
            float *lds_ps = reinterpret_cast<float *>(lds_raw + 640u);
            float *lds_rs = reinterpret_cast<float *>(lds_raw + 704u);
            float *lds_logits = reinterpret_cast<float *>(lds_raw + 768u);

            const int sg0 = tid >> 5;
            const int wl0 = tid & 31;
            if (sg0 < 10)
            {
                const int col = (sg0 << 5) | wl0;
                const float *dp = fast_cb::uniformPtr(hc_sc.hcDownPartials()) + col;
                float raw = 0.0f;
#pragma unroll 1
                for (int pi = 0; pi < 16; pi += 4)
                {
                    float v0 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 0) * 320));
                    float v1 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 1) * 320));
                    float v2 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 2) * 320));
                    float v3 = __uint_as_float(fast_cb::loadG32<false>(dp + (pi + 3) * 320));
                    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                    raw = device_fp32_contract::add(raw, v0); raw = device_fp32_contract::add(raw, v1);
                    raw = device_fp32_contract::add(raw, v2); raw = device_fp32_contract::add(raw, v3);
                }
                if (bid == 0 && inv.hc.raw_down_out != nullptr)
                    inv.hc.raw_down_out[col] = raw;
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (bid == 0 && inv.hc.activated_down_out != nullptr)
                    inv.hc.activated_down_out[col] = val;
                quantizeTwoTermBlock32ToLds(val, lds_p, lds_ps, lds_r, lds_rs, sg0, wl0);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const int n_ch = ch1 - ch0; // 42 or 43 (ZERO bid%3==0 2.00x skew!)
            if (wave < 4 && lane < n_ch)
            {
                const int br = wave;
                const int col = br * H + ch0 + lane;
                const auto r_wp = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.payload));
                const auto r_ws = fast_cb::makeSlcBufferRsrc(fast_cb::uniformPtr(inv.hc.hc_up.quantised.scales));
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    w0 = loadBufL1D4Soff(r_wp, pv0, bku * (10240u << 5u));
                    w1 = loadBufL1D4Soff(r_wp, pv0 | 16u, bku * (10240u << 5u));
                    const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bku * (10240u << 1u));
                    sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float sp = 0.0f, sr = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const float wsf = __half2float(__ushort_as_half(sv));
                    const int4 pa0 = lds_p_i4[bk << 1], pa1 = lds_p_i4[(bk << 1) | 1];
                    int dp = rocm_integer_contract::signedDot4(pa0.x, static_cast<int>(w0.x), 0);
                    dp = rocm_integer_contract::signedDot4(pa0.y, static_cast<int>(w0.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.z, static_cast<int>(w0.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa0.w, static_cast<int>(w0.w), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.x, static_cast<int>(w1.x), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.y, static_cast<int>(w1.y), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.z, static_cast<int>(w1.z), dp);
                    dp = rocm_integer_contract::signedDot4(pa1.w, static_cast<int>(w1.w), dp);
                    sp = device_fp32_contract::add(sp, device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[bk]));
                    const int4 ra0 = lds_r_i4[bk << 1], ra1 = lds_r_i4[(bk << 1) | 1];
                    int dq = rocm_integer_contract::signedDot4(ra0.x, static_cast<int>(w0.x), 0);
                    dq = rocm_integer_contract::signedDot4(ra0.y, static_cast<int>(w0.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.z, static_cast<int>(w0.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra0.w, static_cast<int>(w0.w), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.x, static_cast<int>(w1.x), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.y, static_cast<int>(w1.y), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.z, static_cast<int>(w1.z), dq);
                    dq = rocm_integer_contract::signedDot4(ra1.w, static_cast<int>(w1.w), dq);
                    sr = device_fp32_contract::add(sr, device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[bk]));
                };
                // 4-wave unrolled Pipe=3 HC_Up across b = 0..9 in exact ascending FP32 order (avoids
                // the cross-wave LDS dump/fold regression of 16-wave split-K while hiding HBM2 latency).
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(0, w0A, w1A, sA);
                ld(1, w0B, w1B, sB);
                ld(2, w0C, w1C, sC);
                cs(0, w0A, w1A, sA); ld(3, w0A, w1A, sA);
                cs(1, w0B, w1B, sB); ld(4, w0B, w1B, sB);
                cs(2, w0C, w1C, sC); ld(5, w0C, w1C, sC);
                cs(3, w0A, w1A, sA); ld(6, w0A, w1A, sA);
                cs(4, w0B, w1B, sB); ld(7, w0B, w1B, sB);
                cs(5, w0C, w1C, sC); ld(8, w0C, w1C, sC);
                cs(6, w0A, w1A, sA); ld(9, w0A, w1A, sA);
                cs(7, w0B, w1B, sB);
                cs(8, w0C, w1C, sC);
                cs(9, w0A, w1A, sA);
                const float lg_v = device_fp32_contract::add(sp, sr);
                lds_logits[br * 44 + lane] = lg_v;
                if (inv.hc.read_logits_out != nullptr)
                    inv.hc.read_logits_out[col] = lg_v;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < n_ch)
            {
                const int ch = ch0 + tid;
                const float *nr = inv.hc.normalized_out + ch;
                float n0 = __uint_as_float(fast_cb::loadG32<false>(nr));
                float n1 = __uint_as_float(fast_cb::loadG32<false>(nr + 2560));
                float n2 = __uint_as_float(fast_cb::loadG32<false>(nr + 5120));
                float n3 = __uint_as_float(fast_cb::loadG32<false>(nr + 7680));
                asm volatile("" : "+v"(n0), "+v"(n1), "+v"(n2), "+v"(n3));
                float m = 0.0f;
                m = appendReadBranch0ULP(m, lds_logits[0 * 44 + tid], n0);
                m = appendReadBranch0ULP(m, lds_logits[1 * 44 + tid], n1);
                m = appendReadBranch0ULP(m, lds_logits[2 * 44 + tid], n2);
                m = appendReadBranch0ULP(m, lds_logits[3 * 44 + tid], n3);
                inv.hc.mixed_out[ch] = m * 0.25f;
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
        }

        // Phase 4: In-CTA LDS MixedQ8 (10 KB L2-hot -> 0.3 us, ZERO s_dcache_inv!) +
        //          100%-64-Lane-Full 1-Lane/Col S32 Pipe=3 QKV (ZERO pairSumXor1, ZERO w0=w1 vmcnt(0)!).
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);           // 2,560 B
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
            float *lds_sc = reinterpret_cast<float *>(lds_raw + 2560u);        // 320 B
            float *lds_fold = reinterpret_cast<float *>(lds_raw + 3072u);      // up to 16,384 B
            {
                // Vectorized float4 in-CTA MixedQ8 quantization (640 threads x 4 floats = 2560, 3 XORs/block).
                if (tid < 640)
                {
                    const uint4 vu = fast_cb::loadG4<false>(
                        reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(inv.hc.mixed_out)) + tid);
                    const float4 v4{
                        __uint_as_float(vu.x), __uint_as_float(vu.y),
                        __uint_as_float(vu.z), __uint_as_float(vu.w)};
                    float mx = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
                    mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                    const float sc = fastCanonicalQ8Scale(mx);
                    const float inv_s = 1.0f / sc;
                    const unsigned q0 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.x, inv_s)) & 0xFFu;
                    const unsigned q1 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.y, inv_s)) & 0xFFu;
                    const unsigned q2 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.z, inv_s)) & 0xFFu;
                    const unsigned q3 = static_cast<unsigned>(rocm::decode_equivalent::quantizeQ8(v4.w, inv_s)) & 0xFFu;
                    *reinterpret_cast<unsigned *>(lds_q8 + (tid << 2)) =
                        q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
                    if ((tid & 7) == 0)
                        lds_sc[tid >> 3] = sc;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            auto run5BlksPipe3S32 = [&](
                const fast_cb::UniformMatrixPlanes &up,
                int col,
                int b0) __attribute__((always_inline)) -> float {
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                const std::uint32_t pv0 = col_u << 5u;
                const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                const bool odd = (col_u & 1u) != 0u;
                const std::uint32_t p_step = up.n << 5u;
                const std::uint32_t s_step = up.n << 1u;
                auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bku = static_cast<std::uint32_t>(bk);
                    w0 = fast_cb::loadBufSlc4(r_wp, pv0, bku * p_step);
                    w1 = fast_cb::loadBufSlc4(r_wp, pv0 | 16u, bku * p_step);
                    const std::uint32_t s32 = fast_cb::loadBufSlc32(r_ws, sv0 + bku * s_step);
                    sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                };
                float acc = 0.0f;
                auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                    const int4 a0 = lds_q8_i4[bk << 1], a1 = lds_q8_i4[(bk << 1) | 1];
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    acc = device_fp32_contract::add(
                        acc, device_native_quantised_contract::singleScaleBlock(
                                 d, __half2float(__ushort_as_half(sv)), lds_sc[bk]));
                };
                uint4 w0A{}, w1A{}, w0B{}, w1B{}, w0C{}, w1C{};
                std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                ld(b0 + 0, w0A, w1A, sA);
                ld(b0 + 1, w0B, w1B, sB);
                ld(b0 + 2, w0C, w1C, sC);
                cs(b0 + 0, w0A, w1A, sA); ld(b0 + 3, w0A, w1A, sA);
                cs(b0 + 1, w0B, w1B, sB); ld(b0 + 4, w0B, w1B, sB);
                cs(b0 + 2, w0C, w1C, sC);
                cs(b0 + 3, w0A, w1A, sA);
                cs(b0 + 4, w0B, w1B, sB);
                return acc;
            };

            const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
            const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
            if (__builtin_expect(wq_n == 3072 && kv_stride == 512, 1))
            {
                // TP=4 Fast Path (N_total = 4096): Pass 1 computes 3,840 cols across 60/60 CTAs x 64/64 FULL lanes
                // x 16/16 FULL waves (zero 1.5x skew!); Pass 2 packs the remaining 256 V cols into 2 waves!
                {
                    const bool is_q = (bid < 48);
                    const bool is_k = (!is_q && bid < 56);
                    const int col = (is_q ? (bid << 6) : (is_k ? ((bid - 48) << 6) : ((bid - 56) << 6))) + lane;
                    const auto up = is_q ? fast_cb::hoistUniformPlanes(inv.wq.quantised, 3072u)
                                         : (is_k ? fast_cb::hoistUniformPlanes(inv.wk.quantised, 512u)
                                                 : fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u));
                    lds_fold[wave * 64 + lane] = run5BlksPipe3S32(up, col, wave * 5);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (wave == 0)
                    {
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, lds_fold[pi * 64 + lane]);
                        if (is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t off = static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                            if (local < 256) inv.Q_out[off] = sum;
                            else inv.fa_gate_out[off] = sum;
                        }
                        else
                        {
                            (is_k ? inv.K_out : inv.V_out)[col] = sum;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                // Pass 2: remaining 256 cols of V[256..511] (4..5 cols/CTA x 16 uniform K-waves -> ZERO waterfall loop!)
                {
                    const int tc0 = __builtin_amdgcn_readfirstlane(256 + (bid * 256) / kGrid);
                    const int tc1 = __builtin_amdgcn_readfirstlane(256 + ((bid + 1) * 256) / kGrid);
                    const int tnc = tc1 - tc0;
                    if (lane < tnc)
                    {
                        const auto up_v = fast_cb::hoistUniformPlanes(inv.wv.quantised, 512u);
                        lds_fold[wave * 8 + lane] = run5BlksPipe3S32(up_v, tc0 + lane, wave * 5);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < tnc)
                    {
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, lds_fold[pi * 8 + tid]);
                        inv.V_out[tc0 + tid] = sum;
                    }
                }
            }
            else
            {
                // Balanced 32-col/tile path (blk.48 TP=1 wq_n=12288, kv_stride=512 -> 416 tiles = 6..7/CTA,
                // eliminating the 1.33x 3-vs-4 skew of 208 64-col tiles):
                //   - All 16/16 waves active with wave-uniform K-partition `pi = wave` (`b0 = wave * 5`),
                //     eliminating both idle `grp 7` and the half-wave `soffset` waterfall loop.
                //   - 2-lane/col (`c32 = lane >> 1`, `hp = lane & 1`) issues 100%-contiguous 1024B-aligned
                //     `buffer_load_dwordx4` (exact int32 `pairSumXor1Prefix` + ascending FP32 fold -> 0-ULP).
                //   - Preloads each wave's 5 activation halves (`pa[0..4]`, `psc[0..4]`) once before the tile loop.
                //   - Wave-staggers tile visit order `(it + wave) % cnt` so all 16 waves spread across all
                //     `cnt` tiles (24..28 of 32 MI50 HBM2 channels) instead of camping on 4 channels when
                //     `p_step` (`wq_n * 32 = 384 KB`) is an exact multiple of the 8 KB channel interleave.
                static_assert(3072u + 8u * 16u * 32u * sizeof(float) <= sizeof(VerifierQSA1024Shared));
                const int n_q_tiles = __builtin_amdgcn_readfirstlane(wq_n >> 5);
                const int n_kv_tiles = __builtin_amdgcn_readfirstlane(kv_stride >> 5);
                const int tot_tiles = __builtin_amdgcn_readfirstlane(n_q_tiles + (n_kv_tiles << 1));
                const int t0 = __builtin_amdgcn_readfirstlane((bid * tot_tiles) / kGrid);
                const int t1 = __builtin_amdgcn_readfirstlane(((bid + 1) * tot_tiles) / kGrid);
                const int c32 = lane >> 1;
                const int hp = lane & 1;
                const int b0 = __builtin_amdgcn_readfirstlane(wave * 5);

                int4 pa[5];
                float psc[5];
#pragma unroll
                for (int j = 0; j < 5; ++j)
                {
                    pa[j] = lds_q8_i4[((b0 + j) << 1) + hp];
                    psc[j] = lds_sc[b0 + j];
                }

                for (int base_t = t0; base_t < t1; base_t += 8)
                {
                    const int cnt = __builtin_amdgcn_readfirstlane((t1 - base_t < 8) ? (t1 - base_t) : 8);
#pragma unroll 1
                    for (int it = 0; it < cnt; ++it)
                    {
                        const int tl = __builtin_amdgcn_readfirstlane((it + wave) % cnt);
                        const int ti = __builtin_amdgcn_readfirstlane(base_t + tl);
                        const bool is_q = (ti < n_q_tiles);
                        const bool is_k = (!is_q && ti < n_q_tiles + n_kv_tiles);
                        const int lt = is_q ? ti : (is_k ? (ti - n_q_tiles) : (ti - n_q_tiles - n_kv_tiles));
                        const auto up = is_q
                            ? fast_cb::hoistUniformPlanes(inv.wq.quantised, static_cast<std::uint32_t>(wq_n))
                            : (is_k ? fast_cb::hoistUniformPlanes(inv.wk.quantised, static_cast<std::uint32_t>(kv_stride))
                                    : fast_cb::hoistUniformPlanes(inv.wv.quantised, static_cast<std::uint32_t>(kv_stride)));
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                        const std::uint32_t col_u = static_cast<std::uint32_t>((lt << 5) + c32);
                        const std::uint32_t pv0 = (col_u << 5u) | (static_cast<std::uint32_t>(hp) << 4u);
                        const std::uint32_t sv0 = (col_u & ~1u) << 1u;
                        const bool odd = (col_u & 1u) != 0u;
                        const std::uint32_t p_step = up.n << 5u;
                        const std::uint32_t s_step = up.n << 1u;
                        auto ld2 = [&](int j, uint4 &wv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t bku = static_cast<std::uint32_t>(b0 + j);
                            wv = loadBufL1D4Soff(r_wp, pv0, bku * p_step);
                            const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bku * s_step);
                            sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
                        };
                        float acc = 0.0f;
                        auto cs2 = [&](int j, const uint4 &wv, std::uint16_t sv) __attribute__((always_inline)) {
                            int d = rocm_integer_contract::signedDot4(pa[j].x, static_cast<int>(wv.x), 0);
                            d = rocm_integer_contract::signedDot4(pa[j].y, static_cast<int>(wv.y), d);
                            d = rocm_integer_contract::signedDot4(pa[j].z, static_cast<int>(wv.z), d);
                            d = rocm_integer_contract::signedDot4(pa[j].w, static_cast<int>(wv.w), d);
                            const int dm = pairSumXor1Prefix(d);
                            if (hp == 0)
                            {
                                acc = device_fp32_contract::add(
                                    acc, device_native_quantised_contract::singleScaleBlock(
                                             dm, __half2float(__ushort_as_half(sv)), psc[j]));
                            }
                        };
                        uint4 wA{}, wB{}, wC{};
                        std::uint16_t sA = 0u, sB = 0u, sC = 0u;
                        ld2(0, wA, sA);
                        ld2(1, wB, sB);
                        ld2(2, wC, sC);
                        cs2(0, wA, sA); ld2(3, wA, sA);
                        cs2(1, wB, sB); ld2(4, wB, sB);
                        cs2(2, wC, sC);
                        cs2(3, wA, sA);
                        cs2(4, wB, sB);
                        if (hp == 0)
                            lds_fold[(tl * 16 + wave) * 32 + c32] = acc;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < cnt * 32)
                    {
                        const int tl = tid >> 5;
                        const int c = tid & 31;
                        const int ti = base_t + tl;
                        const bool is_q = (ti < n_q_tiles);
                        const bool is_k = (!is_q && ti < n_q_tiles + n_kv_tiles);
                        const int lt = is_q ? ti : (is_k ? (ti - n_q_tiles) : (ti - n_q_tiles - n_kv_tiles));
                        const int col = (lt << 5) + c;
                        const float *fp = lds_fold + tl * 512 + c;
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; ++pi)
                            sum = device_fp32_contract::add(sum, fp[pi * 32]);
                        if (is_q)
                        {
                            const int head = col >> 9;
                            const int local = col & 511;
                            const std::size_t off = static_cast<std::size_t>(head) * 256u + static_cast<std::size_t>(local & 255);
                            if (local < 256) inv.Q_out[off] = sum;
                            else inv.fa_gate_out[off] = sum;
                        }
                        else
                        {
                            (is_k ? inv.K_out : inv.V_out)[col] = sum;
                        }
                    }
                    if (base_t + 8 < t1)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            gridBarrier1024<false>(hc_sc.bar, kGrid, bp, true);
        }

        // Phase 5: Q/K RMSNorm + RoPE (bid < local_q_heads + local_kv_heads <= 26)
        //          || 100%-overlapped Q8_0 / FP32 Injection on free CTAs 40..43 (0.00 us!).
        if (wave == 0 && bid < inv.local_q_heads + inv.local_kv_heads)
        {
            const int pos = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;
            if (bid < inv.local_q_heads)
            {
                qsaNormAndRoPE256Wave64(
                    inv.Q_out + static_cast<std::size_t>(bid) * 256u, inv.q_norm_gamma, inv.qk_norm_eps,
                    true, pos, inv.rotary_dim, inv.rope_neg_log_theta, false, nullptr, lane);
            }
            else
            {
                const int kh = bid - inv.local_q_heads;
                qsaNormAndRoPE256Wave64(
                    inv.K_out + static_cast<std::size_t>(kh) * 256u, inv.k_norm_gamma, inv.qk_norm_eps,
                    !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta, false, nullptr, lane);
            }
        }
        else if (bid >= 40 && bid < 44 && inv.hc.injection_out != nullptr)
        {
            const int col = bid - 40;
            if (inv.hc.injection.encoding == WeightEncoding::NativeQuantised)
            {
                const auto up_i = fast_cb::hoistUniformPlanes(inv.hc.injection.quantised, 4u);
                float b_term = 0.0f;
                if (lane < 20)
                {
                    const int b = wave * 20 + lane;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * 4u + static_cast<std::uint32_t>(col);
                    const uint4 w0 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u);
                    const uint4 w1 = fast_cb::loadG4<false>(up_i.payload + static_cast<std::size_t>(lin) * 32u + 16u);
                    const float ws = __half2float(__ushort_as_half(
                        fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up_i.scales) + lin)));
                    const int4 a0 = fast_cb::loadActInt4(hc_sc.normQ8() + static_cast<std::size_t>(b) * 32u);
                    const int4 a1 = fast_cb::loadActInt4(hc_sc.normQ8() + static_cast<std::size_t>(b) * 32u + 16u);
                    int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                    d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                    d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                    d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                    d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                    d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                    d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                    d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                    const float as = fast_cb::uniformPtr(hc_sc.normMeta())[b].x;
                    b_term = device_native_quantised_contract::singleScaleBlock(d, ws, as);
                }
                if (lane < 20)
                    shared.prefix[wave * 20 + lane] = b_term;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < 16)
                {
                    float psum = 0.0f;
                    const float *bp_ptr = shared.prefix + tid * 20;
                    for (int j = 0; j < 20; ++j)
                        psum = device_fp32_contract::add(psum, bp_ptr[j]);
                    shared.prefix[320 + tid] = psum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    for (int pi = 0; pi < 16; ++pi)
                        tot = device_fp32_contract::add(tot, shared.prefix[320 + pi]);
                    inv.hc.injection_out[col] = tot;
                }
            }
            else if (inv.hc.injection.encoding == WeightEncoding::FP32)
            {
                if (tid < 256)
                {
                    const float *x_g = fast_cb::uniformPtr(inv.hc.normalized_out);
                    const float *w_g = fast_cb::uniformPtr(
                        static_cast<const float *>(inv.hc.injection.floating_weights) +
                        static_cast<std::size_t>(col) * 10240u);
                    float partial = 0.0f;
#pragma unroll 1
                    for (int base = 0; base < 10240; base += 2048)
                    {
                        float xv[8], wv[8];
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                        {
                            const int idx = base + p * 256 + tid;
                            xv[p] = __uint_as_float(fast_cb::loadG32<false>(x_g + idx));
                            wv[p] = __uint_as_float(fast_cb::loadG32<false>(w_g + idx));
                        }
#pragma unroll
                        for (int p = 0; p < 8; ++p)
                            partial += xv[p] * wv[p];
                    }
                    shared.prefix[tid] = partial;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 0)
                {
                    float v = (shared.prefix[lane] + shared.prefix[lane + 128]) +
                              (shared.prefix[lane + 64] + shared.prefix[lane + 192]);
#pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                    {
                        const float partner = __shfl_down(v, stride, 64);
                        if (static_cast<unsigned>(lane) < stride)
                            v += partner;
                    }
                    if (lane == 0)
                        inv.hc.injection_out[col] = v;
                }
            }
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-resident (< 4 KB) 60x1024 balanced 42..43-col/CTA M=1 DenseFA Post megakernel
     *        (`o_proj`, `H = 2560`, `F in {1536, 6144}`, `Q8_0`, `kp = 16`, 1 CTA/CU on 60-CU GFX9).
     *
     * Eliminates the 80x512 2.0x CU imbalance (`37.51 -> ~26 us`, `-11.5 us x 7 = -80 us/step`)
     * while keeping Phase 1 -> `gridBarrier1024<false>` + `s_dcache_inv` 100% race-free on in-place
     * `inv.attn_in_out` and 0-ULP bit-identical to serial M=1.
     */
    __global__ __launch_bounds__(1024, 1)
    void groupedVerifierDenseFAPostM1Kernel(GroupedVerifierQSAPostInvocation inv)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kGrid = 60;
        __shared__ float lds_fold[16 * 44]; // 2,816 B

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        if (live == 0)
            return;

        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        const int f_blks = __builtin_amdgcn_readfirstlane(F >> 5);
        const int bpp = __builtin_amdgcn_readfirstlane(f_blks >> 4); // 12 for F=6144, 3 for F=1536

        auto *raw = static_cast<std::uint8_t *>(inv.scratch);
        auto *bar = reinterpret_cast<std::uint32_t *>(raw);
        std::size_t off = align64(kBarrierBytes);
        auto *attn_q8 = reinterpret_cast<std::int8_t *>(raw + off);
        off += align64(static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(F) * sizeof(std::int8_t));
        auto *attn_meta = reinterpret_cast<float2 *>(raw + off);

        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        unsigned bp = 0u;

        // Phase 1: 60-CU-balanced subwarp sigmoid(fa_gate) * attn + SingleQ8 (`192` or `48` blocks, <= 4 blks/CTA).
        const int sg = tid >> 5;
        const int wl = tid & 31;
        const int blk_idx = bid + sg * kGrid;
        if (blk_idx < f_blks)
        {
            const std::size_t elem = static_cast<std::size_t>(blk_idx) * 32u + static_cast<std::size_t>(wl);
            const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
            const float gated = sig * inv.attn_in_out[elem];
            inv.attn_in_out[elem] = gated;
            quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk_idx));
        }
        gridBarrier1024<false>(bar, kGrid, bp, bid < f_blks);
        // Invalidate scalar K-cache and thread uniform activation bases through the barrier so LLVM
        // emits true `s_load_dwordx4` (`address_space(4)`) strictly AFTER `s_dcache_inv` (replacing
        // the 15x `flat_load_dwordx4`/`flat_load_dword` stalls caused by generic non-const scratch ptrs).
        std::uintptr_t aq_addr = reinterpret_cast<std::uintptr_t>(fast_cb::uniformPtr(attn_q8));
        std::uintptr_t am_addr = reinterpret_cast<std::uintptr_t>(fast_cb::uniformPtr(attn_meta));
        __asm__ volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)"
                         : "+s"(aq_addr), "+s"(am_addr)
                         :
                         : "memory");

        // Phase 2: 60x1024 Balanced 42..43-col/CTA True-SMEM-A 1-lane/col S32 Pipe=2 Wo [2560, F] (16 waves = 16 K-parts).
        const int c0 = __builtin_amdgcn_readfirstlane((bid * 2560) / kGrid);
        const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * 2560) / kGrid);
        const int nc = c1 - c0; // 42 or 43
        const auto up_wo = fast_cb::hoistUniformPlanes(inv.wo.quantised, 2560u);
        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_wo.payload);
        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_wo.scales);
        if (lane < nc)
        {
            const std::uint32_t col_u = static_cast<std::uint32_t>(c0 + lane);
            const std::uint32_t pv0 = col_u << 5u;
            const std::uint32_t sv0 = (col_u & ~1u) << 1u;
            const bool odd = (col_u & 1u) != 0u;
            const int b0 = __builtin_amdgcn_readfirstlane(wave * bpp);
            auto ld = [&](int k, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                const std::uint32_t bk = static_cast<std::uint32_t>(b0 + k);
                w0 = loadBufL1D4Soff(r_wp, pv0, bk * (2560u << 5u));
                w1 = loadBufL1D4Soff(r_wp, pv0 | 16u, bk * (2560u << 5u));
                const std::uint32_t s32 = loadBufL1D32Soff(r_ws, sv0, bk * (2560u << 1u));
                sv = odd ? static_cast<std::uint16_t>(s32 >> 16u) : static_cast<std::uint16_t>(s32 & 0xFFFFu);
            };
            float acc = 0.0f;
            auto cs = [&](int k, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                const std::uint32_t bk = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(b0 + k));
                const int4 a0 = loadConstSmemI4(aq_addr, bk << 5u);
                const int4 a1 = loadConstSmemI4(aq_addr, (bk << 5u) | 16u);
                const float asc = loadConstSmemF32(am_addr, bk << 3u);
                int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                acc = device_fp32_contract::add(
                    acc, device_native_quantised_contract::singleScaleBlock(
                             d, __half2float(__ushort_as_half(sv)), asc));
            };
            uint4 w0A{}, w1A{}, w0B{}, w1B{};
            std::uint16_t sA = 0u, sB = 0u;
            ld(0, w0A, w1A, sA);
#pragma unroll 1
            for (int k = 0; k + 2 < bpp; k += 2)
            {
                ld(k + 1, w0B, w1B, sB); cs(k + 0, w0A, w1A, sA);
                ld(k + 2, w0A, w1A, sA); cs(k + 1, w0B, w1B, sB);
            }
            if ((bpp & 1) == 0)
            {
                ld(bpp - 1, w0B, w1B, sB);
                cs(bpp - 2, w0A, w1A, sA);
                cs(bpp - 1, w0B, w1B, sB);
            }
            else
            {
                cs(bpp - 1, w0A, w1A, sA);
            }
            lds_fold[wave * 44 + lane] = acc;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < nc)
        {
            float s = 0.0f;
#pragma unroll
            for (int pi = 0; pi < 16; ++pi)
                s = device_fp32_contract::add(s, lds_fold[pi * 44 + tid]);
            inv.attn_proj_out[c0 + tid] = s;
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
