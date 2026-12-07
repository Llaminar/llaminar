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
        if (bid == 0)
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
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, inv.row_capacity, H, R, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // Phases 1-3: 100%-0-ULP Compact8 HC Prefix -> mixed_out + mixed_q8
        //             (FP32 Injection deferred to Phase 5 idle waves 4..7 -> 0 us critical path!)
        executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // Phase 4: Single-Pass 2x8w (120 groups, ZERO seam crossing!) Wq/Wk/Wv + Compact8 BF16 Indexer
        const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        const int wq_n = __builtin_amdgcn_readfirstlane(inv.wq.n);
        {
            const int n_tot = wq_n + (kv_stride << 1);
            const int g_q_est = __builtin_amdgcn_readfirstlane((120 * wq_n + (n_tot >> 1)) / n_tot);
            const int g_kv = __builtin_amdgcn_readfirstlane((120 - g_q_est) >> 1);
            const int g_q = 120 - (g_kv << 1);

            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);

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
            rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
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

} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
