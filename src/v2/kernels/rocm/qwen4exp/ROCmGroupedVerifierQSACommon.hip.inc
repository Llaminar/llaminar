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

    /** @brief Unified Q/K/V store epilogue (eliminates 3x template code bloat in QSA Phase 4). */
    struct QSAQkvStore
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

    /** @brief Shared LDS union for QSA Pre-Attention (20.5 KB total, <= 21.3 KB -> 3 CTAs/CU). */
    union VerifierQSAPreShared
    {
        float fold[5248];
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
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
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
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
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
                auto *dst_h2 = reinterpret_cast<uint2 *>(kv_dst) + tid;
                *dst_h2 = make_uint2(packHalf2BitsExact(v.x, v.y), packHalf2BitsExact(v.z, v.w));
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief Persistent cooperative grouped verifier QSA Pre-Attention megakernel.
     *
     * @tparam HcCB  Fixed codebook for HC down/up and Q8_0 qsa_key/query (19), or -1 for all-19 universal.
     * @tparam QkvCB Fixed codebook for Wq/Wk/Wv (19/8/7/5), or -1 for all-19 universal.
     */
    template <int HcCB, int QkvCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, (HcCB >= 0 && QkvCB >= 0) ? 3 : 2)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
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
        if (inv.has_qsa_indexer && blockIdx.x == 0u)
        {
            const int prefix0 = __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens);
            const int ring_head0 = __builtin_amdgcn_readfirstlane(*inv.d_ring_head);
            const int cap0 = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
            {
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
        // Optional Phase 0: Exact 0-ULP MTP InputMix (`norm_hidden` +
        //                   `norm_embedding` + `concat` + `eh_proj` across 4*live)
        // =====================================================================
        if (inv.has_mtp_input_mix)
        {
            const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
            const int K = 2 * H;
            const int b_per_h = H >> 5;
            const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
            const std::size_t h_u = static_cast<std::size_t>(H);
            const std::size_t bh_u = static_cast<std::size_t>(b_per_h);

            auto *raw = static_cast<std::uint8_t *>(inv.scratch);
            auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw + align64(kBarrierBytes));
            auto *concat_meta = reinterpret_cast<float2 *>(
                raw + align64(kBarrierBytes) + align64(m_cap * 4u * 2u * h_u * sizeof(std::int8_t)));

            const int n_hidden_tasks = live * 4;
            const int total_p1_tasks = n_hidden_tasks + live;
            for (int task = static_cast<int>(blockIdx.x); task < total_p1_tasks; task += static_cast<int>(grid_size))
            {
                if (task < n_hidden_tasks)
                {
                    const int branch = task & 3;
                    const std::size_t base = static_cast<std::size_t>(task) * h_u;
                    const float *src = inv.mtp_mix.hidden_in + base;
                    const float *gain = inv.mtp_mix.hidden_norm_gamma + static_cast<std::size_t>(branch) * h_u;
                    float *nh_dst = inv.mtp_mix.norm_hidden_out + base;
                    float *cc_hi = inv.mtp_mix.concat_out
                        ? (inv.mtp_mix.concat_out + (static_cast<std::size_t>(task) * 2u + 1u) * h_u)
                        : nullptr;
                    const std::size_t q8_slot = static_cast<std::size_t>(task) * 2u + 1u;
                    std::int8_t *q8_hi = concat_q8 + q8_slot * h_u;
                    float2 *meta_hi = concat_meta + q8_slot * bh_u;

                    float partial = 0.0f;
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float x = src[c];
                        partial = fmaf(x, x, partial);
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, shared.fold, static_cast<unsigned>(tid), true);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                        shared.fold[0], H, inv.mtp_mix.eps);
                    for (int c = tid; c < H; c += kThreads)
                    {
                        const float nv = qwen4exp::branch_norm_native::normalizedElement(src[c], inv_rms, gain[c]);
                        nh_dst[c] = nv;
                        if (cc_hi) cc_hi[c] = nv;
                    }
                    workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                    const int sg = tid >> 5;
                    const int wl = tid & 31;
                    constexpr int kSgStride = kThreads >> 5;
                    for (int b = sg; b < b_per_h; b += kSgStride)
                    {
                        const std::size_t c_off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                        quantizeBlock32Exact<false>(nh_dst[c_off], q8_hi, meta_hi, c_off, static_cast<std::size_t>(b));
                    }
                }
                else
                {
                    const int row = task - n_hidden_tasks;
                    const std::size_t row_off = static_cast<std::size_t>(row) * h_u;
                    const std::size_t b0_q8 = (static_cast<std::size_t>(row) * 8u) * h_u;
                    const std::size_t b0_meta = (static_cast<std::size_t>(row) * 8u) * bh_u;
                    const float *row_in = inv.mtp_mix.embedding_in + row_off;
                    const float *gamma = inv.mtp_mix.embedding_norm_gamma;
                    float *row_out = inv.mtp_mix.norm_embedding_out + row_off;

                    float *warp_sums = shared.fold;
                    const int cols4 = H >> 2;
                    const auto *in4 = reinterpret_cast<const float4 *>(row_in);
                    const auto *g4 = reinterpret_cast<const float4 *>(gamma);
                    auto *out4 = reinterpret_cast<float4 *>(row_out);

                    float sum_sq = 0.0f;
                    for (int i = tid; i < cols4; i += kThreads)
                    {
                        const float4 v = in4[i];
                        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    }
                    const int tail_start = cols4 << 2;
                    for (int i = tail_start + tid; i < H; i += kThreads)
                    {
                        const float v = row_in[i];
                        sum_sq += v * v;
                    }
#if defined(__GFX9__)
                    sum_sq += __shfl_xor(sum_sq, 32);
                    sum_sq += __shfl_xor(sum_sq, 16);
                    sum_sq += __shfl_xor(sum_sq, 8);
                    sum_sq += __shfl_xor(sum_sq, 4);
                    sum_sq += __shfl_xor(sum_sq, 2);
                    sum_sq += __shfl_xor(sum_sq, 1);
                    if ((tid & 63) == 0)
                        warp_sums[tid >> 6] = sum_sq;
#else
                    sum_sq += __shfl_xor(sum_sq, 16, 32);
                    sum_sq += __shfl_xor(sum_sq, 8, 32);
                    sum_sq += __shfl_xor(sum_sq, 4, 32);
                    sum_sq += __shfl_xor(sum_sq, 2, 32);
                    sum_sq += __shfl_xor(sum_sq, 1, 32);
                    if ((tid & 31) == 0)
                        warp_sums[tid >> 5] = sum_sq;
#endif
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#if defined(__GFX9__)
                    if (tid < 4)
                    {
                        float ts = warp_sums[tid];
                        ts += __shfl_xor(ts, 2);
                        ts += __shfl_xor(ts, 1);
                        if (tid == 0)
                            warp_sums[0] = ts;
                    }
#else
                    if (tid == 0)
                    {
                        const float w0 = warp_sums[0] + warp_sums[1];
                        const float w1 = warp_sums[2] + warp_sums[3];
                        const float w2 = warp_sums[4] + warp_sums[5];
                        const float w3 = warp_sums[6] + warp_sums[7];
                        warp_sums[0] = (w0 + w2) + (w1 + w3);
                    }
#endif
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / static_cast<float>(H)) + inv.mtp_mix.eps);
                    for (int i = tid; i < cols4; i += kThreads)
                    {
                        const float4 v = in4[i];
                        const float4 g = g4[i];
                        const float4 res = make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y,
                                                       v.z * inv_rms * g.z, v.w * inv_rms * g.w);
                        out4[i] = res;
                    }
                    workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                    const int sg = tid >> 5;
                    const int wl = tid & 31;
                    constexpr int kSgStride = kThreads >> 5;
                    for (int b = sg; b < b_per_h; b += kSgStride)
                    {
                        const int off = (b << 5) + wl;
                        quantizeBlock32Exact<false>(
                            row_out[off], concat_q8 + b0_q8, concat_meta + b0_meta,
                            static_cast<std::size_t>(off), static_cast<std::size_t>(b));
                    }
                    workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                    const int h_u4 = H >> 4;
                    const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(concat_q8 + b0_q8);
                    for (int br = 1; br < 4; ++br)
                    {
                        auto *dst_q8_u4 = reinterpret_cast<uint4 *>(
                            concat_q8 + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
                        for (int i = tid; i < h_u4; i += kThreads)
                            dst_q8_u4[i] = src_q8_u4[i];
                        auto *dst_meta = concat_meta + (static_cast<std::size_t>(row * 4 + br) * 2u) * bh_u;
                        for (int b = tid; b < b_per_h; b += kThreads)
                            dst_meta[b] = concat_meta[b0_meta + static_cast<std::size_t>(b)];
                    }
                    if (inv.mtp_mix.concat_out)
                    {
                        const auto *ne4 = reinterpret_cast<const float4 *>(row_out);
                        for (int br = 0; br < 4; ++br)
                        {
                            auto *cc_lo4 = reinterpret_cast<float4 *>(
                                inv.mtp_mix.concat_out + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
                            for (int i = tid; i < cols4; i += kThreads)
                                cc_lo4[i] = ne4[i];
                        }
                    }
                }
                if (task + static_cast<int>(grid_size) < total_p1_tasks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);

            orderedQuantisedProjMultiRow<-1, false>(
                inv.mtp_mix.fc.quantised, inv.mtp_mix.fc.k_partitions, live * 4, H, K,
                concat_q8, concat_meta, decoder, shared.fold,
                DirectRowMajorStore{inv.mtp_mix.projected_out, H});
            gridBarrier(hc_sc.bar, grid_size, barrier_phase);
        }

        // =====================================================================
        // Phases 1-3: Exact 0-ULP HC Prefix -> mixed_out + mixed_q8 + mixed_meta
        // =====================================================================
        executeVerifierHCPrefix<HcCB, HcCB>(
            inv.hc, hc_sc, live, decoder, shared.fold, barrier_phase);

        // =====================================================================
        // Phase 4: True 1-Wave 32-Col Wq/Wk/Wv (112 tiles) + 10-Col 8-Row BF16 qsa_key/query (65 tiles)
        //          Total = 177 <= 180 tiles (ONE single wave on 60 CUs, true 1.00x HBM2!)
        // =====================================================================
        const int H = inv.hc.hidden;
        const int q_stride = inv.local_q_heads * 256;
        const int kv_stride = inv.local_kv_heads * 256;
        bool p4_wrote = true;

        if constexpr (HcCB >= 0 && QkvCB >= 0)
        {
            const int gdim = static_cast<int>(grid_size);
            const int bid = static_cast<int>(blockIdx.x);
            const int t_q = (inv.wq.n + 31) >> 5;
            const int t_k = (kv_stride + 31) >> 5;
            const int t_v = (kv_stride + 31) >> 5;
            const int t_qkv = t_q + t_k + t_v;
            const bool run_key = inv.has_qsa_indexer;
            const bool run_query =
                inv.has_qsa_indexer && inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
            const int t_key_f = run_key ? 32 : 0;    // 4 cols/task -> 32 tasks
            const int t_qry_f = run_query ? 128 : 0; // 4 cols/task -> 128 tasks (160 <= 180!)
            const int t_bf = t_key_f + t_qry_f;
            const int q_rem = t_qkv % gdim;
            const int bf_bid = (bid >= q_rem) ? (bid - q_rem) : (bid + gdim - q_rem);
            p4_wrote = (bid < t_qkv) || (bf_bid < t_bf);

            // Register-isolated Loop 1: Wq/Wk/Wv (128 tiles on bid 0..127).
            for (int tile = bid; tile < t_qkv; tile += gdim)
            {
                const bool is_q = (tile < t_q);
                const bool is_k = (!is_q && tile < t_q + t_k);
                const int n_cols = is_q ? inv.wq.n : kv_stride;
                const fast_cb::UniformMatrixPlanes up = is_q
                    ? fast_cb::hoistUniformPlanes(inv.wq.quantised, static_cast<std::uint32_t>(n_cols))
                    : (is_k ? fast_cb::hoistUniformPlanes(inv.wk.quantised, static_cast<std::uint32_t>(n_cols))
                            : fast_cb::hoistUniformPlanes(inv.wv.quantised, static_cast<std::uint32_t>(n_cols)));
                const int q_kparts = is_q ? inv.wq.k_partitions
                                          : (is_k ? inv.wk.k_partitions : inv.wv.k_partitions);
                const int col_base = (is_q ? tile : (is_k ? (tile - t_q) : (tile - t_q - t_k))) << 5;
                const QSAQkvStore st{
                    is_q ? inv.Q_out : (is_k ? inv.K_out : inv.V_out),
                    inv.fa_gate_out,
                    is_q ? q_stride : kv_stride,
                    is_q};
                orderedQuantisedProj1xWeight32TilePlanes<QkvCB, true, 512, false>(
                    up, q_kparts, live, col_base, n_cols, H,
                    hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold, st);
            }
            if (bid < t_qkv && bf_bid < t_bf)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            // Register-isolated Loop 2: 4-col x-reusing BF16 qsa_key/query (idle bid 128..179 start immediately!).
            for (int bt = bf_bid; bt < t_bf; bt += gdim)
            {
                const bool is_key = (bt < t_key_f);
                const void *w_ptr = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                const WeightEncoding enc = is_key ? inv.qsa_key.encoding : inv.qsa_query.encoding;
                const bool fp16_rne = is_key ? inv.qsa_key.fp16_rne_activation : inv.qsa_query.fp16_rne_activation;
                float *dst = is_key ? inv.raw_key_out : inv.query_out;
                const int n_cols = is_key ? 128 : 512;
                const int local_t = is_key ? bt : (bt - t_key_f);
                const int c0 = local_t * 4;
                const int c1 = (c0 + 4 < n_cols) ? (c0 + 4) : n_cols;
                if (__builtin_expect(enc == WeightEncoding::BF16 && H == 2560 && (c1 - c0) == 4, 1))
                {
                    floatingProj4ColsBF16Exact(w_ptr, n_cols, c0, live, inv.hc.mixed_out, dst, shared.fold, tid);
                }
                else
                {
                    floatingProjColsAllRows8Raw(
                        w_ptr, enc, fp16_rne, H, n_cols, c0, c1, live, inv.hc.mixed_out, dst, shared.fold, tid);
                }
            }
        }
        else
        {
            orderedQuantisedProjMultiRow<QkvCB, false>(
                inv.wq.quantised, inv.wq.k_partitions, live, inv.wq.n, H,
                hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                QSAQkvStore{inv.Q_out, inv.fa_gate_out, q_stride, true});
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
                                        (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                                         qwen4exp::QwenSparseFirstRankingLogicalRow));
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
        }
        const bool do_kv_append = inv.has_qsa_indexer || inv.has_dense_kv_append;
        const bool advance_kv_cursors = inv.has_dense_kv_append || (inv.d_ring_head_mut != nullptr);
        const int orig_ring_head = do_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_ring_head) : 0;
        const int orig_cached_tokens = advance_kv_cursors ? __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) : 0;
        gridBarrierEx(hc_sc.bar, grid_size, barrier_phase, p4_wrote);

        // =====================================================================
        // Phase 5: Q/K RMSNorm + 64-dim RoPE + Verifier FP16 KV Append
        //          (advances ring cursors for Standard M=1 or dense FA predictor)
        //          + RetainCandidates
        // =====================================================================
        if (advance_kv_cursors && blockIdx.x == 0u && tid == 0)
        {
            const int cap = inv.kv_token_capacity;
            *inv.d_ring_head_mut = (orig_ring_head + live) % cap;
            const int next_cached = orig_cached_tokens + live;
            *inv.d_cached_tokens_mut = (next_cached > cap) ? cap : next_cached;
        }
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
                    const bool write_kv = do_kv_append;
                    std::size_t kv_off = 0u;
                    if (write_kv)
                    {
                        const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                        const int slot = (orig_ring_head + row) % cap;
                        kv_off =
                            static_cast<std::size_t>(slot) * inv.kv_token_stride_bytes +
                            static_cast<std::size_t>(kh) * inv.kv_head_stride_bytes;
                    }
                    float *k_head = inv.K_out +
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                    static_cast<std::size_t>(kh) * 256u;
                    const bool write_fp16_kv = write_kv && !inv.kv_is_q8_1;
                    qsaNormAndRoPE256(
                        k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                        !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                        shared.norm.head_buf, shared.norm.sg_sq,
                        write_fp16_kv, write_fp16_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr);

                    if (write_kv && inv.kv_is_q8_1)
                    {
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const float *v_head = inv.V_out +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                              static_cast<std::size_t>(kh) * 256u;
                        const float k_rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            k_head[tid], shared.norm.head_buf, tid, 256,
                            inv.kv_k_hadamard_basis, inv.rotary_dim);
                        auto *dst_k = reinterpret_cast<llaminar2::Q8_1Block *>(
                            static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(k_rot, dst_k + (tid >> 5), tid & 31);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const float v_rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            v_head[tid], shared.norm.head_buf, tid, 256,
                            inv.kv_v_hadamard_basis, 0);
                        auto *dst_v = reinterpret_cast<llaminar2::Q8_1Block *>(
                            static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(v_rot, dst_v + (tid >> 5), tid & 31);
                    }
                    else if (write_kv && tid < 64)
                    {
                        const float *v_head = inv.V_out +
                                              static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                              static_cast<std::size_t>(kh) * 256u;
                        const float4 vv = *reinterpret_cast<const float4 *>(v_head + tid * 4);
                        auto *dst_v2 = reinterpret_cast<uint2 *>(
                                           static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                       tid;
                        *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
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
    __global__ __launch_bounds__(kThreads, (WoCB >= 0) ? 3 : 2)
    void groupedVerifierQSAPostKernel(GroupedVerifierQSAPostInvocation inv)
    {
        __shared__ float lds_fold[3968]; // 15,872 B <= 16 KB (4 CTAs/CU), holds 384 K32 blocks (stride<=6 x 8p x 8r)!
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
            gridBarrierEx(bar, grid_size, barrier_phase,
                          static_cast<int>(blockIdx.x) < ((total_blocks + sg_count - 1) / sg_count));
        }

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        orderedQuantisedProj32L2Paired<WoCB, false, 384>(
            inv.wo.quantised, inv.wo.k_partitions, live, inv.hidden, inv.feature_dim,
            attn_q8, attn_meta, decoder, lds_fold,
            DirectRowMajorStore{inv.attn_proj_out, inv.hidden});
    }

} // namespace llaminar2::rocm::grouped_verifier_qsa::detail
