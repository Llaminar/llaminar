/**
 * @file ROCmGroupedVerifierGDN1024Common.hip.inc
 * @brief Single-launch 1024-thread (60 CTAs = 1 CTA/CU on MI50, 64 KB LDS) persistent
 *        cooperative megakernel body for ROCm Grouped MTP Verifier GDN layers across
 *        M = 1..16 live rows.
 *
 * Preserves 0-ULP serial-M1 equivalence, 0B spills on gfx906 & gfx1100, and complete
 * live-work sizing:
 *   - Phases 1..3: `executeVerifierHCPrefix1024Q8<true, false>` (concurrent FP32/Q8 injection,
 *     1.00x HBM2 wave-coalesced HC_Down & HC_Up, 3 grid barriers).
 *   - Phase 4: 1-shot 25.6 KB LDS `mixed_q8/meta` + `slc`-only 1.00x-HBM2 `QKV + Z` +
 *     1-pass 4-team/CTA exact `a/b` FP32 projection.
 *   - Phase 5: 1024-thread vectorized ShortConv1d + SiLU + per-row snapshot capture.
 *   - Phase 6a: 48-CTA (4 chunks/head x 32 vi/chunk x 16 lanes/vi) ValueMajor GDN recurrence
 *     with 8-row parallel LDS Q/K L2-norm staging, zero-barrier recurrence loop, and NT state I/O.
 *   - Phase 6b: 8-head/CTA GatedRMSNorm + SingleQ8 (12 CTAs, 1 single pass).
 *   - Phase 7: 1-shot 15.4 KB LDS `gdn_out_q8/meta` + `slc`-only 1.00x-HBM2 `ssm_out`.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Dense.cuh"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    using namespace grouped_verifier;

    template <int Owner>
    __device__ __forceinline__ void gdn1024QuarterStep(
        float &accumulator,
        const float (&state)[8],
        float4 v0,
        float4 v1,
        int segment,
        int quarter) noexcept
    {
        if (segment == Owner)
        {
            accumulator = fmaf(state[0], v0.x, accumulator);
            accumulator = fmaf(state[1], v0.y, accumulator);
            accumulator = fmaf(state[2], v0.z, accumulator);
            accumulator = fmaf(state[3], v0.w, accumulator);
            accumulator = fmaf(state[4], v1.x, accumulator);
            accumulator = fmaf(state[5], v1.y, accumulator);
            accumulator = fmaf(state[6], v1.z, accumulator);
            accumulator = fmaf(state[7], v1.w, accumulator);
        }
        if constexpr (Owner < 3)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            constexpr int kQuadBroadcast = (Owner == 0) ? 0x00 : ((Owner == 1) ? 0x55 : 0xAA);
            accumulator = __uint_as_float(static_cast<unsigned>(
                __builtin_amdgcn_mov_dpp(
                    static_cast<int>(__float_as_uint(accumulator)), kQuadBroadcast, 0xF, 0xF, true)));
            (void)quarter;
#else
            accumulator = __shfl(accumulator, quarter * 4 + Owner, 16);
#endif
        }
        else
        {
            (void)quarter;
        }
    }

    /** @brief Exact ordered 4-segment quarter dot (16 lanes/vi, state[8]) using 1-cycle DPP quad_perm on GFX9! */
    __device__ __forceinline__ float gdn1024OrderedQuarterDot8(
        const float (&state)[8],
        float4 v0,
        float4 v1,
        int segment,
        int quarter) noexcept
    {
        float accumulator = 0.0f;
        gdn1024QuarterStep<0>(accumulator, state, v0, v1, segment, quarter);
        gdn1024QuarterStep<1>(accumulator, state, v0, v1, segment, quarter);
        gdn1024QuarterStep<2>(accumulator, state, v0, v1, segment, quarter);
        gdn1024QuarterStep<3>(accumulator, state, v0, v1, segment, quarter);
        return accumulator;
    }

    /** @brief Exact ascending 0..3 quarter fold (16 lanes/vi) matching scalar M1 GDN recurrence. */
    __device__ __forceinline__ float gdn1024OrderedQuarterFold16(float quarter_value) noexcept
    {
        float total = 0.0f;
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter)
            total += __shfl(quarter_value, quarter * 4 + 3, 16);
        return total;
    }

    __device__ __forceinline__ bool gdn1024IsFullSnapshotRetention(
        gdn::GDNDenseRetentionProgram prog,
        int live,
        int rows_cap) noexcept
    {
        if (live < 0 || live > rows_cap)
            __builtin_trap();
        return prog.mode == gdn::GDNDenseRetentionMode::FullSnapshots ||
               (prog.mode == gdn::GDNDenseRetentionMode::LiveRowThreshold &&
                static_cast<unsigned>(live) < prog.compact_min_live_rows);
    }

    __device__ __forceinline__ void gdn1024WriteCompactHeader(
        float *storage,
        std::size_t head_stride_floats,
        gdn::GDNDenseCompactEncoding encoding,
        gdn::GDNDenseRetentionProgram policy,
        int rows_cap,
        std::uint64_t generation,
        GDNRecurrenceStateLayout layout,
        gdn::GDNDenseCompactArithmetic arithmetic,
        int head_idx,
        unsigned observed_rows,
        unsigned planned_rows) noexcept
    {
        using G = gdn::GDNDenseCompactGeometry;
        float *words = storage + static_cast<std::size_t>(head_idx) * head_stride_floats;
        words[G::format_word] = __uint_as_float(static_cast<std::uint32_t>(encoding));
        words[G::published_rows_word] = __uint_as_float(observed_rows);
        words[G::planned_rows_word] = __uint_as_float(planned_rows);
        words[G::generation_low_word] = __uint_as_float(static_cast<std::uint32_t>(generation));
        words[G::generation_high_word] = __uint_as_float(static_cast<std::uint32_t>(generation >> 32u));
        words[G::layout_word] = __uint_as_float(static_cast<std::uint32_t>(layout));
        words[G::arithmetic_word] = __uint_as_float(static_cast<std::uint32_t>(arithmetic));
        if (encoding == gdn::GDNDenseCompactEncoding::SplitRetentionV1)
        {
            const bool full_snap = gdn1024IsFullSnapshotRetention(policy, static_cast<int>(planned_rows), rows_cap);
            const auto mode = full_snap ? gdn::GDNDenseRetentionMode::FullSnapshots
                                        : gdn::GDNDenseRetentionMode::ExactCorrections;
            words[G::retention_mode_word] = __uint_as_float(static_cast<std::uint32_t>(mode));
            words[G::retention_program_word] = __uint_as_float(static_cast<std::uint32_t>(policy.mode));
            words[G::compact_min_live_rows_word] = __uint_as_float(policy.compact_min_live_rows);
        }
    }

    /** @brief Overlaid 60 KB LDS union for 1024-thread persistent GDN verifier (1 CTA/CU). */
    union VerifierGDN1024Shared
    {
        alignas(16) std::uint8_t raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B
        float prefix[kPrefix1024LdsFloats];
        struct
        {
            float q_rows[8][128]; ///< 4,096 B
            float k_rows[8][128]; ///< 4,096 B
            float v_rows[8][64];  ///< 2,048 B (staged per-chunk v_val -> ZERO global loads in recurrence loop!)
            float sg_q[8][4];     ///<   128 B
            float sg_k[8][4];     ///<   128 B
            float decay[8];       ///<    32 B
            float beta[8];        ///<    32 B
        } rec;
        struct
        {
            float sg_sq[8][4];    ///<   128 B (8 heads/CTA -> 12 CTAs = 1 single pass!)
        } norm;
    };
    static_assert(sizeof(VerifierGDN1024Shared) <= 65536u, "VerifierGDN1024Shared must fit in 64 KB LDS");

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative GDN verifier megakernel.
     */
    template <int HcCB, int QkvCB, int OutCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDN1024Kernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(HcCB == 19, "1024-thread fast GDN shards require Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB> && fast_cb::kHasFastPath<OutCB>,
                      "1024-thread fast GDN shards require fast codebooks");

        __shared__ VerifierGDN1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;

        if (live == 0)
        {
            if (tid == 0)
            {
                const std::size_t head_stride_floats = inv.compact_transaction.geometry.headStrideFloats();
                const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
                const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
                for (int h = bid; h < n_v; h += gdim)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage,
                        head_stride_floats,
                        inv.compact_transaction.encoding,
                        ret_prog,
                        tx_rows_cap,
                        inv.compact_transaction.generation,
                        inv.compact_transaction.layout,
                        inv.compact_transaction.arithmetic,
                        h,
                        0u,
                        0u);
                }
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, inv.hc.hidden, inv.hc.low_rank, tail_off);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int n_qkv = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
        const int n_z = n_v * 128;

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: 60x1024 Exact 0-ULP HC Prefix -> mixed_out + mixed_q8/meta
        // =====================================================================
        executeVerifierHCPrefix1024Q8<true, false>(
            inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // =====================================================================
        // Phase 4: 1024B/Wave Contiguous Q8_0 / Quant QKV + Z (1x LDS Act Stage!)
        //          + 1-Pass 4-Team/CTA Exact a/b!
        // =====================================================================
        {
            const int n_tot = n_qkv + n_z;
            // Matrix-aligned CTA partitioning eliminates boundary-straddling extra chunks (e.g. 37 CTAs QKV + 23 CTAs Z)!
            int c_begin = (bid * n_tot) / gdim;
            int c_end = ((bid + 1) * n_tot) / gdim;
            if (gdim >= 2 && n_qkv > 0 && n_z > 0)
            {
                int q_ctas = (gdim * n_qkv + (n_tot >> 1)) / n_tot;
                if (q_ctas < 1) q_ctas = 1;
                if (q_ctas >= gdim) q_ctas = gdim - 1;
                const int z_ctas = gdim - q_ctas;
                if (bid < q_ctas)
                {
                    c_begin = (bid * n_qkv) / q_ctas;
                    c_end = ((bid + 1) * n_qkv) / q_ctas;
                }
                else
                {
                    const int zb = bid - q_ctas;
                    c_begin = n_qkv + (zb * n_z) / z_ctas;
                    c_end = n_qkv + ((zb + 1) * n_z) / z_ctas;
                }
            }
            constexpr int kMaxChunk = (QkvCB == 19) ? kBalancedMaxChunkColsQ8 : kBalancedMaxChunkColsQuant;
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            if (c_begin < c_end)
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
                        const bool is_q = (c_cur < n_qkv);
                        const int m_base = is_q ? 0 : n_qkv;
                        const int m_end = is_q ? n_qkv : n_tot;
                        const int my_n = is_q ? n_qkv : n_z;
                        const int seg_end = (c_end < m_end) ? c_end : m_end;
                        const int seg_len = seg_end - c_cur;
                        const int n_sub = (seg_len + kMaxChunk - 1) / kMaxChunk;
                        const int step = (seg_len + n_sub - 1) / n_sub;
                        const auto up = fast_cb::hoistUniformPlanes(
                            is_q ? inv.w_qkv.quantised : inv.w_z.quantised,
                            static_cast<std::uint32_t>(my_n));
                        const int kp = is_q ? inv.w_qkv.k_partitions : inv.w_z.k_partitions;
                        const DirectRowMajorStore st{is_q ? inv.qkv_out : inv.z_out, my_n};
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
            // 1-pass 4-team/CTA exact 0-ULP FP32 a_out & b_out (24 cols x live rows = 192 tasks <= 240 teams!).
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
            const int t256 = tid & 255;
            float *team_lds = shared.prefix + team4 * 256;
            const int n_ab_cols = 2 * n_v;
            const int total_ab = live * n_ab_cols;
            for (int base_t = bid * 4; base_t < total_ab; base_t += gdim * 4)
            {
                const int ti = base_t + team4;
                const bool active = (ti < total_ab);
                const int row = active ? (ti / n_ab_cols) : 0;
                const int c_ab = active ? (ti - row * n_ab_cols) : 0;
                const bool is_a = (c_ab < n_v);
                const int col = is_a ? c_ab : (c_ab - n_v);
                floatingProj4TeamsTask1024(
                    is_a ? inv.w_a : inv.w_b,
                    row, col, active, inv.hc.mixed_out,
                    is_a ? inv.a_out : inv.b_out,
                    team_lds, t256);
                if (base_t + gdim * 4 < total_ab)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 5: 1024-Thread Causal ShortConv1d (k=4, 3 CTAs) + SiLU + Snapshots
        // =====================================================================
        {
            const int conv_ctas = (n_qkv + kThreads1024 - 1) / kThreads1024;
            const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
            for (int c = bid * kThreads1024 + tid; c < n_qkv; c += gdim * kThreads1024)
            {
                const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                const float w0 = __uint_as_float(w4.x);
                const float w1 = __uint_as_float(w4.y);
                const float w2 = __uint_as_float(w4.z);
                const float w3 = __uint_as_float(w4.w);
                const float bias = inv.conv_bias ? inv.conv_bias[c] : 0.0f;
                const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                float h0 = init[0], h1 = init[1], h2 = init[2];
                for (int row = 0; row < live; ++row)
                {
                    const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                             static_cast<std::size_t>(c);
                    const float x = __uint_as_float(fast_cb::loadG32<false>(inv.qkv_out + roff));
                    float sum = 0.0f;
                    sum += h0 * w0;
                    sum += h1 * w1;
                    sum += h2 * w2;
                    sum += x * w3;
                    if (inv.conv_bias)
                        sum += bias;
                    inv.gdn_recurrence_in[roff] = sum / (1.0f + expf(-sum));
                    float *snap = inv.conv_snapshots +
                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                  static_cast<std::size_t>(c) * 3u;
                    snap[0] = h1;
                    snap[1] = h2;
                    snap[2] = x;
                    h0 = h1;
                    h1 = h2;
                    h2 = x;
                }
                for (int row = live; row < cap; ++row)
                {
                    inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                          static_cast<std::size_t>(c)] = 0.0f;
                }
            }
            gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, bid < conv_ctas);
        }

        // =====================================================================
        // Phase 6a: 48-CTA (4 chunks/head x 32 vi/chunk x 16 lanes/vi = 512t)
        //           ValueMajor GDN Recurrence with 8-Row Parallel LDS Q/K Staging & NT State I/O!
        // =====================================================================
        {
            const std::uint32_t head_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            const int key_span = n_k << 7;
            // Full-chip CU utilization across arbitrary n_v & gdim (e.g. 5 chunks/head x 12 heads = 60 CTAs = 100% of MI50!).
            const int raw_cph = (n_v > 0 && gdim >= n_v) ? (gdim / n_v) : 4;
            const int cph = __builtin_amdgcn_readfirstlane((raw_cph < 2) ? 2 : ((raw_cph > 16) ? 16 : raw_cph));
            const int total_chunks = n_v * cph;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;

            for (int chunk_idx = bid; chunk_idx < total_chunks; chunk_idx += gdim)
            {
                const int h = (cph == 5) ? (chunk_idx / 5) : (chunk_idx / cph);
                const int chunk = chunk_idx - h * cph;
                const int vi_begin = (chunk * 128) / cph;
                const int vi_end = ((chunk + 1) * 128) / cph;
                const int vi_cnt = vi_end - vi_begin; // <= 64 (16 lanes/vi <= 1024 threads!)
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                int src_h = h + inv.global_v_offset;
                src_h %= n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = inv.compact_transaction.storage +
                                      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
                const std::uint32_t mat_off = (static_cast<std::uint32_t>(vi) << 7u) + static_cast<std::uint32_t>(key_begin);

                float state[8];
                if (rec_active)
                {
                    const float *init_head = inv.compact_transaction.initial_state +
                                             static_cast<std::size_t>(h) * (128u * 128u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_init = fast_cb::makeSlcBufferRsrc(init_head);
                    const uint4 s0u = fast_cb::loadBufSlc4(r_init, mat_off << 2u);
                    const uint4 s1u = fast_cb::loadBufSlc4(r_init, (mat_off << 2u) | 16u);
#else
                    const uint4 s0u = fast_cb::loadG4<true>(init_head + mat_off);
                    const uint4 s1u = fast_cb::loadG4<true>(init_head + mat_off + 4u);
#endif
                    const float4 s0 = make_float4(
                        __uint_as_float(s0u.x), __uint_as_float(s0u.y),
                        __uint_as_float(s0u.z), __uint_as_float(s0u.w));
                    const float4 s1 = make_float4(
                        __uint_as_float(s1u.x), __uint_as_float(s1u.y),
                        __uint_as_float(s1u.z), __uint_as_float(s1u.w));
                    state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                    state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                    auto *cp0_4 = reinterpret_cast<float4 *>(compact_head + cp_offset_f + mat_off);
                    fast_cb::storeG4NT(cp0_4, s0);
                    fast_cb::storeG4NT(cp0_4 + 1, s1);
                }

                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane((live - r_base < 8) ? (live - r_base) : 8);
                    const int r_slot = tid >> 7; // 0..7 (ALL 8 rows staged simultaneously in 1024 threads!)
                    const int l128 = tid & 127;

                    if (r_slot < r_cnt)
                    {
                        const float *raw_row = inv.gdn_recurrence_in +
                                               static_cast<std::size_t>(r_base + r_slot) * static_cast<std::size_t>(n_qkv);
                        const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(l128);
                        const float qv = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                        const float kv = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                        shared.rec.q_rows[r_slot][l128] = qv;
                        shared.rec.k_rows[r_slot][l128] = kv;
                        if (inv.use_qk_l2norm)
                        {
#pragma clang fp contract(off)
                            float q_sq = qv * qv;
                            float k_sq = kv * kv;
#if defined(__GFX9__)
#pragma unroll
                            for (int off = 32; off > 0; off >>= 1)
                            {
                                q_sq += __shfl_xor(q_sq, off);
                                k_sq += __shfl_xor(k_sq, off);
                            }
                            if ((l128 & 63) == 0)
                            {
                                shared.rec.sg_q[r_slot][l128 >> 6] = q_sq;
                                shared.rec.sg_k[r_slot][l128 >> 6] = k_sq;
                            }
#else
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                            {
                                q_sq += __shfl_xor(q_sq, off, 32);
                                k_sq += __shfl_xor(k_sq, off, 32);
                            }
                            if ((l128 & 31) == 0)
                            {
                                shared.rec.sg_q[r_slot][l128 >> 5] = q_sq;
                                shared.rec.sg_k[r_slot][l128 >> 5] = k_sq;
                            }
#endif
                        }
                        if (l128 < vi_cnt)
                        {
                            shared.rec.v_rows[r_slot][l128] = __uint_as_float(fast_cb::loadG32<false>(
                                raw_row + static_cast<std::size_t>(2 * key_span) +
                                static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + l128)));
                        }
                        if (l128 == 0)
                        {
                            const int row = r_base + r_slot;
                            const float a_raw = inv.a_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                          static_cast<std::size_t>(h)];
                            const float x = a_raw + inv.dt_bias[h];
                            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                            shared.rec.decay[r_slot] = expf(inv.A_log[h] * sp);
                            const float b_raw = inv.b_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                          static_cast<std::size_t>(h)];
                            shared.rec.beta[r_slot] = 1.0f / (1.0f + expf(-b_raw));
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (r_slot < r_cnt)
                    {
                        float q_inv = rsqrtf(128.0f);
                        float k_inv = 1.0f;
                        if (inv.use_qk_l2norm)
                        {
#pragma clang fp contract(off)
#if defined(__GFX9__)
                            const float q_total = shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1];
                            const float k_total = shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1];
#else
                            const float q_total = (shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1]) +
                                                  (shared.rec.sg_q[r_slot][2] + shared.rec.sg_q[r_slot][3]);
                            const float k_total = (shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1]) +
                                                  (shared.rec.sg_k[r_slot][2] + shared.rec.sg_k[r_slot][3]);
#endif
                            q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                            k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                        }
                        shared.rec.q_rows[r_slot][l128] *= q_inv;
                        const float kn = inv.use_qk_l2norm
                            ? (shared.rec.k_rows[r_slot][l128] * k_inv) : shared.rec.k_rows[r_slot][l128];
                        if (inv.use_qk_l2norm)
                            shared.rec.k_rows[r_slot][l128] = kn;
                        if (retain_rec && chunk == 0)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(r_base + r_slot) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[l128] = kn;
                            if (l128 == 0)
                                record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = shared.rec.decay[r_slot];
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (rec_active)
                    {
                        const std::size_t out_base_off =
                            static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
#pragma unroll 1
                        for (int r = 0; r < r_cnt; ++r)
                        {
                            const int row = r_base + r;
                            const float decay = shared.rec.decay[r];
                            const float beta = shared.rec.beta[r];
                            const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[r] + key_begin);
                            const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[r] + key_begin + 4);
                            const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[r] + key_begin);
                            const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[r] + key_begin + 4);
                            const float v_val = shared.rec.v_rows[r][local_vi];

                            {
#pragma clang fp contract(off)
                                state[0] = state[0] * decay;
                                state[1] = state[1] * decay;
                                state[2] = state[2] * decay;
                                state[3] = state[3] * decay;
                                state[4] = state[4] * decay;
                                state[5] = state[5] * decay;
                                state[6] = state[6] * decay;
                                state[7] = state[7] * decay;
                            }
                            const float kv_dot = gdn1024OrderedQuarterFold16(
                                gdn1024OrderedQuarterDot8(state, k4_0, k4_1, segment, quarter));
                            const float delta = (v_val - kv_dot) * beta;
                            if (retain_rec && group_lane == 0)
                            {
                                float *record_ptr = compact_head + rec_offset_f +
                                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                                record_ptr[inv.compact_transaction.geometry.recordCorrectionOffsetFloats() +
                                           static_cast<std::size_t>(vi)] = delta;
                            }

                            {
#pragma clang fp contract(off)
                                state[0] = fmaf(delta, k4_0.x, state[0]);
                                state[1] = fmaf(delta, k4_0.y, state[1]);
                                state[2] = fmaf(delta, k4_0.z, state[2]);
                                state[3] = fmaf(delta, k4_0.w, state[3]);
                                state[4] = fmaf(delta, k4_1.x, state[4]);
                                state[5] = fmaf(delta, k4_1.y, state[5]);
                                state[6] = fmaf(delta, k4_1.z, state[6]);
                                state[7] = fmaf(delta, k4_1.w, state[7]);
                            }
                            const float out_val = gdn1024OrderedQuarterFold16(
                                gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                            if (group_lane == 0)
                                inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) + out_base_off] = out_val;

                            const unsigned completed = static_cast<unsigned>(row + 1);
                            const bool write_cp =
                                full_snapshots || ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                            if (write_cp)
                            {
                                const std::size_t cp_slot = full_snapshots
                                    ? static_cast<std::size_t>(completed)
                                    : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                                auto *cp_ptr4 = reinterpret_cast<float4 *>(
                                    compact_head + cp_offset_f + cp_slot * static_cast<std::size_t>(cp_stride_f) + mat_off);
                                fast_cb::storeG4NT(cp_ptr4, make_float4(state[0], state[1], state[2], state[3]));
                                fast_cb::storeG4NT(cp_ptr4 + 1, make_float4(state[4], state[5], state[6], state[7]));
                            }
                        }
                    }
                    if (r_base + 8 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                if (chunk == 0 && tid == 0)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage,
                        head_stride_f,
                        inv.compact_transaction.encoding,
                        ret_prog,
                        tx_rows_cap,
                        inv.compact_transaction.generation,
                        inv.compact_transaction.layout,
                        inv.compact_transaction.arithmetic,
                        h,
                        static_cast<unsigned>(live),
                        static_cast<unsigned>(live));
                }
                if (chunk_idx + gdim < total_chunks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, bid < total_chunks);
        }

        // =====================================================================
        // Phase 6b: 8-Head/CTA Exact 0-ULP GatedRMSNorm + SingleQ8 (12 CTAs, 1 pass!)
        // =====================================================================
        const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t)));
        {
            const int total_heads = live * n_v;
            const int total_groups = (total_heads + 7) >> 3;
            const int hslot = tid >> 7; // 0..7
            const int l128 = tid & 127;
            for (int grp = bid; grp < total_groups; grp += gdim)
            {
                const int task = grp * 8 + hslot;
                const bool active = (task < total_heads);
                std::size_t head_off = 0u;
                float val = 0.0f;
                if (active)
                {
                    const int row = task / n_v;
                    const int h = task - row * n_v;
                    head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) +
                               static_cast<std::size_t>(h) * 128u;
                    val = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(l128)));
                    float sq = device_fp32_contract::multiply(val, val);
#if defined(__GFX9__)
#pragma unroll
                    for (int off = 32; off > 0; off >>= 1)
                        sq = device_fp32_contract::add(sq, __shfl_xor(sq, off));
                    if ((l128 & 63) == 0)
                        shared.norm.sg_sq[hslot][l128 >> 6] = sq;
#else
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sq = device_fp32_contract::add(sq, __shfl_xor(sq, off, 32));
                    if ((l128 & 31) == 0)
                        shared.norm.sg_sq[hslot][l128 >> 5] = sq;
#endif
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (active)
                {
#if defined(__GFX9__)
                    const float total = shared.norm.sg_sq[hslot][0] + shared.norm.sg_sq[hslot][1];
#else
                    const float w0 = device_fp32_contract::add(shared.norm.sg_sq[hslot][0], shared.norm.sg_sq[hslot][1]);
                    const float w1 = device_fp32_contract::add(shared.norm.sg_sq[hslot][2], shared.norm.sg_sq[hslot][3]);
                    const float total = device_fp32_contract::add(w0, w1);
#endif
                    const float inv_rms = rsqrtf(
                        device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                    const float gamma_raw = inv.ssm_norm_gamma[l128];
                    const float gamma_eff = inv.ssm_norm_subtract_one ? (1.0f + gamma_raw) : gamma_raw;
                    const float gate_val = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(l128)));
                    float gate_act = gate_val;
                    if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                    {
                        const float denom = 1.0f + expf(-gate_val);
                        const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gate_val : 1.0f;
                        gate_act = num / denom;
                    }
                    const float norm_val = (val * inv_rms) * gamma_eff;
                    const float out_val = norm_val * gate_act;
                    inv.attn_output[head_off + static_cast<std::size_t>(l128)] = out_val;

                    const std::size_t elem_off = head_off + static_cast<std::size_t>(l128);
                    const std::size_t blk_off = elem_off >> 5;
                    quantizeBlock32Exact(out_val, gdn_out_q8, gdn_out_meta, elem_off, blk_off);
                }
                if (grp + gdim < total_groups)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, bid < total_groups);
        }

        // =====================================================================
        // Phase 7: 1024B/Wave Contiguous Q8_0 / Quant ssm_out [H, N_z]
        // =====================================================================
        {
            const int c_begin = (bid * H) / gdim;
            const int c_end = ((bid + 1) * H) / gdim;
            const int my_cols = c_end - c_begin;
            if (my_cols > 0)
            {
                const int max_chunk = denseBalancedMaxChunkCols<OutCB>(n_z, inv.w_out.k_partitions);
                const int n_sub = (my_cols + max_chunk - 1) / max_chunk;
                const int step = (my_cols + n_sub - 1) / n_sub;
                const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
                const DirectRowMajorStore st{inv.attn_proj_out, H};
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
                auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
                const int r_step = stageMaxRows1024(n_z);
#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += r_step)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane(
                        (live - r_base < r_step) ? (live - r_base) : r_step);
                    std::int8_t *lds_q8 = nullptr;
                    float2 *lds_meta = nullptr;
                    stageActQ8Chunk1024(gdn_out_q8, gdn_out_meta, r_base, r_cnt, n_z, lds_raw, lds_q8, lds_meta);
#pragma unroll 1
                    for (int sc = c_begin; sc < c_end; sc += step)
                    {
                        const int chunk_n = (c_end - sc < step) ? (c_end - sc) : step;
                        denseQuantisedProjStagedChunk1024<OutCB>(
                            up_out, inv.w_out.k_partitions, sc, chunk_n, r_base, r_cnt, n_z,
                            lds_q8, lds_meta, decoder, lds_fold, st);
                        if (sc + step < c_end)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (r_base + r_step < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
    }

} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
