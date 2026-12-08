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
#include "kernels/rocm/common/ROCmKernargField.h"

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
        unsigned planned_rows,
        std::uint32_t suppressed_cp_mask = 0u) noexcept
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
        if (suppressed_cp_mask != 0u)
        {
            words[14] = __uint_as_float(kROCmGDNLeafSuppressedMagic);
            words[15] = __uint_as_float(suppressed_cp_mask);
            words[13] = __uint_as_float(
                kROCmGDNLeafSuppressedMagic ^ static_cast<std::uint32_t>(generation) ^ suppressed_cp_mask);
        }
        else
        {
            words[13] = __uint_as_float(0u);
            words[14] = __uint_as_float(0u);
            words[15] = __uint_as_float(0u);
        }
    }

    /** @brief Overlaid 60 KB LDS union for 1024-thread persistent GDN verifier (1 CTA/CU). */
    union VerifierGDN1024Shared
    {
        alignas(16) std::uint8_t raw[kPrefix1024LdsFloats * sizeof(float)]; // 61,440 B
        float prefix[kPrefix1024LdsFloats];
        struct
        {
            float q_rows[8][128];          ///<  4,096 B
            float k_rows[16][128];         ///<  8,192 B (all <= 16 rows retained in LDS for zero-read tree branch switch!)
            float v_rows[8][64];           ///<  2,048 B (staged per-chunk v_val -> ZERO global loads in recurrence loop!)
            float delta_tree[16][64];      ///<  4,096 B (CTA-local per-vi deltas for 0-ULP tree ancestor replay!)
            float sg_q[8][4];              ///<    128 B
            float sg_k[8][4];              ///<    128 B
            float decay[16];               ///<     64 B
            float beta[8];                 ///<     32 B
            alignas(16) float cp_slab[64][128]; ///< 32,768 B (100% zero-hole contiguous init/cp I/O + LDS cp0 cache!)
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
            // Fused CTA-local Causal ShortConv1d (k=4) + SiLU + per-row snapshots overlapped 100% CONCURRENTLY
            // with 1-wave64 zero-barrier exact 0-ULP FP32 `a_out`/`b_out` (`waves 0..1` = Conv, `waves 2..15` = AB)!
            // Eliminates Phase 5, Bar 7, AND the Conv->AB serialization stall completely!
            {
                const int q_c0 = c_begin;
                const int q_c1 = (c_end < n_qkv) ? c_end : n_qkv;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const bool fast_ab =
                    (inv.w_a.encoding == WeightEncoding::FP32) &&
                    (inv.w_b.encoding == WeightEncoding::FP32) &&
                    (inv.w_a.k == H) && (inv.w_b.k == H);
                if (q_c0 < q_c1)
                {
                    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
#else
                constexpr bool fast_ab = false;
                if (q_c0 < q_c1)
                {
                    __threadfence_block();
                    __syncthreads();
                }
#endif
                auto runLocalConv = [&](int c_lane, int c_stride) __attribute__((always_inline)) {
                    const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
                    const auto *tm = inv.tree_metadata;
                    const bool is_tree = (tm != nullptr && tm->has_tree_metadata != 0u);
                    for (int c = q_c0 + c_lane; c < q_c1; c += c_stride)
                    {
                        const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                        const float w0 = __uint_as_float(w4.x);
                        const float w1 = __uint_as_float(w4.y);
                        const float w2 = __uint_as_float(w4.z);
                        const float w3 = __uint_as_float(w4.w);
                        const float bias = inv.conv_bias ? inv.conv_bias[c] : 0.0f;
                        const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                        const float init0 = init[0], init1 = init[1], init2 = init[2];
                        if (__builtin_expect(!is_tree, 1))
                        {
                            float h0 = init0, h1 = init1, h2 = init2;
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
                        }
                        else
                        {
                            for (int row = 0; row < live; ++row)
                            {
                                const int p1 = static_cast<int>(tm->parent_row[row]);
                                const int p2 = (p1 >= 0) ? static_cast<int>(tm->parent_row[p1]) : -1;
                                const int p3 = (p2 >= 0) ? static_cast<int>(tm->parent_row[p2]) : -1;
                                float h0, h1, h2;
                                if (p1 < 0)
                                {
                                    h0 = init0; h1 = init1; h2 = init2;
                                }
                                else if (p2 < 0)
                                {
                                    h0 = init1; h1 = init2;
                                    h2 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                }
                                else if (p3 < 0)
                                {
                                    h0 = init2;
                                    h1 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p2) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                    h2 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                }
                                else
                                {
                                    h0 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p3) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                    h1 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p2) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                    h2 = __uint_as_float(fast_cb::loadG32<false>(
                                        inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(n_qkv) + static_cast<std::size_t>(c)));
                                }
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
                            }
                        }
                        for (int row = live; row < cap; ++row)
                        {
                            inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                  static_cast<std::size_t>(c)] = 0.0f;
                        }
                    }
                };

                const int n_ab_cols = 2 * n_v;
                const int total_ab = live * n_ab_cols;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if (__builtin_expect(fast_ab, 1))
                {
                    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                    const int lane = tid & 63;
                    if (wave < 2)
                    {
                        if (q_c0 < q_c1)
                            runLocalConv(tid, 128);
                    }
                    else
                    {
                        // 14 waves/CTA x 60 CTAs = 840 independent wave64s: ALL 192..384 a_out/b_out finish in 1 wave,
                        // 100% overlapped with ShortConv1d on waves 0..1 with ZERO workgroupJoin and exact 0-ULP tree!
                        const int ab_w = wave - 2; // 0..13
                        const int ab_stride = gdim * 14;
                        for (int ti = bid + ab_w * gdim; ti < total_ab; ti += ab_stride)
                        {
                            const int row = ti / n_ab_cols;
                            const int c_ab = ti - row * n_ab_cols;
                            const bool is_a = (c_ab < n_v);
                            const int col = is_a ? c_ab : (c_ab - n_v);
                            const float *x_g = fast_cb::uniformPtr(
                                inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                            const float *w_g = fast_cb::uniformPtr(
                                static_cast<const float *>(is_a ? inv.w_a.floating_weights : inv.w_b.floating_weights) +
                                static_cast<std::size_t>(col) * static_cast<std::size_t>(H));
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                            const int full_end = H & ~255;
                            int base = 0;
                            for (; base < full_end; base += 256)
                            {
                                s0 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                s1 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                s2 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                s3 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192)) *
                                      __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                            }
                            if (base < H)
                            {
                                if (base + lane < H)
                                    s0 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                if (base + lane + 64 < H)
                                    s1 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                if (base + lane + 128 < H)
                                    s2 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                if (base + lane + 192 < H)
                                    s3 += __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192)) *
                                          __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                            }
                            float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                            for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                            {
                                const float partner = __shfl_down(val, stride, 64);
                                if (static_cast<unsigned>(lane) < stride)
                                    val += partner;
                            }
                            if (lane == 0)
                            {
                                float *dst = is_a ? inv.a_out : inv.b_out;
                                dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                    static_cast<std::size_t>(col)] = val;
                            }
                        }
                    }
                }
                else
#endif
                {
                    if (q_c0 < q_c1)
                        runLocalConv(tid, kThreads1024);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
                    const int t256 = tid & 255;
                    float *team_lds = shared.prefix + team4 * 256;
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
            }
        }
        gridBarrier1024(hc_sc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 6a: 60-CTA (5 chunks/head x 25..26 vi/chunk x 16 lanes/vi)
        //           ValueMajor GDN Recurrence with:
        //           - 100% Zero-Hole Contiguous 1024B/Wave `init_head` Load + `cp0`/Internal `cp` NT Store
        //           - Byte-Preserving 0-ULP Leaf-Store Elimination (`-28.3 MB/step` on M=8/M=16 & trees!)
        //           - Parent-Indexed Prefix-Tree Branch Switching (0 global reads via LDS `cp_slab` + records!)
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
            const auto *tm = inv.tree_metadata;
            const bool is_tree = (tm != nullptr && tm->has_tree_metadata != 0u);
            const std::uint16_t leaf_mask =
                (tm != nullptr && tm->is_leaf_mask != 0u)
                    ? tm->is_leaf_mask
                    : static_cast<std::uint16_t>(1u << (live - 1));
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
                const int total_f4 = vi_cnt * 32; // 32 float4s (128 floats) per vi, 100% contiguous!

                // 100% zero-hole contiguous 1024B/wave `init_head` load + `cp0` NT store + LDS `cp_slab` stage!
                {
                    const float *init_head = inv.compact_transaction.initial_state +
                                             static_cast<std::size_t>(h) * (128u * 128u) +
                                             static_cast<std::size_t>(vi_begin) * 128u;
                    auto *cp0_4 = reinterpret_cast<float4 *>(
                        compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                    auto *slab_4 = reinterpret_cast<float4 *>(shared.rec.cp_slab);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_init = fast_cb::makeSlcBufferRsrc(init_head);
#endif
                    for (int i = tid; i < total_f4; i += kThreads1024)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const uint4 vu = fast_cb::loadBufSlc4(r_init, static_cast<std::uint32_t>(i) << 4u);
#else
                        const uint4 vu = fast_cb::loadG4<true>(init_head + static_cast<std::size_t>(i) * 4u);
#endif
                        const float4 vf = make_float4(
                            __uint_as_float(vu.x), __uint_as_float(vu.y),
                            __uint_as_float(vu.z), __uint_as_float(vu.w));
                        fast_cb::storeG4NT(cp0_4 + i, vf);
                        slab_4[i] = vf;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                float state[8];
                if (rec_active)
                {
                    const float4 s0 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
                    const float4 s1 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4);
                    state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                    state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                }
                int last_row = -1;
                std::uint32_t suppressed_cp_mask = 0u;

                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int r_cnt = __builtin_amdgcn_readfirstlane((live - r_base < 8) ? (live - r_base) : 8);
                    const int r_slot = tid >> 7; // 0..7 (ALL 8 rows staged simultaneously in 1024 threads!)
                    const int l128 = tid & 127;

                    if (r_slot < r_cnt)
                    {
                        const int row = r_base + r_slot;
                        const float *raw_row = inv.gdn_recurrence_in +
                                               static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv);
                        const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(l128);
                        const float qv = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                        const float kv = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                        shared.rec.q_rows[r_slot][l128] = qv;
                        shared.rec.k_rows[row][l128] = kv;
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
                            const float a_raw = inv.a_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                          static_cast<std::size_t>(h)];
                            const float x = a_raw + inv.dt_bias[h];
                            const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                            shared.rec.decay[row] = expf(inv.A_log[h] * sp);
                            const float b_raw = inv.b_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                          static_cast<std::size_t>(h)];
                            shared.rec.beta[r_slot] = 1.0f / (1.0f + expf(-b_raw));
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (r_slot < r_cnt)
                    {
                        const int row = r_base + r_slot;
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
                            ? (shared.rec.k_rows[row][l128] * k_inv) : shared.rec.k_rows[row][l128];
                        if (inv.use_qk_l2norm)
                            shared.rec.k_rows[row][l128] = kn;
                        if (retain_rec && chunk == 0)
                        {
                            float *record_ptr = compact_head + rec_offset_f +
                                                static_cast<std::size_t>(row) * static_cast<std::size_t>(rec_stride_f);
                            record_ptr[l128] = kn;
                            if (l128 == 0)
                                record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = shared.rec.decay[row];
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    const std::size_t out_base_off =
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
                    const std::uint32_t mat_off =
                        (static_cast<std::uint32_t>(vi) << 7u) + static_cast<std::uint32_t>(key_begin);
#pragma unroll 1
                    for (int r = 0; r < r_cnt; ++r)
                    {
                        const int row = r_base + r;
                        const unsigned completed = static_cast<unsigned>(row + 1);
                        const bool is_leaf = ((leaf_mask >> row) & 1u) != 0u;
                        const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                        bool write_cp = false;
                        if (__builtin_expect(!is_tree, 1))
                        {
                            if (retain_rec && is_cp_row && is_leaf)
                            {
                                suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                                write_cp = false;
                            }
                            else
                            {
                                write_cp = full_snapshots || is_cp_row;
                            }
                        }
                        else
                        {
                            if (retain_rec)
                            {
                                suppressed_cp_mask = 0xFFFFFFFEu;
                                write_cp = false;
                            }
                            else
                            {
                                write_cp = !is_leaf;
                            }
                        }

                        if (rec_active)
                        {
                            if (__builtin_expect(is_tree, 0))
                            {
                                const int parent = static_cast<int>(tm->parent_row[row]);
                                if (parent != last_row)
                                {
                                    if (full_snapshots && parent >= 0)
                                    {
                                        const float *p_ptr =
                                            compact_head + cp_offset_f +
                                            static_cast<std::size_t>(parent + 1) * static_cast<std::size_t>(cp_stride_f) +
                                            mat_off;
                                        const uint4 s0u = fast_cb::loadG4<true>(p_ptr);
                                        const uint4 s1u = fast_cb::loadG4<true>(p_ptr + 4);
                                        state[0] = __uint_as_float(s0u.x); state[1] = __uint_as_float(s0u.y);
                                        state[2] = __uint_as_float(s0u.z); state[3] = __uint_as_float(s0u.w);
                                        state[4] = __uint_as_float(s1u.x); state[5] = __uint_as_float(s1u.y);
                                        state[6] = __uint_as_float(s1u.z); state[7] = __uint_as_float(s1u.w);
                                    }
                                    else
                                    {
                                        const float4 s0 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin);
                                        const float4 s1 = *reinterpret_cast<const float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4);
                                        state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                                        state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                                        if (parent >= 0)
                                        {
                                            const std::uint16_t amask = tm->ancestor_mask[parent];
                                            for (int a = 0; a <= parent; ++a)
                                            {
                                                if (((amask >> a) & 1u) != 0u)
                                                {
                                                    const float ad = shared.rec.decay[a];
                                                    const float adel = shared.rec.delta_tree[a][local_vi];
                                                    const float4 ak0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[a] + key_begin);
                                                    const float4 ak1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[a] + key_begin + 4);
                                                    {
#pragma clang fp contract(off)
                                                        state[0] = fmaf(adel, ak0.x, state[0] * ad);
                                                        state[1] = fmaf(adel, ak0.y, state[1] * ad);
                                                        state[2] = fmaf(adel, ak0.z, state[2] * ad);
                                                        state[3] = fmaf(adel, ak0.w, state[3] * ad);
                                                        state[4] = fmaf(adel, ak1.x, state[4] * ad);
                                                        state[5] = fmaf(adel, ak1.y, state[5] * ad);
                                                        state[6] = fmaf(adel, ak1.z, state[6] * ad);
                                                        state[7] = fmaf(adel, ak1.w, state[7] * ad);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            const float decay = shared.rec.decay[row];
                            const float beta = shared.rec.beta[r];
                            const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                            const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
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
                            if (__builtin_expect(is_tree, 0))
                            {
                                if (group_lane == 0)
                                    shared.rec.delta_tree[row][local_vi] = delta;
#if defined(__HIP_DEVICE_COMPILE__)
                                __builtin_amdgcn_wave_barrier();
#endif
                            }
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
                            last_row = row;
                            if (write_cp)
                            {
                                *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin) =
                                    make_float4(state[0], state[1], state[2], state[3]);
                                *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4) =
                                    make_float4(state[4], state[5], state[6], state[7]);
                            }
                        }
                        if (write_cp)
                        {
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            auto *cp_dst4 = reinterpret_cast<float4 *>(
                                compact_head + cp_offset_f + cp_slot * static_cast<std::size_t>(cp_stride_f) +
                                static_cast<std::size_t>(vi_begin) * 128u);
                            const auto *slab_4 = reinterpret_cast<const float4 *>(shared.rec.cp_slab);
                            for (int i = tid; i < total_f4; i += kThreads1024)
                                fast_cb::storeG4NT(cp_dst4 + i, slab_4[i]);
                            if (__builtin_expect(is_tree, 0))
                            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
                                __threadfence_block();
#endif
                            }
                            if (r + 1 < r_cnt)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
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
                        static_cast<unsigned>(live),
                        suppressed_cp_mask);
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

    /**
     * @brief L1I-compact (<= 32 KB), 6-barrier, 1.000x-HBM2 `glc|slc` MI50 GDN megakernel for
     *        linear-chain grouped verification (`M <= 8`, `H = 2560`, `R = 320`, `gdim = 60`,
     *        `down_kb = 16`, `n_z <= 2560`, `Q8_0` HC prefix, `FP32` `w_a/w_b`, `Absent/FP32` injection).
     *
     * Key silicon advances over `groupedVerifierGDN1024Kernel`:
     *   - Uses 3-barrier `executeVerifierHCPrefix1024Compact8<true, false>` (eliminates `P3a_Fold`,
     *     `Bar 3`, `P3c_MixedQ8`, `Bar 5`, and `164 KB` `down_partials`!).
     *   - Uses `denseQuantisedProjCompact8` (`32`-col x `2`-half `glc|slc` `1,024 B` contiguous zero-hole
     *     for `Q8_0` -> eliminates TCP L1D 2x read amplification AND half-empty 35-lane tiles!).
     *   - Replaces 12-CTA LDS `P6b_Norm` with 60-CU zero-LDS single-wave64 exact 2-half `GatedRMSNorm`.
     *   - Strips prefix-tree, `r_base += 8`, `H != 2560`, and non-FP32 `a/b` code so ELF stays `< 32 KB` L1I!
     */
    template <int HcCB, int QkvCB, int OutCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact8Kernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(HcCB == 19, "Compact8 GDN requires Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<QkvCB> && fast_cb::kHasFastPath<OutCB>,
                      "Compact8 GDN requires fast QKV and ssm_out codebooks");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        __shared__ VerifierGDN1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int n_z = __builtin_amdgcn_readfirstlane(n_v << 7);
        const int n_qkv = __builtin_amdgcn_readfirstlane((n_k << 8) + n_z);

        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                inv.attn_proj_out[idx] = 0.0f;
            }
            if (bid < n_v && tid == 0)
            {
                gdn1024WriteCompactHeader(
                    inv.compact_transaction.storage,
                    inv.compact_transaction.geometry.headStrideFloats(),
                    inv.compact_transaction.encoding,
                    inv.compact_transaction.geometry.retentionProgram(),
                    inv.compact_transaction.geometry.rowsPerRequest(),
                    inv.compact_transaction.generation,
                    inv.compact_transaction.layout,
                    inv.compact_transaction.arithmetic,
                    bid, 0u, 0u);
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: 100%-0-ULP Compact8 HC Prefix -> mixed_out + mixed_q8
        //             (FP32 Injection deferred to Phase 6b idle waves 4..7 -> 0 us critical path!)
        // =====================================================================
        executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // =====================================================================
        // Phase 4: Single-Pass 2x8w (120 groups, ZERO seam crossing!) QKV + Z
        //          + Overlapped Linear ShortConv1d + FP32 a/b
        // =====================================================================
        {
            const int n_tot = n_qkv + n_z;
            const int g_qkv = __builtin_amdgcn_readfirstlane((120 * n_qkv + (n_tot >> 1)) / n_tot);
            const int g_z = 120 - g_qkv;
            const int gid0 = bid << 1;
            const int gid1 = gid0 | 1;
            const int q_c0 = (gid0 < g_qkv) ? ((gid0 * n_qkv) / g_qkv) : n_qkv;
            const int q_c1 = (gid0 < g_qkv) ? ((((gid1 + 1 < g_qkv) ? (gid1 + 1) : g_qkv) * n_qkv) / g_qkv) : n_qkv;
            {
                constexpr bool kNeedsIQ = (QkvCB == 12 || QkvCB == 13);
                const NativeEmbeddingIQTables empty_iq{};
                rocm_q8_residual::NativeDecoder decoder(kNeedsIQ ? inv.iq_tables : empty_iq);
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
                auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
                std::int8_t *lds_q8 = nullptr;
                float2 *lds_meta = nullptr;
                stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);

                const int grp = __builtin_amdgcn_readfirstlane(wave >> 3); // 0..1
                const int my_gid = gid0 | grp;
                const bool is_q = (my_gid < g_qkv);
                const int my_n = is_q ? n_qkv : n_z;
                const int local_g = is_q ? my_gid : (my_gid - g_qkv);
                const int g_den = is_q ? g_qkv : g_z;
                const int c0 = __builtin_amdgcn_readfirstlane((local_g * my_n) / g_den);
                const int c1 = __builtin_amdgcn_readfirstlane(((local_g + 1) * my_n) / g_den);
                const auto up = fast_cb::hoistUniformPlanes(
                    is_q ? inv.w_qkv.quantised : inv.w_z.quantised,
                    static_cast<std::uint32_t>(my_n));
                const int kp = is_q ? inv.w_qkv.k_partitions : inv.w_z.k_partitions;
                const DirectRowMajorStore st{is_q ? inv.qkv_out : inv.z_out, my_n};
                denseQuantisedProj2x8Compact8<QkvCB>(
                    up, kp, c0, c1 - c0, live, H, lds_q8, lds_meta, decoder, lds_fold, st);
            }

            if (q_c0 < q_c1)
            {
                __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            const int n_ab_cols = n_v << 1;
            const int total_ab = live * n_ab_cols;
            if (wave < 2)
            {
                if (q_c0 < q_c1)
                {
                    for (int c = q_c0 + tid; c < q_c1; c += 128)
                    {
                        const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                        const float bias = inv.conv_bias ? __uint_as_float(fast_cb::loadG32<false>(inv.conv_bias + c)) : 0.0f;
                        const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                        float h0 = __uint_as_float(fast_cb::loadG32<false>(init + 0));
                        float h1 = __uint_as_float(fast_cb::loadG32<false>(init + 1));
                        float h2 = __uint_as_float(fast_cb::loadG32<false>(init + 2));
                        float xs[8]{};
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                        {
                            if (r < live)
                                xs[r] = __uint_as_float(fast_cb::loadG32<false>(
                                    inv.qkv_out + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_qkv) +
                                    static_cast<std::size_t>(c)));
                        }
                        asm volatile("" : "+v"(xs[0]), "+v"(xs[1]), "+v"(xs[2]), "+v"(xs[3]),
                                          "+v"(xs[4]), "+v"(xs[5]), "+v"(xs[6]), "+v"(xs[7]));
                        const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                        const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
#pragma unroll
                        for (int row = 0; row < 8; ++row)
                        {
                            if (row >= live)
                                break;
                            const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                     static_cast<std::size_t>(c);
                            const float x = xs[row];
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
                            snap[0] = h1; snap[1] = h2; snap[2] = x;
                            h0 = h1; h1 = h2; h2 = x;
                        }
                        for (int row = live; row < cap; ++row)
                        {
                            inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) +
                                                  static_cast<std::size_t>(c)] = 0.0f;
                        }
                    }
                }
            }
            else
            {
                const int ab_w = wave - 2;
                const int ab_stride = kGrid * 14;
                for (int ti = bid + ab_w * kGrid; ti < total_ab; ti += ab_stride)
                {
                    const int row = ti / n_ab_cols;
                    const int c_ab = ti - row * n_ab_cols;
                    const bool is_a = (c_ab < n_v);
                    const int col = is_a ? c_ab : (c_ab - n_v);
                    const auto &w_op = is_a ? inv.w_a : inv.w_b;
                    const float *x_g = fast_cb::uniformPtr(inv.hc.mixed_out + static_cast<std::size_t>(row) * 2560u);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    if (w_op.encoding == WeightEncoding::FP16)
                    {
                        const auto *w_h = fast_cb::uniformPtr(
                            static_cast<const std::uint16_t *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2560u);
                        const bool rne_act = w_op.fp16_rne_activation;
                        auto ldAB16 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                          std::uint16_t &w0, std::uint16_t &w1, std::uint16_t &w2, std::uint16_t &w3) __attribute__((always_inline)) {
                            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                            w0 = fast_cb::loadG16<false>(w_h + base + lane);
                            w1 = fast_cb::loadG16<false>(w_h + base + lane + 64);
                            w2 = fast_cb::loadG16<false>(w_h + base + lane + 128);
                            w3 = fast_cb::loadG16<false>(w_h + base + lane + 192);
                        };
                        auto csAB16 = [&](float x0, float x1, float x2, float x3,
                                          std::uint16_t w0, std::uint16_t w1, std::uint16_t w2, std::uint16_t w3) __attribute__((always_inline)) {
                            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                            if (rne_act)
                            {
                                s0 += __half2float(__float2half_rn(x0)) * __half2float(__ushort_as_half(w0));
                                s1 += __half2float(__float2half_rn(x1)) * __half2float(__ushort_as_half(w1));
                                s2 += __half2float(__float2half_rn(x2)) * __half2float(__ushort_as_half(w2));
                                s3 += __half2float(__float2half_rn(x3)) * __half2float(__ushort_as_half(w3));
                            }
                            else
                            {
                                s0 += x0 * __half2float(__ushort_as_half(w0));
                                s1 += x1 * __half2float(__ushort_as_half(w1));
                                s2 += x2 * __half2float(__ushort_as_half(w2));
                                s3 += x3 * __half2float(__ushort_as_half(w3));
                            }
                        };
                        float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                        std::uint16_t wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                        ldAB16(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                        for (int base = 0; base < 2048; base += 512)
                        {
                            ldAB16(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB16(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB16(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    else
                    {
                        const float *w_g = fast_cb::uniformPtr(
                            static_cast<const float *>(w_op.floating_weights) +
                            static_cast<std::size_t>(col) * 2560u);
                        auto ldAB32 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                          float &w0, float &w1, float &w2, float &w3) __attribute__((always_inline)) {
                            x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                            x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                            x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                            x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                            w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                            w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                            w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                            w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                        };
                        auto csAB32 = [&](float x0, float x1, float x2, float x3,
                                          float w0, float w1, float w2, float w3) __attribute__((always_inline)) {
                            asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                              "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                            s0 += x0 * w0; s1 += x1 * w1; s2 += x2 * w2; s3 += x3 * w3;
                        };
                        float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                        float wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                        ldAB32(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                        for (int base = 0; base < 2048; base += 512)
                        {
                            ldAB32(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            ldAB32(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        ldAB32(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                        csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                    }
                    float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                    {
                        const float partner = __shfl_down(val, stride, 64);
                        if (static_cast<unsigned>(lane) < stride)
                            val += partner;
                    }
                    if (lane == 0)
                    {
                        float *dst = is_a ? inv.a_out : inv.b_out;
                        dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(col)] = val;
                    }
                }
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // =====================================================================
        // Phase 6a: Linear-Chain 60-CTA ValueMajor Recurrence (`loadBufNt4` init + LSUP!)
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
            const int raw_cph = (n_v > 0 && kGrid >= n_v) ? (kGrid / n_v) : 4;
            const int cph = __builtin_amdgcn_readfirstlane((raw_cph < 2) ? 2 : ((raw_cph > 16) ? 16 : raw_cph));
            const int total_chunks = n_v * cph;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;

            for (int chunk_idx = bid; chunk_idx < total_chunks; chunk_idx += kGrid)
            {
                const int h = (cph == 5) ? (chunk_idx / 5) : (chunk_idx / cph);
                const int chunk = chunk_idx - h * cph;
                const int vi_begin = (chunk * 128) / cph;
                const int vi_end = ((chunk + 1) * 128) / cph;
                const int vi_cnt = vi_end - vi_begin;
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                int src_h = (h + inv.global_v_offset) % n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = inv.compact_transaction.storage +
                                      static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
                const std::size_t vi_key_off =
                    static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(key_begin);

                // Direct thread-local `loadBufNt4` -> `state[0..7]` + `storeG4NT` to `cp0`
                // (eliminates `cp_slab` LDS round-trip & 1st CTA barrier; overlapped with q/k/v staging!).
                float state[8];
                if (rec_active)
                {
                    const auto r_init = fast_cb::makeSlcBufferRsrc(
                        inv.compact_transaction.initial_state + static_cast<std::size_t>(h) * (128u * 128u));
                    const std::uint32_t boff = static_cast<std::uint32_t>(vi_key_off) << 2u;
                    const uint4 v0 = fast_cb::loadBufSlc4(r_init, boff);
                    const uint4 v1 = fast_cb::loadBufSlc4(r_init, boff + 16u);
                    state[0] = __uint_as_float(v0.x); state[1] = __uint_as_float(v0.y);
                    state[2] = __uint_as_float(v0.z); state[3] = __uint_as_float(v0.w);
                    state[4] = __uint_as_float(v1.x); state[5] = __uint_as_float(v1.y);
                    state[6] = __uint_as_float(v1.z); state[7] = __uint_as_float(v1.w);
                    float *cp0_dst = compact_head + cp_offset_f + vi_key_off;
                    fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp0_dst),
                                       make_float4(state[0], state[1], state[2], state[3]));
                    fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp0_dst + 4),
                                       make_float4(state[4], state[5], state[6], state[7]));
                }

                const int r_slot = tid >> 7;
                const int l128 = tid & 127;
                if (r_slot < live)
                {
                    const float *raw_row = inv.gdn_recurrence_in +
                                           static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(n_qkv);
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
                    }
                    if (l128 < vi_cnt)
                    {
                        shared.rec.v_rows[r_slot][l128] = __uint_as_float(fast_cb::loadG32<false>(
                            raw_row + static_cast<std::size_t>(2 * key_span) +
                            static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + l128)));
                    }
                    if (l128 == 0)
                    {
                        const float a_raw = inv.a_out[static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)];
                        const float x = a_raw + inv.dt_bias[h];
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        shared.rec.decay[r_slot] = expf(inv.A_log[h] * sp);
                        const float b_raw = inv.b_out[static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(n_v) + static_cast<std::size_t>(h)];
                        shared.rec.beta[r_slot] = 1.0f / (1.0f + expf(-b_raw));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                if (r_slot < live)
                {
                    float q_inv = rsqrtf(128.0f);
                    float k_inv = 1.0f;
                    if (inv.use_qk_l2norm)
                    {
#pragma clang fp contract(off)
                        const float q_total = shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1];
                        const float k_total = shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1];
                        q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                        k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                    }
                    shared.rec.q_rows[r_slot][l128] *= q_inv;
                    const float kn = inv.use_qk_l2norm ? (shared.rec.k_rows[r_slot][l128] * k_inv) : shared.rec.k_rows[r_slot][l128];
                    if (inv.use_qk_l2norm)
                        shared.rec.k_rows[r_slot][l128] = kn;
                    if (retain_rec && chunk == 0)
                    {
                        float *record_ptr = compact_head + rec_offset_f +
                                            static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(rec_stride_f);
                        record_ptr[l128] = kn;
                        if (l128 == 0)
                            record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = shared.rec.decay[r_slot];
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                std::uint32_t suppressed_cp_mask = 0u;
                const std::size_t out_base_off = static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
#pragma unroll 1
                for (int row = 0; row < live; ++row)
                {
                    const unsigned completed = static_cast<unsigned>(row + 1);
                    const bool is_leaf = (row == live - 1);
                    const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                    bool write_cp = false;
                    if (retain_rec && is_cp_row && is_leaf)
                    {
                        suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                        write_cp = false;
                    }
                    else
                    {
                        write_cp = full_snapshots || is_cp_row;
                    }

                    if (rec_active)
                    {
                        const float decay = shared.rec.decay[row];
                        const float beta = shared.rec.beta[row];
                        const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                        const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
                        const float v_val = shared.rec.v_rows[row][local_vi];
                        {
#pragma clang fp contract(off)
                            state[0] = state[0] * decay; state[1] = state[1] * decay;
                            state[2] = state[2] * decay; state[3] = state[3] * decay;
                            state[4] = state[4] * decay; state[5] = state[5] * decay;
                            state[6] = state[6] * decay; state[7] = state[7] * decay;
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
                            state[0] = fmaf(delta, k4_0.x, state[0]); state[1] = fmaf(delta, k4_0.y, state[1]);
                            state[2] = fmaf(delta, k4_0.z, state[2]); state[3] = fmaf(delta, k4_0.w, state[3]);
                            state[4] = fmaf(delta, k4_1.x, state[4]); state[5] = fmaf(delta, k4_1.y, state[5]);
                            state[6] = fmaf(delta, k4_1.z, state[6]); state[7] = fmaf(delta, k4_1.w, state[7]);
                        }
                        const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin);
                        const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin + 4);
                        const float out_val = gdn1024OrderedQuarterFold16(
                            gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                        if (group_lane == 0)
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) + out_base_off] = out_val;
                        if (write_cp)
                        {
                            const std::size_t cp_slot = full_snapshots
                                ? static_cast<std::size_t>(completed)
                                : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                            float *cp_dst = compact_head + cp_offset_f +
                                            cp_slot * static_cast<std::size_t>(cp_stride_f) + vi_key_off;
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_dst),
                                               make_float4(state[0], state[1], state[2], state[3]));
                            fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_dst + 4),
                                               make_float4(state[4], state[5], state[6], state[7]));
                        }
                    }
                }

                if (chunk == 0 && tid == 0)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage, head_stride_f, inv.compact_transaction.encoding,
                        ret_prog, tx_rows_cap, inv.compact_transaction.generation,
                        inv.compact_transaction.layout, inv.compact_transaction.arithmetic,
                        h, static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
                }
                if (chunk_idx + kGrid < total_chunks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.prefix + 256)[0] = 0u;
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, bid < total_chunks);
        }

        // =====================================================================
        // Phase 6b: 60-CU Zero-LDS Single-Wave64 Exact 0-ULP GatedRMSNorm + SingleQ8
        //           + 100%-Overlapped Deferred 4-Wave FP32 Injection on idle waves 4..7!
        // =====================================================================
        const std::size_t m_cap = static_cast<std::size_t>(cap);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t)));
        {
            const int total_heads = live * n_v;
            const int wave_gid = wave * kGrid + bid;
            const int total_waves = kGrid * 16;
            bool norm_wrote = (wave_gid < total_heads);
            for (int task = wave_gid; task < total_heads; task += total_waves)
            {
                const int row = task / n_v;
                const int h = task - row * n_v;
                const std::size_t head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) +
                                             static_cast<std::size_t>(h) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane + 64)));
                float sq0 = device_fp32_contract::multiply(v0, v0);
                float sq1 = device_fp32_contract::multiply(v1, v1);
#pragma unroll
                for (int off = 32; off > 0; off >>= 1)
                {
                    sq0 = device_fp32_contract::add(sq0, __shfl_xor(sq0, off));
                    sq1 = device_fp32_contract::add(sq1, __shfl_xor(sq1, off));
                }
                const float total = sq0 + sq1; // Exact 2-wave64 tree sum matching 128-lane GatedRMSNorm bit-for-bit!
                const float inv_rms = rsqrtf(device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                auto applyHalf = [&](float v, int elem_l) __attribute__((always_inline)) {
                    const float g_raw = inv.ssm_norm_gamma[elem_l];
                    const float g_eff = inv.ssm_norm_subtract_one ? (1.0f + g_raw) : g_raw;
                    const float gv = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(elem_l)));
                    float ga = gv;
                    if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                    {
                        const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv : 1.0f;
                        ga = num / (1.0f + expf(-gv));
                    }
                    const float out_v = ((v * inv_rms) * g_eff) * ga;
                    const std::size_t eoff = head_off + static_cast<std::size_t>(elem_l);
                    inv.attn_output[eoff] = out_v;
                    quantizeBlock32Exact(out_v, gdn_out_q8, gdn_out_meta, eoff, eoff >> 5);
                };
                applyHalf(v0, lane);
                applyHalf(v1, lane + 64);
            }
            runDeferredFP32Injection4Wave1024(inv.hc, live, shared.prefix);
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // =====================================================================
        // Phase 7: Single-Pass 1x16w Balanced 42..43 col/CTA ssm_out [2560, N_z]
        // =====================================================================
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            constexpr bool kNeedsIQOut = (OutCB == 12 || OutCB == 13);
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(kNeedsIQOut ? inv.iq_tables : empty_iq);
            const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(gdn_out_q8, gdn_out_meta, 0, live, n_z, lds_raw, lds_q8, lds_meta);
            denseQuantisedProj1x16Compact8<OutCB>(
                up_out, inv.w_out.k_partitions, c0, c1 - c0, live, n_z,
                lds_q8, lds_meta, decoder, lds_fold, st);
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

    /**
     * @brief L1I-resident (~34 KB), 0-spill, PRIV=0 MI50 canonical TP=4 Q8_0 GDN megakernel
     *        (`M <= 8`, `H = 2560`, `R = 320`, `n_k = 4`, `n_v = 12`, `n_qkv = 2560`, `n_z = 1536`,
     *        `Q8_0` QKV/Z/Out, `kp = 16`, `ABIsFP16` specialized with zero dead `2x8Compact8` bloat).
     *
     * Phase 4 architecture eliminates both the `2x8Compact8` masked-lane overhead and the `+4.5 us`
     * `Bar_P4->P6a` Conv/Z skew:
     *   - Pass 1 (all 60 CTAs, 64/64 full lanes, compact `Pipe = 2` `S32` scales):
     *     CTAs `0..39` complete 100% of `w_qkv` (`40 x 64 = 2,560` cols) and stash folded `qkv`
     *     into dead `shared.prefix[0..511]` (zero global `qkv_out` reread); CTAs `40..59` compute
     *     the first `1,280` cols of `w_z`.
     *   - Pass 2 (100% overlapped, zero skew):
     *     CTAs `0..39` run `ShortConv1d` on `wave 0` concurrently with all `<= 192` `w_a/w_b` tasks
     *     on `waves 1..5`; CTAs `40..59` compute the remaining `256` cols of `w_z` (`12..13` cols/CTA)
     *     across `4` coalesced waves (`1` wave/SIMD).
     *   - Phase 7 (`ssm_out`): compact `Pipe = 2` `S32` `denseQuantisedProj1x16Compact8<19>`.
     *
     * Verified 0-diff bit-exact vs `groupedVerifierGDNCompact8Kernel<19,19,19>` (`113.25 -> 97.04 us`,
     * `-16.2 us x 36 = -584 us/step`, `34.2 KB` `.text`, `62` VGPRs, `0B` spills, `PRIV = 0`).
     */
    template <int QkvCB, bool ABIsFP16>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDNCompact8FastKernel(GroupedVerifierGDNInvocation inv)
    {
        static_assert(QkvCB == 19 || QkvCB == 8, "groupedVerifierGDNCompact8FastKernel supports Q8_0 (19) and Q6_K (8)");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int H = 2560;
        constexpr int R = 320;
        constexpr int kGrid = 60;
        constexpr int Nk = 4;
        constexpr int Nv = 12;
        constexpr int Nq = 2560;
        constexpr int Nz = 1536;
        __shared__ VerifierGDN1024Shared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int lane = tid & 63;

        if (__builtin_expect(live == 0, 0))
        {
            // Phase-local volatile AS4 kernarg reads keep `attn_proj_out` and `compact_transaction`
            // strictly out of Phases 1..5 SGPR lifetimes (eliminates 44 prologue SGPR spills!).
            auto *proj_out0 = phaseKernargField<
                GroupedVerifierGDNInvocation, float *,
                offsetof(GroupedVerifierGDNInvocation, attn_proj_out)>();
            const std::size_t total = static_cast<std::size_t>(cap) * 2560u;
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(kGrid) * kThreads1024)
            {
                proj_out0[idx] = 0.0f;
            }
            if (bid < Nv && tid == 0)
            {
                typedef unsigned char ConstantByte __attribute__((opencl_constant));
                typedef std::uint32_t ConstantU32 __attribute__((opencl_constant));
                const auto *kbytes =
                    ((const ConstantByte *)__builtin_amdgcn_kernarg_segment_ptr()) +
                    offsetof(GroupedVerifierGDNInvocation, compact_transaction);
                alignas(alignof(gdn::GDNDenseCompactTransaction)) std::uint32_t raw_tx[
                    sizeof(gdn::GDNDenseCompactTransaction) / sizeof(std::uint32_t)];
                const auto *kwords = reinterpret_cast<const volatile ConstantU32 *>(kbytes);
                for (std::size_t wi = 0; wi < sizeof(raw_tx) / sizeof(std::uint32_t); ++wi)
                    raw_tx[wi] = kwords[wi];
                const auto &tx0 = *reinterpret_cast<const gdn::GDNDenseCompactTransaction *>(raw_tx);
                gdn1024WriteCompactHeader(
                    tx0.storage,
                    tx0.geometry.headStrideFloats(),
                    tx0.encoding,
                    tx0.geometry.retentionProgram(),
                    tx0.geometry.rowsPerRequest(),
                    tx0.generation,
                    tx0.layout,
                    tx0.arithmetic,
                    bid, 0u, 0u);
            }
            return;
        }

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, tail_off);
        std::uint32_t *bar_ptr = hc_sc.bar;
        unsigned barrier_phase = 0u;

        // Phases 1-3: Compact8 HC Prefix (FP32 Injection deferred to Phase 6b -> 0 us critical path!)
        executeVerifierHCPrefix1024Compact8<true, false, true>(inv.hc, hc_sc, live, shared.prefix, barrier_phase);

        // Phase 4: 64-lane Full Pass 1 + Zero-Skew Overlapped (Conv+AB || 256-col Z tail) Pass 2
        {
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(hc_sc.mixed_q8, hc_sc.mixed_meta, 0, live, H, lds_raw, lds_q8, lds_meta);
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);

            const bool is_q = (bid < 40);
            const int p1_c0 = is_q ? (bid << 6) : ((bid - 40) << 6);
            const int p1_n = is_q ? Nq : Nz;
            const auto p1_up = fast_cb::hoistUniformPlanes(
                is_q ? inv.w_qkv.quantised : inv.w_z.quantised, static_cast<std::uint32_t>(p1_n));

            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                const int b0 = wave * 5;
                if constexpr (QkvCB == 19)
                {
                    runQ8BlocksCompactPipe2(
                        p1_up, p1_c0 + lane, b0, b0 + 5, 80, live, lds_q8_i4, lds_meta,
                        a0, a1, a2, a3, a4, a5, a6, a7);
                }
                else
                {
                    runQ6KBlocksCompactPipe2(
                        p1_up, p1_c0 + lane, b0, b0 + 5, 80, live, lds_q8_i4, lds_meta,
                        a0, a1, a2, a3, a4, a5, a6, a7);
                }
                float *dst = lds_fold + wave * 64 + lane;
                if (0 < live) dst[0 * 1024] = a0;
                if (1 < live) dst[1 * 1024] = a1;
                if (2 < live) dst[2 * 1024] = a2;
                if (3 < live) dst[3 * 1024] = a3;
                if (4 < live) dst[4 * 1024] = a4;
                if (5 < live) dst[5 * 1024] = a5;
                if (6 < live) dst[6 * 1024] = a6;
                if (7 < live) dst[7 * 1024] = a7;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int out_r = tid >> 6;
                const int out_lc = tid & 63;
                float *p1_out = is_q ? inv.qkv_out : inv.z_out;
                if (out_r < live)
                {
                    const float *fp = lds_fold + out_r * 1024 + out_lc;
                    float sum = 0.0f;
#pragma unroll
                    for (int pi = 0; pi < 16; pi += 4)
                    {
                        float v0 = fp[(pi + 0) * 64], v1 = fp[(pi + 1) * 64];
                        float v2 = fp[(pi + 2) * 64], v3 = fp[(pi + 3) * 64];
                        asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                        sum = device_fp32_contract::add(sum, v0);
                        sum = device_fp32_contract::add(sum, v1);
                        sum = device_fp32_contract::add(sum, v2);
                        sum = device_fp32_contract::add(sum, v3);
                    }
                    p1_out[static_cast<std::size_t>(out_r) * static_cast<std::size_t>(p1_n) +
                           static_cast<std::size_t>(p1_c0 + out_lc)] = sum;
                    // On CTAs 0..39, `lds_q8` is dead after Pass 1 -> stash folded qkv in `shared.prefix[0..511]`!
                    if (is_q)
                        shared.prefix[out_r * 64 + out_lc] = sum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            if (is_q)
            {
                if (wave == 0)
                {
                    const int c = p1_c0 + lane;
                    const uint4 w4 = fast_cb::loadG4<false>(inv.conv_weight + static_cast<std::size_t>(c) * 4u);
                    const float bias = inv.conv_bias ? __uint_as_float(fast_cb::loadG32<false>(inv.conv_bias + c)) : 0.0f;
                    const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                    float h0 = __uint_as_float(fast_cb::loadG32<false>(init + 0));
                    float h1 = __uint_as_float(fast_cb::loadG32<false>(init + 1));
                    float h2 = __uint_as_float(fast_cb::loadG32<false>(init + 2));
                    const float w0 = __uint_as_float(w4.x), w1 = __uint_as_float(w4.y);
                    const float w2 = __uint_as_float(w4.z), w3 = __uint_as_float(w4.w);
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                    {
                        if (row >= live)
                            break;
                        const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                                 static_cast<std::size_t>(c);
                        const float x = shared.prefix[row * 64 + lane];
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
                        snap[0] = h1; snap[1] = h2; snap[2] = x;
                        h0 = h1; h1 = h2; h2 = x;
                    }
                    for (int row = live; row < cap; ++row)
                    {
                        inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nq) +
                                              static_cast<std::size_t>(c)] = 0.0f;
                    }
                }
                else if (wave <= 5)
                {
                    const int ti = (wave - 1) * 40 + bid;
                    const int total_ab = live * (Nv << 1);
                    if (ti < total_ab)
                    {
                        const int row = ti / (Nv << 1);
                        const int c_ab = ti - row * (Nv << 1);
                        const bool is_a = (c_ab < Nv);
                        const int col = is_a ? c_ab : (c_ab - Nv);
                        const auto &w_op = is_a ? inv.w_a : inv.w_b;
                        const float *x_g = fast_cb::uniformPtr(inv.hc.mixed_out + static_cast<std::size_t>(row) * 2560u);
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        if constexpr (ABIsFP16)
                        {
                            const auto *w_h = fast_cb::uniformPtr(
                                static_cast<const std::uint16_t *>(w_op.floating_weights) +
                                static_cast<std::size_t>(col) * 2560u);
                            const bool rne_act = w_op.fp16_rne_activation;
                            auto ldAB16 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                              std::uint16_t &w0, std::uint16_t &w1, std::uint16_t &w2, std::uint16_t &w3) __attribute__((always_inline)) {
                                x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                                x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                                x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                                x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                                w0 = fast_cb::loadG16<false>(w_h + base + lane);
                                w1 = fast_cb::loadG16<false>(w_h + base + lane + 64);
                                w2 = fast_cb::loadG16<false>(w_h + base + lane + 128);
                                w3 = fast_cb::loadG16<false>(w_h + base + lane + 192);
                            };
                            auto csAB16 = [&](float x0, float x1, float x2, float x3,
                                              std::uint16_t w0, std::uint16_t w1, std::uint16_t w2, std::uint16_t w3) __attribute__((always_inline)) {
                                asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                                  "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                                if (rne_act)
                                {
                                    s0 += __half2float(__float2half_rn(x0)) * __half2float(__ushort_as_half(w0));
                                    s1 += __half2float(__float2half_rn(x1)) * __half2float(__ushort_as_half(w1));
                                    s2 += __half2float(__float2half_rn(x2)) * __half2float(__ushort_as_half(w2));
                                    s3 += __half2float(__float2half_rn(x3)) * __half2float(__ushort_as_half(w3));
                                }
                                else
                                {
                                    s0 += x0 * __half2float(__ushort_as_half(w0));
                                    s1 += x1 * __half2float(__ushort_as_half(w1));
                                    s2 += x2 * __half2float(__ushort_as_half(w2));
                                    s3 += x3 * __half2float(__ushort_as_half(w3));
                                }
                            };
                            float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                            std::uint16_t wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                            ldAB16(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                            for (int base = 0; base < 2048; base += 512)
                            {
                                ldAB16(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                                csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                ldAB16(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            }
                            ldAB16(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB16(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB16(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        else
                        {
                            const float *w_g = fast_cb::uniformPtr(
                                static_cast<const float *>(w_op.floating_weights) +
                                static_cast<std::size_t>(col) * 2560u);
                            auto ldAB32 = [&](int base, float &x0, float &x1, float &x2, float &x3,
                                              float &w0, float &w1, float &w2, float &w3) __attribute__((always_inline)) {
                                x0 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane));
                                x1 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 64));
                                x2 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 128));
                                x3 = __uint_as_float(fast_cb::loadG32<false>(x_g + base + lane + 192));
                                w0 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane));
                                w1 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 64));
                                w2 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 128));
                                w3 = __uint_as_float(fast_cb::loadG32<false>(w_g + base + lane + 192));
                            };
                            auto csAB32 = [&](float x0, float x1, float x2, float x3,
                                              float w0, float w1, float w2, float w3) __attribute__((always_inline)) {
                                asm volatile("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3),
                                                  "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3));
                                s0 += x0 * w0; s1 += x1 * w1; s2 += x2 * w2; s3 += x3 * w3;
                            };
                            float xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3;
                            float wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
                            ldAB32(0, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
#pragma unroll 1
                            for (int base = 0; base < 2048; base += 512)
                            {
                                ldAB32(base + 256, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                                csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                ldAB32(base + 512, xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                                csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            }
                            ldAB32(2304, xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                            csAB32(xa0, xa1, xa2, xa3, wa0, wa1, wa2, wa3);
                            csAB32(xb0, xb1, xb2, xb3, wb0, wb1, wb2, wb3);
                        }
                        float val = (s0 + s2) + (s1 + s3);
#pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1u)
                        {
                            const float partner = __shfl_down(val, stride, 64);
                            if (static_cast<unsigned>(lane) < stride)
                                val += partner;
                        }
                        if (lane == 0)
                        {
                            float *dst = is_a ? inv.a_out : inv.b_out;
                            dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(col)] = val;
                        }
                    }
                }
            }
            else
            {
                // All 16 waves compute Z2 (12..13 cols/CTA): `p = wave` (0..15), `rg = lane >> 4` (2 rows/lane),
                // `cl = lane & 15` (`11.04 -> 4.00 us`, eliminates 4-wave Z2 bottleneck cleanly with S32 scales!).
                const int zb = bid - 40;
                const int tc0 = __builtin_amdgcn_readfirstlane(1280 + (zb * 256) / 20);
                const int tc1 = __builtin_amdgcn_readfirstlane(1280 + ((zb + 1) * 256) / 20);
                const int tnc = tc1 - tc0; // 12 or 13
                const int p = wave;        // 0..15
                const int rg = lane >> 4;  // 0..3
                const int cl = lane & 15;  // 0..15
                const int r0 = rg << 1;
                if (cl < tnc && r0 < live)
                {
                    const int r1 = (r0 + 1 < live) ? (r0 + 1) : r0;
                    const int col = tc0 + cl;
                    const int b0 = p * 5;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    if constexpr (QkvCB == 19)
                    {
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(p1_up.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(p1_up.scales);
                        auto ld = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t lin =
                                static_cast<std::uint32_t>(bk) * 1536u + static_cast<std::uint32_t>(col);
                            w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                            w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                            const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                            sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                            : static_cast<std::uint16_t>(sw & 0xFFFFu);
                        };
                        auto cs = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                            const float wsf = __half2float(__ushort_as_half(sv));
                            const int4 x00 = lds_q8_i4[r0 * 160 + (bk << 1)];
                            const int4 x01 = lds_q8_i4[r0 * 160 + (bk << 1) + 1];
                            int d0 = rocm_integer_contract::signedDot4(x00.x, static_cast<int>(w0.x), 0);
                            d0 = rocm_integer_contract::signedDot4(x00.y, static_cast<int>(w0.y), d0);
                            d0 = rocm_integer_contract::signedDot4(x00.z, static_cast<int>(w0.z), d0);
                            d0 = rocm_integer_contract::signedDot4(x00.w, static_cast<int>(w0.w), d0);
                            d0 = rocm_integer_contract::signedDot4(x01.x, static_cast<int>(w1.x), d0);
                            d0 = rocm_integer_contract::signedDot4(x01.y, static_cast<int>(w1.y), d0);
                            d0 = rocm_integer_contract::signedDot4(x01.z, static_cast<int>(w1.z), d0);
                            d0 = rocm_integer_contract::signedDot4(x01.w, static_cast<int>(w1.w), d0);
                            acc0 = device_fp32_contract::add(
                                acc0, device_native_quantised_contract::singleScaleBlock(d0, wsf, lds_meta[r0 * 80 + bk].x));
                            if (r0 + 1 < live)
                            {
                                const int4 x10 = lds_q8_i4[r1 * 160 + (bk << 1)];
                                const int4 x11 = lds_q8_i4[r1 * 160 + (bk << 1) + 1];
                                int d1 = rocm_integer_contract::signedDot4(x10.x, static_cast<int>(w0.x), 0);
                                d1 = rocm_integer_contract::signedDot4(x10.y, static_cast<int>(w0.y), d1);
                                d1 = rocm_integer_contract::signedDot4(x10.z, static_cast<int>(w0.z), d1);
                                d1 = rocm_integer_contract::signedDot4(x10.w, static_cast<int>(w0.w), d1);
                                d1 = rocm_integer_contract::signedDot4(x11.x, static_cast<int>(w1.x), d1);
                                d1 = rocm_integer_contract::signedDot4(x11.y, static_cast<int>(w1.y), d1);
                                d1 = rocm_integer_contract::signedDot4(x11.z, static_cast<int>(w1.z), d1);
                                d1 = rocm_integer_contract::signedDot4(x11.w, static_cast<int>(w1.w), d1);
                                acc1 = device_fp32_contract::add(
                                    acc1, device_native_quantised_contract::singleScaleBlock(d1, wsf, lds_meta[r1 * 80 + bk].x));
                            }
                        };
                        uint4 wA0{}, wA1{}, wB0{}, wB1{};
                        std::uint16_t sA = 0u, sB = 0u;
                        ld(b0 + 0, wA0, wA1, sA);
                        ld(b0 + 1, wB0, wB1, sB); cs(b0 + 0, wA0, wA1, sA);
                        ld(b0 + 2, wA0, wA1, sA); cs(b0 + 1, wB0, wB1, sB);
                        ld(b0 + 3, wB0, wB1, sB); cs(b0 + 2, wA0, wA1, sA);
                        ld(b0 + 4, wA0, wA1, sA); cs(b0 + 3, wB0, wB1, sB);
                        cs(b0 + 4, wA0, wA1, sA);
                    }
                    else
                    {
                        const std::uint32_t col_u = static_cast<std::uint32_t>(col);
                        if (__builtin_expect(p1_up.is_sb != 0u && p1_up.code_shift == 0u, 1))
                        {
                            const std::uint32_t sb0 = (static_cast<std::uint32_t>(b0) + p1_up.sb_phase) >> 3u;
                            const std::uint32_t sb1 = (static_cast<std::uint32_t>(b0 + 4) + p1_up.sb_phase) >> 3u;
                            const auto r_wm = fast_cb::makeSlcBufferRsrc(p1_up.mins);
                            const float df0 = __half2float(__ushort_as_half(
                                fast_cb::loadBufL1D16(r_wm, (sb0 * 1536u + col_u) << 1u)));
                            const float df1 = (sb1 != sb0)
                                ? __half2float(__ushort_as_half(fast_cb::loadBufL1D16(r_wm, (sb1 * 1536u + col_u) << 1u)))
                                : df0;
                            const auto r_wp = fast_cb::makeSlcBufferRsrc(p1_up.payload);
                            const auto r_ws = fast_cb::makeSlcBufferRsrc(p1_up.scales);
                            auto ld6 = [&](int bk, uint4 &p0v, uint2 &p1v, std::uint16_t &cw) __attribute__((always_inline)) {
                                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 1536u + col_u;
                                const std::uint32_t off = lin * 24u;
                                p0v = fast_cb::loadBufSlc4(r_wp, off);
                                p1v = fast_cb::loadBufSlc2(r_wp, off + 16u);
                                const std::uint32_t sw = fast_cb::loadBufSlc32(r_ws, (lin & ~1u) << 1u);
                                cw = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                                : static_cast<std::uint16_t>(sw & 0xFFFFu);
                            };
                            auto cs6 = [&](int bk, const uint4 &p0v, const uint2 &p1v, std::uint16_t cw) __attribute__((always_inline)) {
                                const std::int32_t w0 = fast_cb::decodeQ6Word(p0v.x, p1v.x & 0xFFu);
                                const std::int32_t w1 = fast_cb::decodeQ6Word(p0v.y, (p1v.x >> 8u) & 0xFFu);
                                const std::int32_t w2 = fast_cb::decodeQ6Word(p0v.z, (p1v.x >> 16u) & 0xFFu);
                                const std::int32_t w3 = fast_cb::decodeQ6Word(p0v.w, (p1v.x >> 24u) & 0xFFu);
                                const std::int32_t w4 = fast_cb::decodeQ6Word(p0v.x >> 4u, p1v.y & 0xFFu);
                                const std::int32_t w5 = fast_cb::decodeQ6Word(p0v.y >> 4u, (p1v.y >> 8u) & 0xFFu);
                                const std::int32_t w6 = fast_cb::decodeQ6Word(p0v.z >> 4u, (p1v.y >> 16u) & 0xFFu);
                                const std::int32_t w7 = fast_cb::decodeQ6Word(p0v.w >> 4u, (p1v.y >> 24u) & 0xFFu);
                                const float df = (((static_cast<std::uint32_t>(bk) + p1_up.sb_phase) >> 3u) == sb0) ? df0 : df1;
                                const float s_lo = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                                const float s_hi = device_fp32_contract::multiply(
                                    df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                                {
                                    const int4 x00 = lds_q8_i4[r0 * 160 + (bk << 1)];
                                    const int4 x01 = lds_q8_i4[r0 * 160 + (bk << 1) + 1];
                                    int dlo = rocm_integer_contract::signedDot4(x00.x, w0, 0);
                                    dlo = rocm_integer_contract::signedDot4(x00.y, w1, dlo);
                                    dlo = rocm_integer_contract::signedDot4(x00.z, w2, dlo);
                                    dlo = rocm_integer_contract::signedDot4(x00.w, w3, dlo);
                                    int dhi = rocm_integer_contract::signedDot4(x01.x, w4, 0);
                                    dhi = rocm_integer_contract::signedDot4(x01.y, w5, dhi);
                                    dhi = rocm_integer_contract::signedDot4(x01.z, w6, dhi);
                                    dhi = rocm_integer_contract::signedDot4(x01.w, w7, dhi);
                                    acc0 = device_fp32_contract::add(
                                        acc0, device_native_quantised_contract::dualScaleBlock(
                                                  dlo, dhi, s_lo, s_hi, lds_meta[r0 * 80 + bk].x));
                                }
                                if (r0 + 1 < live)
                                {
                                    const int4 x10 = lds_q8_i4[r1 * 160 + (bk << 1)];
                                    const int4 x11 = lds_q8_i4[r1 * 160 + (bk << 1) + 1];
                                    int dlo = rocm_integer_contract::signedDot4(x10.x, w0, 0);
                                    dlo = rocm_integer_contract::signedDot4(x10.y, w1, dlo);
                                    dlo = rocm_integer_contract::signedDot4(x10.z, w2, dlo);
                                    dlo = rocm_integer_contract::signedDot4(x10.w, w3, dlo);
                                    int dhi = rocm_integer_contract::signedDot4(x11.x, w4, 0);
                                    dhi = rocm_integer_contract::signedDot4(x11.y, w5, dhi);
                                    dhi = rocm_integer_contract::signedDot4(x11.z, w6, dhi);
                                    dhi = rocm_integer_contract::signedDot4(x11.w, w7, dhi);
                                    acc1 = device_fp32_contract::add(
                                        acc1, device_native_quantised_contract::dualScaleBlock(
                                                  dlo, dhi, s_lo, s_hi, lds_meta[r1 * 80 + bk].x));
                                }
                            };
                            uint4 p0A{}, p0B{};
                            uint2 p1A{}, p1B{};
                            std::uint16_t cA = 0u, cB = 0u;
                            ld6(b0, p0A, p1A, cA);
#pragma unroll 1
                            for (int bk = b0; bk < b0 + 4; ++bk)
                            {
                                ld6(bk + 1, p0B, p1B, cB);
                                cs6(bk, p0A, p1A, cA);
                                p0A = p0B;
                                p1A = p1B;
                                cA = cB;
                            }
                            cs6(b0 + 4, p0A, p1A, cA);
                        }
                        else
                        {
                            const NativeEmbeddingIQTables empty_iq{};
                            rocm_q8_residual::NativeDecoder dec(empty_iq);
                            const fast_cb::HoistedSuperblock dummy{};
#pragma unroll 1
                            for (int bk = b0; bk < b0 + 5; ++bk)
                            {
                                const auto raw = fast_cb::prefetchFastBlock<8, true, -1>(p1_up, static_cast<std::uint32_t>(bk), col_u);
                                const std::uint32_t lin = static_cast<std::uint32_t>(bk) * 1536u + col_u;
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                fast_cb::decodeFastBlock<8, -1>(raw, p1_up, lin, dec, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(bk), dummy);
                                acc0 = fast_cb::accumulateFastBlockSingleRow<8>(
                                    acc0, w, s_lo, s_hi,
                                    lds_q8_i4[r0 * 160 + (bk << 1)], lds_q8_i4[r0 * 160 + (bk << 1) + 1], lds_meta[r0 * 80 + bk]);
                                if (r0 + 1 < live)
                                {
                                    acc1 = fast_cb::accumulateFastBlockSingleRow<8>(
                                        acc1, w, s_lo, s_hi,
                                        lds_q8_i4[r1 * 160 + (bk << 1)], lds_q8_i4[r1 * 160 + (bk << 1) + 1], lds_meta[r1 * 80 + bk]);
                                }
                            }
                        }
                    }
                    lds_fold[r0 * 256 + p * 16 + cl] = acc0;
                    if (r0 + 1 < live)
                        lds_fold[r1 * 256 + p * 16 + cl] = acc1;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < live * 16)
                {
                    const int rr = tid >> 4;
                    const int cl2 = tid & 15;
                    if (cl2 < tnc)
                    {
                        const float *fp = lds_fold + rr * 256 + cl2;
                        float sum = 0.0f;
#pragma unroll
                        for (int pi = 0; pi < 16; pi += 4)
                        {
                            float v0 = fp[(pi + 0) * 16], v1 = fp[(pi + 1) * 16];
                            float v2 = fp[(pi + 2) * 16], v3 = fp[(pi + 3) * 16];
                            asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
                            sum = device_fp32_contract::add(sum, v0);
                            sum = device_fp32_contract::add(sum, v1);
                            sum = device_fp32_contract::add(sum, v2);
                            sum = device_fp32_contract::add(sum, v3);
                        }
                        inv.z_out[static_cast<std::size_t>(rr) * static_cast<std::size_t>(Nz) +
                                  static_cast<std::size_t>(tc0 + cl2)] = sum;
                    }
                }
            }
        }
        gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);

        // Phase 6a: Linear-Chain 60-CTA (`cph = 5`, 12 heads x 5 chunks = 60 CTAs) ValueMajor Recurrence + LSUP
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
            constexpr int key_span = Nk << 7;
            constexpr int cph = 5;
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane << 3;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;
            const int h = bid / cph;
            const int chunk = bid - h * cph;
            const int vi_begin = (chunk * 128) / cph;
            const int vi_end = ((chunk + 1) * 128) / cph;
            const int vi_cnt = vi_end - vi_begin;
            const bool rec_active = (local_vi < vi_cnt);
            const int vi = vi_begin + (rec_active ? local_vi : 0);
            int src_h = (h + inv.global_v_offset) % Nk;
            if (src_h < 0) src_h += Nk;

            float *compact_head = inv.compact_transaction.storage +
                                  static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f);
            const std::size_t vi_key_off =
                static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(key_begin);

            float state[8];
            if (rec_active)
            {
                const auto r_init = fast_cb::makeSlcBufferRsrc(
                    inv.compact_transaction.initial_state + static_cast<std::size_t>(h) * (128u * 128u));
                const std::uint32_t boff = static_cast<std::uint32_t>(vi_key_off) << 2u;
                const uint4 v0 = fast_cb::loadBufSlc4(r_init, boff);
                const uint4 v1 = fast_cb::loadBufSlc4(r_init, boff + 16u);
                state[0] = __uint_as_float(v0.x); state[1] = __uint_as_float(v0.y);
                state[2] = __uint_as_float(v0.z); state[3] = __uint_as_float(v0.w);
                state[4] = __uint_as_float(v1.x); state[5] = __uint_as_float(v1.y);
                state[6] = __uint_as_float(v1.z); state[7] = __uint_as_float(v1.w);
                float *cp0_dst = compact_head + cp_offset_f + vi_key_off;
                fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp0_dst),
                                   make_float4(state[0], state[1], state[2], state[3]));
                fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp0_dst + 4),
                                   make_float4(state[4], state[5], state[6], state[7]));
            }

            const int r_slot = tid >> 7;
            const int l128 = tid & 127;
            if (r_slot < live)
            {
                const float *raw_row = inv.gdn_recurrence_in +
                                       static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(Nq);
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
                }
                if (l128 < vi_cnt)
                {
                    shared.rec.v_rows[r_slot][l128] = __uint_as_float(fast_cb::loadG32<false>(
                        raw_row + static_cast<std::size_t>(2 * key_span) +
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi_begin + l128)));
                }
                if (l128 == 0)
                {
                    const float a_raw = inv.a_out[static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)];
                    const float x = a_raw + inv.dt_bias[h];
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    shared.rec.decay[r_slot] = expf(inv.A_log[h] * sp);
                    const float b_raw = inv.b_out[static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(Nv) + static_cast<std::size_t>(h)];
                    shared.rec.beta[r_slot] = 1.0f / (1.0f + expf(-b_raw));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (r_slot < live)
            {
                float q_inv = rsqrtf(128.0f);
                float k_inv = 1.0f;
                if (inv.use_qk_l2norm)
                {
#pragma clang fp contract(off)
                    const float q_total = shared.rec.sg_q[r_slot][0] + shared.rec.sg_q[r_slot][1];
                    const float k_total = shared.rec.sg_k[r_slot][0] + shared.rec.sg_k[r_slot][1];
                    q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                    k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                }
                shared.rec.q_rows[r_slot][l128] *= q_inv;
                const float kn = inv.use_qk_l2norm ? (shared.rec.k_rows[r_slot][l128] * k_inv) : shared.rec.k_rows[r_slot][l128];
                if (inv.use_qk_l2norm)
                    shared.rec.k_rows[r_slot][l128] = kn;
                if (retain_rec && chunk == 0)
                {
                    float *record_ptr = compact_head + rec_offset_f +
                                        static_cast<std::size_t>(r_slot) * static_cast<std::size_t>(rec_stride_f);
                    record_ptr[l128] = kn;
                    if (l128 == 0)
                        record_ptr[inv.compact_transaction.geometry.recordDecayOffsetFloats()] = shared.rec.decay[r_slot];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            std::uint32_t suppressed_cp_mask = 0u;
            const std::size_t out_base_off = static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
#pragma unroll 1
            for (int row = 0; row < live; ++row)
            {
                const unsigned completed = static_cast<unsigned>(row + 1);
                const bool is_leaf = (row == live - 1);
                const bool is_cp_row = ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                bool write_cp = false;
                if (retain_rec && is_cp_row && is_leaf)
                {
                    suppressed_cp_mask |= (1u << (completed / gdn::GDNDenseCompactGeometry::checkpoint_interval));
                    write_cp = false;
                }
                else
                {
                    write_cp = full_snapshots || is_cp_row;
                }

                if (rec_active)
                {
                    const float decay = shared.rec.decay[row];
                    const float beta = shared.rec.beta[row];
                    const float4 k4_0 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin);
                    const float4 k4_1 = *reinterpret_cast<const float4 *>(shared.rec.k_rows[row] + key_begin + 4);
                    const float v_val = shared.rec.v_rows[row][local_vi];
                    {
#pragma clang fp contract(off)
                        state[0] = state[0] * decay; state[1] = state[1] * decay;
                        state[2] = state[2] * decay; state[3] = state[3] * decay;
                        state[4] = state[4] * decay; state[5] = state[5] * decay;
                        state[6] = state[6] * decay; state[7] = state[7] * decay;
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
                        state[0] = fmaf(delta, k4_0.x, state[0]); state[1] = fmaf(delta, k4_0.y, state[1]);
                        state[2] = fmaf(delta, k4_0.z, state[2]); state[3] = fmaf(delta, k4_0.w, state[3]);
                        state[4] = fmaf(delta, k4_1.x, state[4]); state[5] = fmaf(delta, k4_1.y, state[5]);
                        state[6] = fmaf(delta, k4_1.z, state[6]); state[7] = fmaf(delta, k4_1.w, state[7]);
                    }
                    const float4 q4_0 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin);
                    const float4 q4_1 = *reinterpret_cast<const float4 *>(shared.rec.q_rows[row] + key_begin + 4);
                    const float out_val = gdn1024OrderedQuarterFold16(
                        gdn1024OrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                    if (group_lane == 0)
                        inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) + out_base_off] = out_val;
                    if (write_cp)
                    {
                        const std::size_t cp_slot = full_snapshots
                            ? static_cast<std::size_t>(completed)
                            : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                        float *cp_dst = compact_head + cp_offset_f +
                                        cp_slot * static_cast<std::size_t>(cp_stride_f) + vi_key_off;
                        fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_dst),
                                           make_float4(state[0], state[1], state[2], state[3]));
                        fast_cb::storeG4NT(reinterpret_cast<float4 *>(cp_dst + 4),
                                           make_float4(state[4], state[5], state[6], state[7]));
                    }
                }
            }

            if (chunk == 0 && tid == 0)
            {
                gdn1024WriteCompactHeader(
                    inv.compact_transaction.storage, head_stride_f, inv.compact_transaction.encoding,
                    ret_prog, tx_rows_cap, inv.compact_transaction.generation,
                    inv.compact_transaction.layout, inv.compact_transaction.arithmetic,
                    h, static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
            }
            if (tid == 0)
                reinterpret_cast<std::uint32_t *>(shared.prefix + 256)[0] = 0u;
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, true);
        }

        // Phase 6b: 60-CU Zero-LDS Single-Wave64 GatedRMSNorm + SingleQ8 || Deferred FP32 Injection
        const std::size_t m_cap = static_cast<std::size_t>(cap);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(Nz) * sizeof(std::int8_t)));
        {
            const int total_heads = live * Nv;
            const int wave_gid = wave * kGrid + bid;
            const bool norm_wrote = (wave_gid < total_heads);
            if (norm_wrote)
            {
                const int row = wave_gid / Nv;
                const int h = wave_gid - row * Nv;
                const std::size_t head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(Nz) +
                                             static_cast<std::size_t>(h) * 128u;
                const float v0 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane)));
                const float v1 = __uint_as_float(fast_cb::loadG32<false>(inv.attn_output + head_off + static_cast<std::size_t>(lane + 64)));
                float sq0 = device_fp32_contract::multiply(v0, v0);
                float sq1 = device_fp32_contract::multiply(v1, v1);
#pragma unroll
                for (int off = 32; off > 0; off >>= 1)
                {
                    sq0 = device_fp32_contract::add(sq0, __shfl_xor(sq0, off));
                    sq1 = device_fp32_contract::add(sq1, __shfl_xor(sq1, off));
                }
                const float inv_rms = rsqrtf(device_fp32_contract::add((sq0 + sq1) * (1.0f / 128.0f), inv.ssm_norm_eps));
                auto applyHalf = [&](float v, int elem_l) __attribute__((always_inline)) {
                    const float g_raw = inv.ssm_norm_gamma[elem_l];
                    const float g_eff = inv.ssm_norm_subtract_one ? (1.0f + g_raw) : g_raw;
                    const float gv = __uint_as_float(fast_cb::loadG32<false>(inv.z_out + head_off + static_cast<std::size_t>(elem_l)));
                    float ga = gv;
                    if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                    {
                        const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gv : 1.0f;
                        ga = num / (1.0f + expf(-gv));
                    }
                    const float out_v = ((v * inv_rms) * g_eff) * ga;
                    const std::size_t eoff = head_off + static_cast<std::size_t>(elem_l);
                    inv.attn_output[eoff] = out_v;
                    quantizeBlock32Exact(out_v, gdn_out_q8, gdn_out_meta, eoff, eoff >> 5);
                };
                applyHalf(v0, lane);
                applyHalf(v1, lane + 64);
            }
            runDeferredFP32Injection4Wave1024(inv.hc, live, shared.prefix);
            gridBarrier1024<false>(bar_ptr, kGrid, barrier_phase, norm_wrote);
        }

        // Phase 7: Compact S32 Single-Pass 1x16w Balanced 42..43 col/CTA ssm_out [2560, 1536]
        {
            const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / kGrid);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / kGrid);
            const NativeEmbeddingIQTables empty_iq{};
            rocm_q8_residual::NativeDecoder decoder(empty_iq);
            const auto up_out = fast_cb::hoistUniformPlanes(inv.w_out.quantised, static_cast<std::uint32_t>(H));
            const DirectRowMajorStore st{inv.attn_proj_out, H};
            auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.prefix);
            auto *lds_fold = reinterpret_cast<float *>(lds_raw + kDense1024FoldOffBytes);
            std::int8_t *lds_q8 = nullptr;
            float2 *lds_meta = nullptr;
            stageActQ8Chunk1024(gdn_out_q8, gdn_out_meta, 0, live, Nz, lds_raw, lds_q8, lds_meta);
            denseQuantisedProj1x16Compact8<19>(
                up_out, 16, c0, c1 - c0, live, Nz, lds_q8, lds_meta, decoder, lds_fold, st);
        }
#else
        (void)inv;
        __builtin_trap();
#endif
    }

} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
