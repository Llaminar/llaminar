/**
 * @file ROCmGroupedVerifierGDNCommon.hip.inc
 * @brief Shared kernel template body for ROCm Grouped MTP Verifier GDN megakernel shards.
 *
 * Implements exact 0-ULP serial-M1 grouped verification across 1..16 rows with
 * ShortConv1d per-row snapshot capture, ValueMajor GDN recurrence with
 * ExactCorrections compact retention, and complete 19-codebook coverage.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_gdn::detail
{
    using namespace grouped_verifier;

    /** @brief Exact ordered 4-segment quarter dot (16 lanes/vi, state[8]) matching scalar M1 GDN bit-for-bit. */
    __device__ __forceinline__ float gdnOrderedQuarterDot8(
        const float (&state)[8],
        float4 v0,
        float4 v1,
        int segment,
        int quarter) noexcept
    {
        float accumulator = 0.0f;
#pragma unroll
        for (int owner = 0; owner < 4; ++owner)
        {
            if (segment == owner)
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
            if (owner < 3)
                accumulator = __shfl(accumulator, quarter * 4 + owner, 16);
        }
        return accumulator;
    }

    /** @brief Exact ascending 0..3 quarter fold (16 lanes/vi) matching scalar M1 GDN recurrence. */
    __device__ __forceinline__ float gdnOrderedQuarterFold16(float quarter_value) noexcept
    {
        float total = 0.0f;
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter)
            total += __shfl(quarter_value, quarter * 4 + 3, 16);
        return total;
    }

    /**
     * @brief Always-inline live retention mode derivation matching GDNDenseCompactGeometry::retentionForLiveRows.
     *
     * Avoids emitting an out-of-line device ABI call on GDNDenseCompactGeometry which would take &inv
     * and spill the kernarg struct to private scratch memory on gfx906.
     */
    __device__ __forceinline__ bool isFullSnapshotRetention(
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

    /** @brief Write GDNDenseCompactTransaction header words for one head without non-inlined geometry calls. */
    __device__ __forceinline__ void writeCompactHeader(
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
            const bool full_snap = isFullSnapshotRetention(policy, static_cast<int>(planned_rows), rows_cap);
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

    /** @brief Shared LDS union overlaid across GDN verifier phases (20.5 KB total, <= 21.3 KB -> 3 CTAs/CU). */
    union VerifierGDNShared
    {
        float fold[5248]; ///< 20.5 KB: holds up to 512 K32 blocks (stride<=8 x 8p x 8r) in 1 contiguous LDS stage!
        struct
        {
            float q_rows[8][128]; ///< 4,096 B (all <= 8 rows staged ONCE -> zero barriers in recurrence!)
            float k_rows[16][128]; ///< 8,192 B (retains all <= 16 rows for zero-race tree branch switch!)
            float delta_tree[16][16]; ///< 1,024 B (16 vi/CTA)
            float sg_q[8][4];     ///<   128 B
            float sg_k[8][4];     ///<   128 B
            float decay[16];      ///<    64 B
            float beta[8];        ///<    32 B
        } rec;
        struct
        {
            float sg_sq[2][4];    ///<    32 B (2 heads/CTA -> 32 CTAs, 256 active threads, zero tail!)
        } norm;
    };

    /**
     * @brief Persistent cooperative grouped verifier GDN megakernel.
     *
     * @tparam HcCB  Fixed codebook for HC down/up (19 for Q8_0, or -1 for all-19 universal).
     * @tparam QkvCB Fixed codebook for GDN QKV/Z (19/8/7/5, or -1 for all-19 universal).
     * @tparam OutCB Fixed codebook for GDN ssm_out (19/8/7/5, or -1 for all-19 universal).
     */
    template <int HcCB, int QkvCB, int OutCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, (HcCB >= 0 && QkvCB >= 0 && OutCB >= 0) ? 3 : 2)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void groupedVerifierGDNKernel(GroupedVerifierGDNInvocation inv)
    {
        __shared__ VerifierGDNShared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        // Live-work empty replay: publish valid zero-row compact headers and exit cleanly.
        if (live == 0)
        {
            if (tid == 0 && inv.compact_transaction.storage != nullptr)
            {
                const std::size_t head_stride_floats = inv.compact_transaction.geometry.headStrideFloats();
                const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
                const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
                for (int h = static_cast<int>(blockIdx.x); h < n_v; h += static_cast<int>(grid_size))
                {
                    writeCompactHeader(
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
        const int n_z = n_v * 128;

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: Exact 0-ULP HC Prefix -> mixed_out + mixed_q8 + mixed_meta
        // =====================================================================
        executeVerifierHCPrefix<HcCB, HcCB>(
            inv.hc, hc_sc, live, decoder, shared.fold, barrier_phase);

        // =====================================================================
        // Phase 4: True 1-Wave 32-Col GDN Projections (QKV=80 + Z=48 + a/b=24 = 152 <= 180 tiles!)
        //          True 1.00x HBM2 weight read, parallel 2D LDS Q8, HoistedSuperblock, 8-row FP16RNE!
        // =====================================================================
        const int H = inv.hc.hidden;
        const int n_qkv = inv.w_qkv.n;
        bool p4_wrote = true;
        if constexpr (HcCB >= 0 && QkvCB >= 0)
        {
            const int t_qkv = (n_qkv + 31) >> 5;
            const int t_z = (n_z + 31) >> 5;
            const int t_q = t_qkv + t_z;
            const int t_total = t_q + 2 * n_v;
            p4_wrote = (static_cast<int>(blockIdx.x) < t_total);
            for (int tile = static_cast<int>(blockIdx.x); tile < t_total; tile += static_cast<int>(grid_size))
            {
                if (tile < t_q)
                {
                    const bool is_qkv = (tile < t_qkv);
                    const auto &op = is_qkv ? inv.w_qkv : inv.w_z;
                    float *dst = is_qkv ? inv.qkv_out : inv.z_out;
                    const int n_cols = is_qkv ? n_qkv : n_z;
                    const int col_base = (is_qkv ? tile : (tile - t_qkv)) << 5;
                    orderedQuantisedProj1xWeight32Tile<QkvCB, true, 512, (QkvCB != 7)>(
                        op.quantised, op.k_partitions, live, col_base, n_cols, H,
                        hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                        DirectRowMajorStore{dst, n_cols});
                }
                else
                {
                    const bool is_a = (tile < t_q + n_v);
                    const auto &op_ab = is_a ? inv.w_a : inv.w_b;
                    float *dst_ab = is_a ? inv.a_out : inv.b_out;
                    const int col_ab = is_a ? (tile - t_q) : (tile - t_q - n_v);
                    floatingProjColsAllRows8(op_ab, col_ab, col_ab + 1, live, inv.hc.mixed_out, dst_ab, shared.fold, tid);
                }
            }
        }
        else
        {
            orderedQuantisedProjMultiRow<QkvCB, false>(
                inv.w_qkv.quantised, inv.w_qkv.k_partitions, live, n_qkv, H,
                hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                DirectRowMajorStore{inv.qkv_out, n_qkv});
            orderedQuantisedProjMultiRow<QkvCB, false>(
                inv.w_z.quantised, inv.w_z.k_partitions, live, n_z, H,
                hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                DirectRowMajorStore{inv.z_out, n_z});

            if (inv.w_a.encoding == WeightEncoding::NativeQuantised)
            {
                orderedQuantisedProjMultiRow<-1, false>(
                    inv.w_a.quantised, inv.w_a.k_partitions, live, n_v, H,
                    hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                    DirectRowMajorStore{inv.a_out, n_v});
            }
            else
            {
                floatingProjMultiRow(inv.w_a, live, inv.hc.mixed_out, inv.a_out, shared.fold);
            }
            if (inv.w_b.encoding == WeightEncoding::NativeQuantised)
            {
                orderedQuantisedProjMultiRow<-1, false>(
                    inv.w_b.quantised, inv.w_b.k_partitions, live, n_v, H,
                    hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
                    DirectRowMajorStore{inv.b_out, n_v});
            }
            else
            {
                floatingProjMultiRow(inv.w_b, live, inv.hc.mixed_out, inv.b_out, shared.fold);
            }
        }
        gridBarrierEx(hc_sc.bar, grid_size, barrier_phase, p4_wrote);

        // =====================================================================
        // Phase 5: Causal ShortConv1d (k=4, 40 CTAs x 1 Wave64) + SiLU + snapshots
        // =====================================================================
        const int conv_ctas = (n_qkv + 63) >> 6;
        if (tid < 64)
        {
            const int total_ch = n_qkv;
            const int cap = inv.row_capacity;
            const auto *tm = inv.tree_metadata;
            const bool is_tree = (tm != nullptr && tm->has_tree_metadata != 0u);
            for (int c = static_cast<int>(blockIdx.x) * 64 + tid;
                 c < total_ch;
                 c += static_cast<int>(grid_size) * 64)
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
                        const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(total_ch) +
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
                        if (inv.conv_snapshots != nullptr)
                        {
                            float *snap = inv.conv_snapshots +
                                          static_cast<std::size_t>(row) * static_cast<std::size_t>(inv.conv_snapshot_stride) +
                                          static_cast<std::size_t>(c) * 3u;
                            snap[0] = h1;
                            snap[1] = h2;
                            snap[2] = x;
                        }
                        h0 = h1;
                        h1 = h2;
                        h2 = x;
                    }
                    if (inv.conv_snapshots == nullptr && inv.conv_state_mut != nullptr)
                    {
                        float *dst = inv.conv_state_mut + static_cast<std::size_t>(c) * 3u;
                        dst[0] = h0;
                        dst[1] = h1;
                        dst[2] = h2;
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
                                inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(total_ch) + static_cast<std::size_t>(c)));
                        }
                        else if (p3 < 0)
                        {
                            h0 = init2;
                            h1 = __uint_as_float(fast_cb::loadG32<false>(
                                inv.qkv_out + static_cast<std::size_t>(p2) * static_cast<std::size_t>(total_ch) + static_cast<std::size_t>(c)));
                            h2 = __uint_as_float(fast_cb::loadG32<false>(
                                inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(total_ch) + static_cast<std::size_t>(c)));
                        }
                        else
                        {
                            h0 = __uint_as_float(fast_cb::loadG32<false>(
                                inv.qkv_out + static_cast<std::size_t>(p3) * static_cast<std::size_t>(total_ch) + static_cast<std::size_t>(c)));
                            h1 = __uint_as_float(fast_cb::loadG32<false>(
                                inv.qkv_out + static_cast<std::size_t>(p2) * static_cast<std::size_t>(total_ch) + static_cast<std::size_t>(c)));
                            h2 = __uint_as_float(fast_cb::loadG32<false>(
                                inv.qkv_out + static_cast<std::size_t>(p1) * static_cast<std::size_t>(total_ch) + static_cast<std::size_t>(c)));
                        }
                        const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(total_ch) +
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
                    inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(total_ch) +
                                          static_cast<std::size_t>(c)] = 0.0f;
                }
            }
        }
        gridBarrierEx(hc_sc.bar, grid_size, barrier_phase, static_cast<int>(blockIdx.x) < conv_ctas);

        // =====================================================================
        // Phase 6a: 1-Wave 96-CTA ValueMajor GDN Recurrence (16 vi/CTA x 16 lanes/vi, state[8]!)
        //           Fits in ONE wave (96 <= 180 CTAs vs 192 = 2 waves) + 3 shuffles/qtr (vs 7)!
        // =====================================================================
        {
            const bool has_compact = (inv.compact_transaction.storage != nullptr);
            const std::size_t head_stride_floats = has_compact ? inv.compact_transaction.geometry.headStrideFloats() : 0u;
            const std::size_t cp_offset_floats = has_compact ? inv.compact_transaction.geometry.checkpointOffsetFloats() : 0u;
            const std::size_t cp_stride_floats = has_compact ? inv.compact_transaction.geometry.checkpointStrideFloats() : 0u;
            const std::size_t rec_offset_floats = has_compact ? inv.compact_transaction.geometry.recordsOffsetFloats() : 0u;
            const std::size_t rec_stride_floats = has_compact ? inv.compact_transaction.geometry.recordStrideFloats() : 0u;
            const std::size_t rec_decay_off = has_compact ? inv.compact_transaction.geometry.recordDecayOffsetFloats() : 0u;
            const std::size_t rec_corr_off = has_compact ? inv.compact_transaction.geometry.recordCorrectionOffsetFloats() : 0u;
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = has_compact && isFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = has_compact && !full_snapshots;
            const auto *tm = inv.tree_metadata;
            const bool is_tree = has_compact && (tm != nullptr && tm->has_tree_metadata != 0u);
            const std::uint16_t leaf_mask =
                (tm != nullptr && tm->is_leaf_mask != 0u)
                    ? tm->is_leaf_mask
                    : static_cast<std::uint16_t>(1u << (live - 1));
            const int key_span = n_k * 128;
            const int total_chunks = n_v * 8; // 8 chunks/head x 16 vi/chunk x 16 lanes/vi = 256 threads (96 CTAs!)
            const int group_lane = tid & 15;
            const int local_vi = tid >> 4;
            const int key_begin = group_lane * 8;
            const int segment = group_lane & 3;
            const int quarter = group_lane >> 2;

            for (int chunk_idx = static_cast<int>(blockIdx.x);
                 chunk_idx < total_chunks;
                 chunk_idx += static_cast<int>(grid_size))
            {
                const int h = chunk_idx >> 3;
                const int chunk = chunk_idx & 7;
                const int vi = chunk * 16 + local_vi;
                int src_h = h + inv.global_v_offset;
                src_h %= n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = has_compact
                    ? (inv.compact_transaction.storage + static_cast<std::size_t>(h) * head_stride_floats)
                    : nullptr;
                const std::size_t mat_off = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(key_begin);
                const std::size_t state_elem_off =
                    (static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi)) * 128u +
                    static_cast<std::size_t>(key_begin);
                const float *init_ptr = (has_compact ? inv.compact_transaction.initial_state : inv.rec_state_mut) +
                                        state_elem_off;

                float state[8];
                {
                    const uint4 s0u = fast_cb::loadG4<true>(init_ptr);
                    const uint4 s1u = fast_cb::loadG4<true>(init_ptr + 4);
                    const float4 s0 = make_float4(
                        __uint_as_float(s0u.x), __uint_as_float(s0u.y),
                        __uint_as_float(s0u.z), __uint_as_float(s0u.w));
                    const float4 s1 = make_float4(
                        __uint_as_float(s1u.x), __uint_as_float(s1u.y),
                        __uint_as_float(s1u.z), __uint_as_float(s1u.w));
                    state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                    state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                    // Publish immutable cp0 (initial state before row 0) non-temporally to preserve L2.
                    if (has_compact)
                    {
                        auto *cp0_4 = reinterpret_cast<float4 *>(compact_head + cp_offset_floats + mat_off);
                        fast_cb::storeG4NT(cp0_4, s0);
                        fast_cb::storeG4NT(cp0_4 + 1, s1);
                    }
                }
                int last_row = -1;
                std::uint32_t suppressed_cp_mask = 0u;

                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int r_cnt = (live - r_base < 8) ? (live - r_base) : 8;
                    const int rh = tid >> 7;     // 0 or 1 (wave-uniform!)
                    const int l128 = tid & 127;

                    // Stage ALL r_cnt <= 8 rows of Q, K, decay, beta into LDS ONCE (2 rows in parallel).
                    for (int rr = 0; rr < r_cnt; rr += 2)
                    {
                        const int r = rr + rh;
                        if (r < r_cnt)
                        {
                            const int row = r_base + r;
                            const float *raw_row = inv.gdn_recurrence_in +
                                                   static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv);
                            const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(l128);
                            const float qv = __uint_as_float(fast_cb::loadG32<false>(raw_row + src_off));
                            const float kv = __uint_as_float(fast_cb::loadG32<false>(raw_row + static_cast<std::size_t>(key_span) + src_off));
                            shared.rec.q_rows[r][l128] = qv;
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
                                    shared.rec.sg_q[r][l128 >> 6] = q_sq;
                                    shared.rec.sg_k[r][l128 >> 6] = k_sq;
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
                                    shared.rec.sg_q[r][l128 >> 5] = q_sq;
                                    shared.rec.sg_k[r][l128 >> 5] = k_sq;
                                }
#endif
                            }
                        }
                    }
                    if (tid < r_cnt)
                    {
                        const int row = r_base + tid;
                        const float a_raw = inv.a_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                      static_cast<std::size_t>(h)];
                        const float x = a_raw + inv.dt_bias[h];
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        shared.rec.decay[row] = expf(inv.A_log[h] * sp);
                    }
                    else if (tid >= 64 && tid < 64 + r_cnt)
                    {
                        const int r = tid - 64;
                        const int row = r_base + r;
                        const float b_raw = inv.b_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                      static_cast<std::size_t>(h)];
                        shared.rec.beta[r] = 1.0f / (1.0f + expf(-b_raw));
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Normalize all r_cnt rows in LDS + publish chunk==0 compact k_head/decay records.
                    for (int rr = 0; rr < r_cnt; rr += 2)
                    {
                        const int r = rr + rh;
                        if (r < r_cnt)
                        {
                            const int row = r_base + r;
                            float q_inv = rsqrtf(128.0f);
                            float k_inv = 1.0f;
                            if (inv.use_qk_l2norm)
                            {
#pragma clang fp contract(off)
#if defined(__GFX9__)
                                const float q_total = shared.rec.sg_q[r][0] + shared.rec.sg_q[r][1];
                                const float k_total = shared.rec.sg_k[r][0] + shared.rec.sg_k[r][1];
#else
                                const float q_total = (shared.rec.sg_q[r][0] + shared.rec.sg_q[r][1]) +
                                                      (shared.rec.sg_q[r][2] + shared.rec.sg_q[r][3]);
                                const float k_total = (shared.rec.sg_k[r][0] + shared.rec.sg_k[r][1]) +
                                                      (shared.rec.sg_k[r][2] + shared.rec.sg_k[r][3]);
#endif
                                q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                                k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                            }
                            shared.rec.q_rows[r][l128] *= q_inv;
                            const float kn = inv.use_qk_l2norm
                                ? (shared.rec.k_rows[row][l128] * k_inv) : shared.rec.k_rows[row][l128];
                            if (inv.use_qk_l2norm)
                                shared.rec.k_rows[row][l128] = kn;
                            if (retain_rec && chunk == 0)
                            {
                                float *record_ptr = compact_head + rec_offset_floats +
                                                    static_cast<std::size_t>(row) * rec_stride_floats;
                                record_ptr[l128] = kn;
                                if (l128 == 0)
                                    record_ptr[rec_decay_off] = shared.rec.decay[row];
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // Tight ZERO-BARRIER recurrence across all r_cnt <= 8 rows!
                    const std::size_t v_base_off =
                        static_cast<std::size_t>(2 * key_span) +
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
                    const std::size_t out_base_off =
                        static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi);
#pragma unroll 1
                    for (int r = 0; r < r_cnt; ++r)
                    {
                        const int row = r_base + r;
                        if (__builtin_expect(is_tree, 0))
                        {
                            const int parent = static_cast<int>(tm->parent_row[row]);
                            if (parent != last_row)
                            {
                                if (full_snapshots && parent >= 0)
                                {
                                    const float *p_ptr = compact_head + cp_offset_floats +
                                                         static_cast<std::size_t>(parent + 1) * cp_stride_floats + mat_off;
                                    const uint4 s0u = fast_cb::loadG4<true>(p_ptr);
                                    const uint4 s1u = fast_cb::loadG4<true>(p_ptr + 4);
                                    state[0] = __uint_as_float(s0u.x); state[1] = __uint_as_float(s0u.y);
                                    state[2] = __uint_as_float(s0u.z); state[3] = __uint_as_float(s0u.w);
                                    state[4] = __uint_as_float(s1u.x); state[5] = __uint_as_float(s1u.y);
                                    state[6] = __uint_as_float(s1u.z); state[7] = __uint_as_float(s1u.w);
                                }
                                else
                                {
                                    const uint4 s0u = fast_cb::loadG4<true>(init_ptr);
                                    const uint4 s1u = fast_cb::loadG4<true>(init_ptr + 4);
                                    state[0] = __uint_as_float(s0u.x); state[1] = __uint_as_float(s0u.y);
                                    state[2] = __uint_as_float(s0u.z); state[3] = __uint_as_float(s0u.w);
                                    state[4] = __uint_as_float(s1u.x); state[5] = __uint_as_float(s1u.y);
                                    state[6] = __uint_as_float(s1u.z); state[7] = __uint_as_float(s1u.w);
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
                        const float v_val = __uint_as_float(fast_cb::loadG32<false>(
                            inv.gdn_recurrence_in + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv) + v_base_off));

                        // Decay state (no FMA contraction with subsequent update)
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
                        const float kv_dot = gdnOrderedQuarterFold16(
                            gdnOrderedQuarterDot8(state, k4_0, k4_1, segment, quarter));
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
                            float *record_ptr = compact_head + rec_offset_floats +
                                                static_cast<std::size_t>(row) * rec_stride_floats;
                            record_ptr[rec_corr_off + static_cast<std::size_t>(vi)] = delta;
                        }

                        // Delta-first FMA update matching rocm_dense_compact_apply bit-for-bit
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
                        const float out_val = gdnOrderedQuarterFold16(
                            gdnOrderedQuarterDot8(state, q4_0, q4_1, segment, quarter));
                        if (group_lane == 0)
                        {
                            inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) + out_base_off] = out_val;
                        }
                        last_row = row;

                        if (has_compact)
                        {
                            // Byte-preserving 0-ULP leaf-store suppression matching 1024-thread GDN fast path.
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
                            if (write_cp)
                            {
                                const std::size_t cp_slot = full_snapshots
                                    ? static_cast<std::size_t>(completed)
                                    : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                                auto *cp_ptr4 = reinterpret_cast<float4 *>(
                                    compact_head + cp_offset_floats + cp_slot * cp_stride_floats + mat_off);
                                fast_cb::storeG4NT(cp_ptr4, make_float4(state[0], state[1], state[2], state[3]));
                                fast_cb::storeG4NT(cp_ptr4 + 1, make_float4(state[4], state[5], state[6], state[7]));
                            }
                        }
                    }
                    if (r_base + 8 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                if (!has_compact && inv.rec_state_mut != nullptr)
                {
                    auto *dst4 = reinterpret_cast<float4 *>(inv.rec_state_mut + state_elem_off);
                    dst4[0] = make_float4(state[0], state[1], state[2], state[3]);
                    dst4[1] = make_float4(state[4], state[5], state[6], state[7]);
                }
                if (has_compact && chunk == 0 && tid == 0)
                {
                    writeCompactHeader(
                        inv.compact_transaction.storage,
                        head_stride_floats,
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
                if (chunk_idx + static_cast<int>(grid_size) < total_chunks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrierEx(hc_sc.bar, grid_size, barrier_phase, static_cast<int>(blockIdx.x) < total_chunks);
        }

        // =====================================================================
        // Phase 6b: 2-Head/CTA Exact 0-ULP GatedRMSNorm + 4B-Packed SingleQ8 (48 CTAs, 256 active threads!)
        // =====================================================================
        const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t)));
        {
            const int total_heads = live * n_v;
            const int total_pairs = (total_heads + 1) >> 1;
            const int hslot = tid >> 7;     // 0 or 1 (wave-uniform!)
            const int l128 = tid & 127;
            for (int pair = static_cast<int>(blockIdx.x);
                 pair < total_pairs;
                 pair += static_cast<int>(grid_size))
            {
                const int task = pair * 2 + hslot;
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
                if (pair + static_cast<int>(grid_size) < total_pairs)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrierEx(hc_sc.bar, grid_size, barrier_phase, static_cast<int>(blockIdx.x) < total_pairs);
        }

        // =====================================================================
        // Phase 7: L2-Paired 160-CTA 32-Col 1-Shot-LDS ssm_out [H, N_z] -> attn_proj_out [live, H]
        // =====================================================================
        orderedQuantisedProj32L2Paired<OutCB, false, 512>(
            inv.w_out.quantised, inv.w_out.k_partitions, live, H, n_z,
            gdn_out_q8, gdn_out_meta, decoder, shared.fold,
            DirectRowMajorStore{inv.attn_proj_out, H});
    }

} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
