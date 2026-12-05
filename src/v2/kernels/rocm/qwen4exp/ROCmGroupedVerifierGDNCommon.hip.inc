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

    /** @brief Exact ordered 4-segment quarter dot matching RetainedPreAttentionDevice / scalar GDN. */
    __device__ __forceinline__ float gdnOrderedQuarterDot8(
        const float (&state)[8],
        const float *lds_vec,
        int key_begin,
        int segment,
        int quarter) noexcept
    {
        float accumulator = 0.0f;
#pragma unroll 1
        for (int owner = 0; owner < 4; ++owner)
        {
            if (segment == owner)
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    accumulator = fmaf(state[i], lds_vec[key_begin + i], accumulator);
            }
            if (owner < 3)
                accumulator = __shfl(accumulator, quarter * 4 + owner, 16);
        }
        return accumulator;
    }

    /** @brief Exact ascending 0..3 quarter fold matching scalar M1 GDN recurrence. */
    __device__ __forceinline__ float gdnOrderedQuarterFold(float quarter_value) noexcept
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
            const bool full_snap = isFullSnapshotRetention(policy, static_cast<int>(planned_rows), rows_cap);
            const auto mode = full_snap ? gdn::GDNDenseRetentionMode::FullSnapshots
                                        : gdn::GDNDenseRetentionMode::ExactCorrections;
            words[G::retention_mode_word] = __uint_as_float(static_cast<std::uint32_t>(mode));
            words[G::retention_program_word] = __uint_as_float(static_cast<std::uint32_t>(policy.mode));
            words[G::compact_min_live_rows_word] = __uint_as_float(policy.compact_min_live_rows);
        }
    }

    /** @brief Shared LDS union overlaid across GDN verifier phases (8 KB total). */
    union VerifierGDNShared
    {
        float fold[2048]; ///< 8 KB split-K fold / BranchRMSNorm / floating reduction scratch.
        struct
        {
            float q_head[128];
            float k_head[128];
            float sg_q[4];
            float sg_k[4];
            float decay;
            float beta;
        } rec;
        struct
        {
            float sg_sq[4];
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
    __global__ __launch_bounds__(kThreads, (HcCB >= 0 && QkvCB >= 0 && OutCB >= 0) ? 3 : 2)
    void groupedVerifierGDNKernel(GroupedVerifierGDNInvocation inv)
    {
        __shared__ VerifierGDNShared shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        // Extract compact transaction scalar metadata by value to prevent any address-taken kernarg spills.
        const std::size_t head_stride_floats = inv.compact_transaction.geometry.headStrideFloats();
        const std::size_t cp_offset_floats = inv.compact_transaction.geometry.checkpointOffsetFloats();
        const std::size_t cp_stride_floats = inv.compact_transaction.geometry.checkpointStrideFloats();
        const std::size_t rec_offset_floats = inv.compact_transaction.geometry.recordsOffsetFloats();
        const std::size_t rec_stride_floats = inv.compact_transaction.geometry.recordStrideFloats();
        const std::size_t rec_decay_off = inv.compact_transaction.geometry.recordDecayOffsetFloats();
        const std::size_t rec_corr_off = inv.compact_transaction.geometry.recordCorrectionOffsetFloats();
        const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
        const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();

        // Live-work empty replay: publish valid zero-row compact headers and exit cleanly.
        if (live == 0)
        {
            if (tid == 0)
            {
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
        const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        tail_off += align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t));
        auto *gdn_out_meta = reinterpret_cast<float2 *>(raw_scratch + tail_off);

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // =====================================================================
        // Phases 1-3: Exact 0-ULP HC Prefix -> mixed_out + mixed_q8 + mixed_meta
        // =====================================================================
        executeVerifierHCPrefix<HcCB, HcCB>(
            inv.hc, hc_sc, live, decoder, shared.fold, barrier_phase);

        // =====================================================================
        // Phase 4: GDN Projections (QKV + Z + alpha + beta)
        // =====================================================================
        const int H = inv.hc.hidden;
        const int n_qkv = inv.w_qkv.n;
        orderedQuantisedProjMultiRow<QkvCB, false>(
            inv.w_qkv.quantised, inv.w_qkv.k_partitions, live, n_qkv, H,
            hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
            DirectRowMajorStore{inv.qkv_out, n_qkv});
        orderedQuantisedProjMultiRow<QkvCB, false>(
            inv.w_z.quantised, inv.w_z.k_partitions, live, n_z, H,
            hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.fold,
            DirectRowMajorStore{inv.z_out, n_z});

        if constexpr (HcCB < 0)
        {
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
        else
        {
            floatingProjMultiRow(inv.w_a, live, inv.hc.mixed_out, inv.a_out, shared.fold);
            floatingProjMultiRow(inv.w_b, live, inv.hc.mixed_out, inv.b_out, shared.fold);
        }
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 5: Causal ShortConv1d (k=4) + SiLU + per-row snapshot capture
        // =====================================================================
        {
            const int total_ch = n_qkv;
            const int cap = inv.row_capacity;
            for (int c = static_cast<int>(blockIdx.x) * kThreads + tid;
                 c < total_ch;
                 c += static_cast<int>(grid_size) * kThreads)
            {
                const float *w = inv.conv_weight + static_cast<std::size_t>(c) * 4u;
                const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                const float bias = inv.conv_bias ? inv.conv_bias[c] : 0.0f;
                const float *init = inv.conv_state + static_cast<std::size_t>(c) * 3u;
                float h0 = init[0], h1 = init[1], h2 = init[2];
                for (int row = 0; row < live; ++row)
                {
                    const std::size_t roff = static_cast<std::size_t>(row) * static_cast<std::size_t>(total_ch) +
                                             static_cast<std::size_t>(c);
                    const float x = inv.qkv_out[roff];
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
                    inv.gdn_recurrence_in[static_cast<std::size_t>(row) * static_cast<std::size_t>(total_ch) +
                                          static_cast<std::size_t>(c)] = 0.0f;
                }
            }
        }
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 6a: ValueMajor GDN Recurrence + ExactCorrections Compact Capture
        // =====================================================================
        {
            const bool full_snapshots = isFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !full_snapshots;
            const int key_span = n_k * 128;
            const int total_chunks = n_v * 8; // 8 chunks/head x 16 vi/chunk x 16 lanes/vi = 256 threads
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

                float *compact_head = inv.compact_transaction.storage +
                                      static_cast<std::size_t>(h) * head_stride_floats;
                const std::size_t mat_off = static_cast<std::size_t>(vi) * 128u + static_cast<std::size_t>(key_begin);
                const float *init_ptr = inv.compact_transaction.initial_state +
                                        (static_cast<std::size_t>(h) * 128u + static_cast<std::size_t>(vi)) * 128u +
                                        static_cast<std::size_t>(key_begin);

                float state[8];
                {
                    const float4 s0 = *reinterpret_cast<const float4 *>(init_ptr);
                    const float4 s1 = *reinterpret_cast<const float4 *>(init_ptr + 4);
                    state[0] = s0.x; state[1] = s0.y; state[2] = s0.z; state[3] = s0.w;
                    state[4] = s1.x; state[5] = s1.y; state[6] = s1.z; state[7] = s1.w;
                    // Publish immutable cp0 (initial state before row 0) directly from registers.
                    float *cp0_ptr = compact_head + cp_offset_floats + mat_off;
                    *reinterpret_cast<float4 *>(cp0_ptr) = s0;
                    *reinterpret_cast<float4 *>(cp0_ptr + 4) = s1;
                }

                for (int row = 0; row < live; ++row)
                {
                    const float *raw_row = inv.gdn_recurrence_in +
                                           static_cast<std::size_t>(row) * static_cast<std::size_t>(n_qkv);
                    // Stage Q & K for this row and head into LDS with exact 2-wave64 L2 norm
                    if (tid < 128)
                    {
                        const std::size_t src_off = static_cast<std::size_t>(src_h) * 128u + static_cast<std::size_t>(tid);
                        const float qv = raw_row[src_off];
                        const float kv = raw_row[static_cast<std::size_t>(key_span) + src_off];
                        shared.rec.q_head[tid] = qv;
                        shared.rec.k_head[tid] = kv;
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
                            if ((tid & 63) == 0)
                            {
                                shared.rec.sg_q[tid >> 6] = q_sq;
                                shared.rec.sg_k[tid >> 6] = k_sq;
                            }
#else
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                            {
                                q_sq += __shfl_xor(q_sq, off, 32);
                                k_sq += __shfl_xor(k_sq, off, 32);
                            }
                            if ((tid & 31) == 0)
                            {
                                shared.rec.sg_q[tid >> 5] = q_sq;
                                shared.rec.sg_k[tid >> 5] = k_sq;
                            }
#endif
                        }
                    }
                    if (tid == 128)
                    {
                        const float a_raw = inv.a_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                      static_cast<std::size_t>(h)];
                        const float x = a_raw + inv.dt_bias[h];
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        shared.rec.decay = expf(inv.A_log[h] * sp);
                    }
                    if (tid == 192)
                    {
                        const float b_raw = inv.b_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_v) +
                                                      static_cast<std::size_t>(h)];
                        shared.rec.beta = 1.0f / (1.0f + expf(-b_raw));
                    }
                    __syncthreads();

                    if (tid < 128)
                    {
                        float q_inv = rsqrtf(128.0f);
                        float k_inv = 1.0f;
                        if (inv.use_qk_l2norm)
                        {
#pragma clang fp contract(off)
#if defined(__GFX9__)
                            const float q_total = shared.rec.sg_q[0] + shared.rec.sg_q[1];
                            const float k_total = shared.rec.sg_k[0] + shared.rec.sg_k[1];
#else
                            const float q_w0 = shared.rec.sg_q[0] + shared.rec.sg_q[1];
                            const float q_w1 = shared.rec.sg_q[2] + shared.rec.sg_q[3];
                            const float q_total = q_w0 + q_w1;
                            const float k_w0 = shared.rec.sg_k[0] + shared.rec.sg_k[1];
                            const float k_w1 = shared.rec.sg_k[2] + shared.rec.sg_k[3];
                            const float k_total = k_w0 + k_w1;
#endif
                            q_inv = rsqrtf(128.0f) / sqrtf(q_total + 1e-6f);
                            k_inv = 1.0f / sqrtf(k_total + 1e-6f);
                        }
                        shared.rec.q_head[tid] *= q_inv;
                        if (inv.use_qk_l2norm)
                            shared.rec.k_head[tid] *= k_inv;
                    }
                    __syncthreads();

                    const float decay = shared.rec.decay;
                    const float beta = shared.rec.beta;
                    float *record_ptr = retain_rec
                        ? (compact_head + rec_offset_floats + static_cast<std::size_t>(row) * rec_stride_floats)
                        : nullptr;
                    if (retain_rec && chunk == 0)
                    {
                        if (tid < 128)
                            record_ptr[tid] = shared.rec.k_head[tid];
                        if (tid == 0)
                            record_ptr[rec_decay_off] = decay;
                    }

                    // Decay state (no FMA contraction with subsequent update)
                    {
#pragma clang fp contract(off)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            state[i] = state[i] * decay;
                    }
                    const float kv_dot = gdnOrderedQuarterFold(
                        gdnOrderedQuarterDot8(state, shared.rec.k_head, key_begin, segment, quarter));
                    const float v_val = raw_row[static_cast<std::size_t>(2 * key_span) +
                                                static_cast<std::size_t>(h) * 128u +
                                                static_cast<std::size_t>(vi)];
                    const float delta = (v_val - kv_dot) * beta;
                    if (retain_rec && group_lane == 0)
                        record_ptr[rec_corr_off + static_cast<std::size_t>(vi)] = delta;

                    // Delta-first FMA update matching rocm_dense_compact_apply bit-for-bit
                    {
#pragma clang fp contract(off)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            state[i] = fmaf(delta, shared.rec.k_head[key_begin + i], state[i]);
                    }
                    const float out_val = gdnOrderedQuarterFold(
                        gdnOrderedQuarterDot8(state, shared.rec.q_head, key_begin, segment, quarter));
                    if (group_lane == 0)
                    {
                        inv.attn_output[static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) +
                                        static_cast<std::size_t>(h) * 128u +
                                        static_cast<std::size_t>(vi)] = out_val;
                    }

                    // Retain relative checkpoint when required by GDNDenseCompactGeometry (e.g., row 7 -> cp1)
                    const unsigned completed = static_cast<unsigned>(row + 1);
                    const bool write_cp =
                        full_snapshots || ((completed % gdn::GDNDenseCompactGeometry::checkpoint_interval) == 0u);
                    if (write_cp)
                    {
                        const std::size_t cp_slot = full_snapshots
                            ? static_cast<std::size_t>(completed)
                            : static_cast<std::size_t>(completed / gdn::GDNDenseCompactGeometry::checkpoint_interval);
                        float *cp_ptr = compact_head + cp_offset_floats + cp_slot * cp_stride_floats + mat_off;
                        *reinterpret_cast<float4 *>(cp_ptr) = make_float4(state[0], state[1], state[2], state[3]);
                        *reinterpret_cast<float4 *>(cp_ptr + 4) = make_float4(state[4], state[5], state[6], state[7]);
                    }
                    __syncthreads();
                }

                if (chunk == 0 && tid == 0)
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
                        static_cast<unsigned>(live));
                }
            }
        }
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 6b: Exact 0-ULP GatedRMSNorm + SingleQ8 (gdn_out_q8 / meta)
        // =====================================================================
        {
            const int total_heads = live * n_v;
            for (int task = static_cast<int>(blockIdx.x);
                 task < total_heads;
                 task += static_cast<int>(grid_size))
            {
                const int row = task / n_v;
                const int h = task - row * n_v;
                const std::size_t head_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_z) +
                                             static_cast<std::size_t>(h) * 128u;
                float val = 0.0f;
                if (tid < 128)
                {
                    val = inv.attn_output[head_off + static_cast<std::size_t>(tid)];
                    float sq = device_fp32_contract::multiply(val, val);
#if defined(__GFX9__)
#pragma unroll
                    for (int off = 32; off > 0; off >>= 1)
                        sq = device_fp32_contract::add(sq, __shfl_xor(sq, off));
                    if ((tid & 63) == 0)
                        shared.norm.sg_sq[tid >> 6] = sq;
#else
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sq = device_fp32_contract::add(sq, __shfl_xor(sq, off, 32));
                    if ((tid & 31) == 0)
                        shared.norm.sg_sq[tid >> 5] = sq;
#endif
                }
                __syncthreads();
                if (tid < 128)
                {
#if defined(__GFX9__)
                    const float total = shared.norm.sg_sq[0] + shared.norm.sg_sq[1];
#else
                    const float w0 = device_fp32_contract::add(shared.norm.sg_sq[0], shared.norm.sg_sq[1]);
                    const float w1 = device_fp32_contract::add(shared.norm.sg_sq[2], shared.norm.sg_sq[3]);
                    const float total = device_fp32_contract::add(w0, w1);
#endif
                    const float inv_rms = rsqrtf(
                        device_fp32_contract::add(total * (1.0f / 128.0f), inv.ssm_norm_eps));
                    const float gamma_raw = inv.ssm_norm_gamma[tid];
                    const float gamma_eff = inv.ssm_norm_subtract_one ? (1.0f + gamma_raw) : gamma_raw;
                    const float gate_val = inv.z_out[head_off + static_cast<std::size_t>(tid)];
                    float gate_act = gate_val;
                    if (inv.ssm_norm_activation != GatedNormActivation::Identity)
                    {
                        const float denom = 1.0f + expf(-gate_val);
                        const float num = (inv.ssm_norm_activation == GatedNormActivation::SiLU) ? gate_val : 1.0f;
                        gate_act = num / denom;
                    }
                    const float norm_val = (val * inv_rms) * gamma_eff;
                    const float out_val = norm_val * gate_act;
                    inv.attn_output[head_off + static_cast<std::size_t>(tid)] = out_val;

                    const std::size_t elem_off = head_off + static_cast<std::size_t>(tid);
                    const std::size_t blk_off = elem_off >> 5;
                    quantizeBlock32Exact(out_val, gdn_out_q8, gdn_out_meta, elem_off, blk_off);
                }
                __syncthreads();
            }
        }
        gridBarrier(hc_sc.bar, grid_size, barrier_phase);

        // =====================================================================
        // Phase 7: Exact Serial-M1 ssm_out [H, N_z] -> attn_proj_out [live, H]
        // =====================================================================
        orderedQuantisedProjMultiRow<OutCB, false>(
            inv.w_out.quantised, inv.w_out.k_partitions, live, H, n_z,
            gdn_out_q8, gdn_out_meta, decoder, shared.fold,
            DirectRowMajorStore{inv.attn_proj_out, H});
    }

} // namespace llaminar2::rocm::grouped_verifier_gdn::detail
