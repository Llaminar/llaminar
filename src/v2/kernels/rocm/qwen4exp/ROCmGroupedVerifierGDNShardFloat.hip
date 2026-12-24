/**
 * @file ROCmGroupedVerifierGDNShardFloat.hip
 * @brief 1024-thread zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm Grouped MTP
 *        Verifier GDN megakernel (0-ULP serial-row equivalence across M = 1..16).
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN1024Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Float.cuh"

namespace llaminar2::rocm::grouped_verifier_gdn
{
namespace
{
    using namespace grouped_verifier;
    using namespace detail;

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierGDN1024FloatKernel(GroupedVerifierGDNInvocation inv)
    {
        __shared__ VerifierGDN1024Shared shared;
        static_assert(sizeof(shared) <= 65536u, "VerifierGDN1024Shared must fit in 64 KB LDS");

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int n_v = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        if (live == 0)
        {
            if (tid == 0 && inv.compact_transaction.storage != nullptr)
            {
                const std::size_t head_stride_floats = inv.compact_transaction.geometry.headStrideFloats();
                const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
                const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
                for (int h = bid; h < n_v; h += gdim)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage, head_stride_floats,
                        inv.compact_transaction.encoding, ret_prog, tx_rows_cap,
                        inv.compact_transaction.generation, inv.compact_transaction.layout,
                        inv.compact_transaction.arithmetic, h, 0u, 0u);
                }
            }
            return;
        }

        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int n_k = __builtin_amdgcn_readfirstlane(inv.n_k_heads);
        const int n_qkv = __builtin_amdgcn_readfirstlane(inv.w_qkv.n);
        const int n_z = __builtin_amdgcn_readfirstlane(inv.w_z.n);

        std::size_t tail_off = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(
            inv.scratch, inv.row_capacity, H, inv.hc.low_rank, tail_off);
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // Phases 1-3: Mixed Q8_0 / Floating HC Prefix -> mixed_out + mixed_q8/meta
        runHCPrefix1024Mixed<true, false, false>(
            inv.hc, hc_sc, live, inv.hc.two_term_up, decoder, shared.prefix, grid_size, barrier_phase);

        // Phase 4: Mixed Q8_0 / Floating w_qkv, w_z, w_a, w_b
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const bool fused_float_qkvz =
            (inv.w_qkv.encoding == WeightEncoding::BF16 || inv.w_qkv.encoding == WeightEncoding::FP16) &&
            (inv.w_z.encoding == inv.w_qkv.encoding) &&
            !inv.w_qkv.fp16_rne_activation && !inv.w_z.fp16_rne_activation &&
            (H & 7) == 0 && (H <= kPrefix1024LdsFloats);
        if (__builtin_expect(fused_float_qkvz, 1))
        {
            // Unified w_qkv + w_z column stream: stages mixed_out ONCE, eliminates w_z wave tail, 0-ULP identical!
            const int n_tot = n_qkv + n_z;
            const int c0 = __builtin_amdgcn_readfirstlane((bid * n_tot) / gdim);
            const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * n_tot) / gdim);
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
            const int lane = tid & 63;
            const int k4 = H >> 2;
            const int k8 = H >> 3;
            const bool is_fp16 = (inv.w_qkv.encoding == WeightEncoding::FP16);
            const int r_step = __builtin_amdgcn_readfirstlane(
                (4 * H <= kPrefix1024LdsFloats) ? 4 : ((2 * H <= kPrefix1024LdsFloats) ? 2 : 1));
            const auto *in_base = fast_cb::uniformPtr(inv.hc.mixed_out);
            const auto *w_qkv_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.w_qkv.floating_weights));
            const auto *w_z_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.w_z.floating_weights));
            const std::uint32_t w_stride_bytes = static_cast<std::uint32_t>(H) << 1u;
            auto *lds_act4 = reinterpret_cast<float4 *>(shared.prefix);
#pragma unroll 1
            for (int r_base = 0; r_base < live; r_base += r_step)
            {
                const int r_cnt = __builtin_amdgcn_readfirstlane(
                    (live - r_base < r_step) ? (live - r_base) : r_step);
#pragma unroll 1
                for (int r = 0; r < r_cnt; ++r)
                {
                    const auto *in_r = reinterpret_cast<const float4 *>(
                        in_base + static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(H));
                    float4 *dst_r = lds_act4 + static_cast<std::size_t>(r) * static_cast<std::size_t>(k4);
                    for (int i = tid; i < k4; i += kThreads1024)
                    {
                        const uint4 u = fast_cb::loadG4<false>(in_r + i);
                        dst_r[i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                                               __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                auto runUnified = [&]<bool IsFP16>() __attribute__((always_inline)) {
                    auto dot8T = [&](const uint4 &wu, float4 a0, float4 a1) __attribute__((always_inline)) -> float {
                        if constexpr (!IsFP16)
                        {
                            float s = a0.x * __uint_as_float((wu.x & 0xFFFFu) << 16u);
                            s = fmaf(a0.y, __uint_as_float(wu.x & 0xFFFF0000u), s);
                            s = fmaf(a0.z, __uint_as_float((wu.y & 0xFFFFu) << 16u), s);
                            s = fmaf(a0.w, __uint_as_float(wu.y & 0xFFFF0000u), s);
                            s = fmaf(a1.x, __uint_as_float((wu.z & 0xFFFFu) << 16u), s);
                            s = fmaf(a1.y, __uint_as_float(wu.z & 0xFFFF0000u), s);
                            s = fmaf(a1.z, __uint_as_float((wu.w & 0xFFFFu) << 16u), s);
                            s = fmaf(a1.w, __uint_as_float(wu.w & 0xFFFF0000u), s);
                            return s;
                        }
                        else
                        {
                            const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.x));
                            const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.y));
                            const float2 h2 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.z));
                            const float2 h3 = __half22float2(*reinterpret_cast<const __half2 *>(&wu.w));
                            float s = a0.x * h0.x;
                            s = fmaf(a0.y, h0.y, s); s = fmaf(a0.z, h1.x, s); s = fmaf(a0.w, h1.y, s);
                            s = fmaf(a1.x, h2.x, s); s = fmaf(a1.y, h2.y, s); s = fmaf(a1.z, h3.x, s); s = fmaf(a1.w, h3.y, s);
                            return s;
                        }
                    };
#pragma unroll 1
                    for (int gcol = c0 + wave; gcol < c1; gcol += 16)
                    {
                        const bool is_z = (gcol >= n_qkv);
                        const int lcol = is_z ? (gcol - n_qkv) : gcol;
                        const std::uint8_t *col_ptr =
                            (is_z ? w_z_raw : w_qkv_raw) +
                            static_cast<std::uint64_t>(static_cast<std::uint32_t>(lcol)) *
                            static_cast<std::uint64_t>(w_stride_bytes);
                        const auto r_w = fast_cb::makeSlcBufferRsrc(col_ptr);
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        if (lane < k8)
                        {
                            uint4 wu_cur = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(lane) << 4u);
#pragma unroll 1
                            for (int j = lane; j < k8; j += 64)
                            {
                                uint4 wu_nxt{};
                                if (j + 64 < k8)
                                    wu_nxt = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(j + 64) << 4u);
                                const int k4_0 = j << 1;
                                acc0 += dot8T(wu_cur, lds_act4[k4_0], lds_act4[k4_0 + 1]);
                                if (r_cnt > 1) acc1 += dot8T(wu_cur, lds_act4[k4 + k4_0], lds_act4[k4 + k4_0 + 1]);
                                if (r_cnt > 2) acc2 += dot8T(wu_cur, lds_act4[2 * k4 + k4_0], lds_act4[2 * k4 + k4_0 + 1]);
                                if (r_cnt > 3) acc3 += dot8T(wu_cur, lds_act4[3 * k4 + k4_0], lds_act4[3 * k4 + k4_0 + 1]);
                                wu_cur = wu_nxt;
                            }
                        }
                        float *dst_mat = is_z ? inv.z_out : inv.qkv_out;
                        const int dst_stride = is_z ? n_z : n_qkv;
                        const float r0 = waveReduceSum64Float(acc0);
                        if (lane == 0) dst_mat[static_cast<std::size_t>(r_base) * static_cast<std::size_t>(dst_stride) + lcol] = r0;
                        if (r_cnt > 1)
                        {
                            const float r1 = waveReduceSum64Float(acc1);
                            if (lane == 0) dst_mat[static_cast<std::size_t>(r_base + 1) * static_cast<std::size_t>(dst_stride) + lcol] = r1;
                        }
                        if (r_cnt > 2)
                        {
                            const float r2 = waveReduceSum64Float(acc2);
                            if (lane == 0) dst_mat[static_cast<std::size_t>(r_base + 2) * static_cast<std::size_t>(dst_stride) + lcol] = r2;
                        }
                        if (r_cnt > 3)
                        {
                            const float r3 = waveReduceSum64Float(acc3);
                            if (lane == 0) dst_mat[static_cast<std::size_t>(r_base + 3) * static_cast<std::size_t>(dst_stride) + lcol] = r3;
                        }
                    }
                };
                if (!is_fp16) runUnified.template operator()<false>();
                else          runUnified.template operator()<true>();
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        else
#endif
        {
            denseMixedProjGrid1024<4>(
                inv.w_qkv, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
                decoder, shared.prefix, DirectRowMajorStore{inv.qkv_out, n_qkv});
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            denseMixedProjGrid1024<4>(
                inv.w_z, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
                decoder, shared.prefix, DirectRowMajorStore{inv.z_out, n_z});
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        {
            const int n_ab_cols = 2 * n_v;
            const int total_ab = live * n_ab_cols;
            const int team4 = __builtin_amdgcn_readfirstlane(tid >> 8);
            const int t256 = tid & 255;
            float *team_lds = shared.prefix + team4 * 256;
            const bool ab_is_q8 =
                (inv.w_a.encoding == WeightEncoding::NativeQuantised && inv.w_a.quantised.codebook_id == 19) &&
                (inv.w_b.encoding == WeightEncoding::NativeQuantised && inv.w_b.quantised.codebook_id == 19);
#pragma unroll 1
            for (int base_t = bid * 4; base_t < total_ab; base_t += gdim * 4)
            {
                const int ti = base_t + team4;
                const bool active = (ti < total_ab);
                const int row = active ? (ti / n_ab_cols) : 0;
                const int c_ab = active ? (ti - row * n_ab_cols) : 0;
                const bool is_a = (c_ab < n_v);
                const int col = is_a ? c_ab : (c_ab - n_v);
                if (ab_is_q8)
                {
                    gdn1024QuantisedQ8AB4TeamsTask(
                        is_a ? inv.w_a : inv.w_b,
                        row, col, active, H, n_v,
                        hc_sc.mixed_q8, hc_sc.mixed_meta,
                        is_a ? inv.a_out : inv.b_out,
                        team_lds, t256);
                }
                else
                {
                    floatingProj4TeamsTask1024(
                        is_a ? inv.w_a : inv.w_b,
                        row, col, active, inv.hc.mixed_out,
                        is_a ? inv.a_out : inv.b_out,
                        team_lds, t256);
                }
                if (base_t + gdim * 4 < total_ab)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, true);

        // Phase 5: Causal ShortConv1d (k=4) + SiLU + per-row snapshot capture (chain & prefix tree)
        {
            const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
            const auto *tm = inv.tree_metadata;
            const bool is_tree = (tm != nullptr && tm->has_tree_metadata != 0u);
            const int gtid = bid * kThreads1024 + tid;
            const int gstride = gdim * kThreads1024;
            for (int c = gtid; c < n_qkv; c += gstride)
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
                    const bool conv_in_place = (inv.conv_snapshots == nullptr);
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
                        if (!conv_in_place)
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
                    if (conv_in_place && inv.conv_state_mut != nullptr)
                    {
                        inv.conv_state_mut[static_cast<std::size_t>(c) * 3u + 0u] = h0;
                        inv.conv_state_mut[static_cast<std::size_t>(c) * 3u + 1u] = h1;
                        inv.conv_state_mut[static_cast<std::size_t>(c) * 3u + 2u] = h2;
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
            gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, true);
        }

        // Phase 6a: ValueMajor GDN Recurrence + ExactCorrections compact retention (or in-place)
        {
            const bool rec_in_place = (inv.compact_transaction.storage == nullptr);
            const std::uint32_t head_stride_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.headStrideFloats());
            const std::uint32_t cp_offset_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointOffsetFloats());
            const std::uint32_t cp_stride_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.checkpointStrideFloats());
            const std::uint32_t rec_offset_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordsOffsetFloats());
            const std::uint32_t rec_stride_f = rec_in_place ? 0u : static_cast<std::uint32_t>(inv.compact_transaction.geometry.recordStrideFloats());
            const gdn::GDNDenseRetentionProgram ret_prog = inv.compact_transaction.geometry.retentionProgram();
            const int tx_rows_cap = inv.compact_transaction.geometry.rowsPerRequest();
            const bool full_snapshots = !rec_in_place && gdn1024IsFullSnapshotRetention(ret_prog, live, tx_rows_cap);
            const bool retain_rec = !rec_in_place && !full_snapshots;
            const auto *tm = inv.tree_metadata;
            const bool is_tree = (!rec_in_place && tm != nullptr && tm->has_tree_metadata != 0u);
            const std::uint16_t leaf_mask =
                (tm != nullptr && tm->is_leaf_mask != 0u)
                    ? tm->is_leaf_mask
                    : static_cast<std::uint16_t>(1u << (live - 1));
            const int key_span = n_k << 7;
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
                const int h = __builtin_amdgcn_readfirstlane(chunk_idx / cph);
                const int chunk = __builtin_amdgcn_readfirstlane(chunk_idx - h * cph);
                const int vi_begin = __builtin_amdgcn_readfirstlane((chunk * 128) / cph);
                const int vi_end = __builtin_amdgcn_readfirstlane(((chunk + 1) * 128) / cph);
                const int vi_cnt = __builtin_amdgcn_readfirstlane(vi_end - vi_begin);
                const bool rec_active = (local_vi < vi_cnt);
                const int vi = vi_begin + (rec_active ? local_vi : 0);
                int src_h = h + inv.global_v_offset;
                src_h %= n_k;
                if (src_h < 0) src_h += n_k;

                float *compact_head = rec_in_place
                    ? nullptr
                    : (inv.compact_transaction.storage +
                       static_cast<std::size_t>(h) * static_cast<std::size_t>(head_stride_f));
                const int total_f4 = vi_cnt * 32;

                {
                    const float *init_head = (rec_in_place ? inv.rec_state_mut : inv.compact_transaction.initial_state) +
                                             static_cast<std::size_t>(h) * (128u * 128u) +
                                             static_cast<std::size_t>(vi_begin) * 128u;
                    auto *cp0_4 = rec_in_place
                        ? nullptr
                        : reinterpret_cast<float4 *>(
                              compact_head + cp_offset_f + static_cast<std::size_t>(vi_begin) * 128u);
                    auto *slab_4 = reinterpret_cast<float4 *>(shared.rec.cp_slab);
                    for (int i = tid; i < total_f4; i += kThreads1024)
                    {
                        const uint4 vu = fast_cb::loadG4<true>(init_head + static_cast<std::size_t>(i) * 4u);
                        const float4 vf = make_float4(
                            __uint_as_float(vu.x), __uint_as_float(vu.y),
                            __uint_as_float(vu.z), __uint_as_float(vu.w));
                        if (!rec_in_place)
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
                    const int r_slot = tid >> 7;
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
                        if (!rec_in_place)
                        {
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

                if (rec_in_place)
                {
                    if (rec_active)
                    {
                        *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin) =
                            make_float4(state[0], state[1], state[2], state[3]);
                        *reinterpret_cast<float4 *>(shared.rec.cp_slab[local_vi] + key_begin + 4) =
                            make_float4(state[4], state[5], state[6], state[7]);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    auto *rec_dst4 = reinterpret_cast<float4 *>(
                        inv.rec_state_mut + static_cast<std::size_t>(h) * (128u * 128u) +
                        static_cast<std::size_t>(vi_begin) * 128u);
                    const auto *slab_4 = reinterpret_cast<const float4 *>(shared.rec.cp_slab);
                    for (int i = tid; i < total_f4; i += kThreads1024)
                        fast_cb::storeG4NT(rec_dst4 + i, slab_4[i]);
                }
                else if (chunk == 0 && tid == 0)
                {
                    gdn1024WriteCompactHeader(
                        inv.compact_transaction.storage, head_stride_f,
                        inv.compact_transaction.encoding, ret_prog, tx_rows_cap,
                        inv.compact_transaction.generation, inv.compact_transaction.layout,
                        inv.compact_transaction.arithmetic, h,
                        static_cast<unsigned>(live), static_cast<unsigned>(live), suppressed_cp_mask);
                }
                if (chunk_idx + gdim < total_chunks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, bid < total_chunks);
        }

        // Phase 6b: 8-Head/CTA GatedRMSNorm -> attn_output (+ gdn_out_q8 if w_out is quantised)
        const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
        auto *raw_scratch = static_cast<std::uint8_t *>(inv.scratch);
        auto *gdn_out_q8 = reinterpret_cast<std::int8_t *>(raw_scratch + tail_off);
        auto *gdn_out_meta = reinterpret_cast<float2 *>(
            raw_scratch + tail_off + align64(m_cap * static_cast<std::size_t>(n_z) * sizeof(std::int8_t)));
        const bool out_is_quant = (inv.w_out.encoding == WeightEncoding::NativeQuantised);
        {
            const int total_heads = live * n_v;
            const int total_groups = (total_heads + 7) >> 3;
            const int hslot = tid >> 7;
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
                    if (out_is_quant)
                    {
                        const std::size_t elem_off = head_off + static_cast<std::size_t>(l128);
                        gdn1024QuantizeBlock32Fast<true>(out_val, gdn_out_q8, gdn_out_meta, elem_off, elem_off >> 5);
                    }
                }
                if (grp + gdim < total_groups)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, bid < total_groups);
        }

        // Phase 7: Mixed Q8_0 / Floating w_out [H, N_z] -> attn_proj_out (+ optional inline PeerPush AR on M=1)
        denseMixedProjGrid1024<4>(
            inv.w_out, live, inv.attn_output, gdn_out_q8, gdn_out_meta,
            decoder, shared.prefix, DirectRowMajorStore{inv.attn_proj_out, H});

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (inv.inline_out_peer_push_enabled && live == 1 && H == 2048)
        {
            auto *lds_pp = reinterpret_cast<std::uint8_t *>(shared.prefix);
            if (inline_pp::rocmRetireLastCTA(
                    hc_sc.bar + inline_pp::kRetireCounterWordOffset,
                    reinterpret_cast<std::uint32_t *>(lds_pp + inline_pp::kRetireLdsFlagByteOffset),
                    grid_size, tid))
            {
                inline_pp::rocmInlinePeerPushP4Small<true, 2048u>(
                    inv.inline_out_peer_push, inv.attn_proj_out, inv.attn_proj_out, lds_pp);
            }
        }
#endif
    }
} // namespace

namespace detail
{
    const void *getGDNVerifierKernelShardFloat() noexcept
    {
        return reinterpret_cast<const void *>(&groupedVerifierGDN1024FloatKernel);
    }
} // namespace detail
} // namespace llaminar2::rocm::grouped_verifier_gdn
