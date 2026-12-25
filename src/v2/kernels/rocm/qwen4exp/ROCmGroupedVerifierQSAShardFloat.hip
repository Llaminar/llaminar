/**
 * @file ROCmGroupedVerifierQSAShardFloat.hip
 * @brief 1024-thread zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm Grouped MTP
 *        Verifier QSA Pre-Attention & Post-Attention megakernels (0-ULP across M = 1..16).
 */
#define LLAMINAR_QSA_SKIP_DENSEFA_M1_KERNELS 1
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA1024Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Float.cuh"

namespace llaminar2::rocm::grouped_verifier_qsa
{
namespace
{
    using namespace grouped_verifier;
    using namespace detail;

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPre1024FloatKernel(GroupedVerifierQSAPreInvocation inv)
    {
        __shared__ VerifierQSA1024PreShared<19> shared;
        static_assert(sizeof(shared) <= 65536u, "VerifierQSA1024PreShared must fit in 64 KB LDS");

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;

        // Step 0: Exact prepareReplay + snapshotPrior on CTA 0 (runs even for live == 0!)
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

        // Optional Phase 0: MTP InputMix prefix (quantised or floating fc)
        if (__builtin_expect(inv.has_mtp_input_mix, 0))
        {
            const int H_m = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
            const int b_per_h = H_m >> 5;
            const std::size_t m_cap = static_cast<std::size_t>(inv.row_capacity);
            const std::size_t h_u = static_cast<std::size_t>(H_m);
            const std::size_t bh_u = static_cast<std::size_t>(b_per_h);
            const bool fc_is_quant = (inv.mtp_mix.fc.encoding == WeightEncoding::NativeQuantised);

            auto *raw_m = static_cast<std::uint8_t *>(inv.scratch);
            auto *concat_q8 = reinterpret_cast<std::int8_t *>(raw_m + align64(kBarrierBytes));
            auto *concat_meta = reinterpret_cast<float2 *>(
                raw_m + align64(kBarrierBytes) + align64(m_cap * 4u * 2u * h_u * sizeof(std::int8_t)));

            const int n_hidden_tasks = live * 4;
            const int total_p1_tasks = n_hidden_tasks + live;
#pragma unroll 1
            for (int task = bid; task < total_p1_tasks; task += gdim)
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
                    if (tid < 256)
                    {
                        for (int c = tid; c < H_m; c += 256)
                        {
                            const float x = src[c];
                            partial = fmaf(x, x, partial);
                        }
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, shared.prefix, static_cast<unsigned>(tid), tid < 256);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(
                        shared.prefix[0], H_m, inv.mtp_mix.eps);
                    for (int c = tid; c < H_m; c += kThreads1024)
                    {
                        const float nv = qwen4exp::branch_norm_native::normalizedElement(src[c], inv_rms, gain[c]);
                        nh_dst[c] = nv;
                        if (cc_hi) cc_hi[c] = nv;
                    }
                    if (fc_is_quant)
                    {
                        workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                        const int sg = tid >> 5;
                        const int wl = tid & 31;
                        for (int b = sg; b < b_per_h; b += (kThreads1024 >> 5))
                        {
                            const std::size_t c_off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                            quantizeBlock32Exact<false>(nh_dst[c_off], q8_hi, meta_hi, c_off, static_cast<std::size_t>(b));
                        }
                    }
                }
                else
                {
                    const int row = task - n_hidden_tasks;
                    const std::size_t row_off = static_cast<std::size_t>(row) * h_u;
                    const std::size_t b0_q8 = (static_cast<std::size_t>(row) * 8u) * h_u;
                    const std::size_t b0_meta = (static_cast<std::size_t>(row) * 8u) * bh_u;
                    const auto *in4 = reinterpret_cast<const float4 *>(inv.mtp_mix.embedding_in + row_off);
                    const auto *g4 = reinterpret_cast<const float4 *>(inv.mtp_mix.embedding_norm_gamma);
                    auto *out4 = reinterpret_cast<float4 *>(inv.mtp_mix.norm_embedding_out + row_off);
                    float *warp_sums = shared.prefix;
                    const int cols4 = H_m >> 2;

                    if (tid < 256)
                    {
                        float sum_sq = 0.0f;
                        for (int i = tid; i < cols4; i += 256)
                        {
                            const float4 v = in4[i];
                            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                        }
#if defined(__GFX9__)
                        sum_sq += __shfl_xor(sum_sq, 32);
                        sum_sq += __shfl_xor(sum_sq, 16);
                        sum_sq += __shfl_xor(sum_sq, 8);
                        sum_sq += __shfl_xor(sum_sq, 4);
                        sum_sq += __shfl_xor(sum_sq, 2);
                        sum_sq += __shfl_xor(sum_sq, 1);
                        if ((tid & 63) == 0) warp_sums[tid >> 6] = sum_sq;
#else
                        sum_sq += __shfl_xor(sum_sq, 16, 32);
                        sum_sq += __shfl_xor(sum_sq, 8, 32);
                        sum_sq += __shfl_xor(sum_sq, 4, 32);
                        sum_sq += __shfl_xor(sum_sq, 2, 32);
                        sum_sq += __shfl_xor(sum_sq, 1, 32);
                        if ((tid & 31) == 0) warp_sums[tid >> 5] = sum_sq;
#endif
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#if defined(__GFX9__)
                    if (tid < 4)
                    {
                        float ts = warp_sums[tid];
                        ts += __shfl_xor(ts, 2);
                        ts += __shfl_xor(ts, 1);
                        if (tid == 0) warp_sums[0] = ts;
                    }
#else
                    if (tid == 0)
                        warp_sums[0] = (warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) +
                                       (warp_sums[4] + warp_sums[5] + warp_sums[6] + warp_sums[7]);
#endif
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / static_cast<float>(H_m)) + inv.mtp_mix.eps);
                    for (int i = tid; i < cols4; i += kThreads1024)
                    {
                        const float4 v = in4[i];
                        const float4 g = g4[i];
                        const float4 res = make_float4(v.x * inv_rms * g.x, v.y * inv_rms * g.y,
                                                       v.z * inv_rms * g.z, v.w * inv_rms * g.w);
                        out4[i] = res;
                        if (inv.mtp_mix.concat_out)
                        {
#pragma unroll
                            for (int br = 0; br < 4; ++br)
                                reinterpret_cast<float4 *>(
                                    inv.mtp_mix.concat_out + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u)[i] = res;
                        }
                    }
                    if (fc_is_quant)
                    {
                        workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                        const int sg = tid >> 5;
                        const int wl = tid & 31;
                        float *row_out = inv.mtp_mix.norm_embedding_out + row_off;
                        for (int b = sg; b < b_per_h; b += (kThreads1024 >> 5))
                        {
                            const int off = (b << 5) + wl;
                            quantizeBlock32Exact<false>(
                                row_out[off], concat_q8 + b0_q8, concat_meta + b0_meta,
                                static_cast<std::size_t>(off), static_cast<std::size_t>(b));
                        }
                        workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();
                        const int h_u4 = H_m >> 4;
                        const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(concat_q8 + b0_q8);
                        for (int br = 1; br < 4; ++br)
                        {
                            auto *dst_q8_u4 = reinterpret_cast<uint4 *>(
                                concat_q8 + (static_cast<std::size_t>(row * 4 + br) * 2u) * h_u);
                            for (int i = tid; i < h_u4; i += kThreads1024) dst_q8_u4[i] = src_q8_u4[i];
                            auto *dst_meta = concat_meta + (static_cast<std::size_t>(row * 4 + br) * 2u) * bh_u;
                            for (int b = tid; b < b_per_h; b += kThreads1024) dst_meta[b] = concat_meta[b0_meta + b];
                        }
                    }
                }
                if (task + gdim < total_p1_tasks)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, bid < total_p1_tasks);

            if (fc_is_quant || inv.mtp_mix.concat_out != nullptr)
            {
                denseMixedProjGrid1024<2>(
                    inv.mtp_mix.fc, live * 4, inv.mtp_mix.concat_out, concat_q8, concat_meta,
                    decoder, shared.prefix, QSAQkvStore1024{inv.mtp_mix.projected_out, nullptr, H_m, false});
            }
            else
            {
                const int m_eff = live * 4;
                const int K_m = H_m << 1;
                const int c0 = __builtin_amdgcn_readfirstlane((bid * H_m) / gdim);
                const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H_m) / gdim);
                if (c0 < c1)
                {
                    const bool is_fp32 = (inv.mtp_mix.fc.encoding == WeightEncoding::FP32);
                    const int enc_mode = (inv.mtp_mix.fc.encoding == WeightEncoding::FP16) ? 1 : 0;
                    const auto *w_raw = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.mtp_mix.fc.floating_weights));
                    const int team = tid >> 8;
                    const int lane256 = tid & 255;
                    float *my_red = shared.prefix + team * 256;
                    float *lds_act = shared.prefix + 1024;
                    const std::uint32_t w_stride = is_fp32 ? (static_cast<std::uint32_t>(K_m) << 2u)
                                                           : (static_cast<std::uint32_t>(K_m) << 1u);
                    const int cols4 = H_m >> 2;
                    for (int r_eff = 0; r_eff < m_eff; ++r_eff)
                    {
                        const auto *emb4 = reinterpret_cast<const float4 *>(
                            inv.mtp_mix.norm_embedding_out + static_cast<std::size_t>(r_eff >> 2) * h_u);
                        const auto *hid4 = reinterpret_cast<const float4 *>(
                            inv.mtp_mix.norm_hidden_out + static_cast<std::size_t>(r_eff) * h_u);
                        auto *dst4 = reinterpret_cast<float4 *>(lds_act);
                        for (int i = tid; i < cols4; i += kThreads1024)
                        {
                            dst4[i] = emb4[i];
                            dst4[cols4 + i] = hid4[i];
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        for (int c_base = c0; c_base < c1; c_base += 4)
                        {
                            const int col = c_base + team;
                            const bool cvalid = (col < c1);
                            float acc = 0.0f;
                            if (cvalid)
                            {
                                const std::uint8_t *col_ptr =
                                    w_raw + static_cast<std::uint64_t>(col) * static_cast<std::uint64_t>(w_stride);
                                for (int k = lane256; k < K_m; k += 256)
                                {
                                    const float wv = is_fp32
                                        ? __uint_as_float(fast_cb::loadG32<true>(reinterpret_cast<const float *>(col_ptr) + k))
                                        : decodeFloat16WeightBits(
                                              fast_cb::loadG16<true>(reinterpret_cast<const std::uint16_t *>(col_ptr) + k), enc_mode);
                                    acc += lds_act[k] * wv;
                                }
                            }
                            const float val = reduceFloating256Team(acc, my_red, lane256);
                            if (cvalid && lane256 == 0)
                                inv.mtp_mix.projected_out[static_cast<std::size_t>(r_eff) * h_u + static_cast<std::size_t>(col)] = val;
                        }
                        if (r_eff + 1 < m_eff)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
            }
            gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, true);
        }

        // Phases 1-3: Mixed Q8_0 / Floating HC Prefix -> mixed_out + mixed_q8/meta
        runHCPrefix1024Mixed<true, false, false>(
            inv.hc, hc_sc, live, inv.hc.two_term_up, decoder, shared.prefix, grid_size, barrier_phase);

        // Phase 4: Mixed Q8_0 / Floating Wq (split Q/fa_gate), Wk, Wv, qsa_key, optional qsa_query
        const int q_stride = __builtin_amdgcn_readfirstlane(inv.local_q_heads * 256);
        const int kv_stride = __builtin_amdgcn_readfirstlane(inv.local_kv_heads * 256);
        denseMixedProjGrid1024<4>(
            inv.wq, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
            decoder, shared.prefix, QSAQkvStore1024{inv.Q_out, inv.fa_gate_out, q_stride, true});
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        denseMixedProjGrid1024<4>(
            inv.wk, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
            decoder, shared.prefix, DirectRowMajorStore{inv.K_out, kv_stride});
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        denseMixedProjGrid1024<4>(
            inv.wv, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
            decoder, shared.prefix, DirectRowMajorStore{inv.V_out, kv_stride});

        if (inv.has_qsa_indexer)
        {
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            denseMixedProjGrid1024<4>(
                inv.qsa_key, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
                decoder, shared.prefix, DirectRowMajorStore{inv.raw_key_out, 128});
            const bool run_query =
                inv.has_query_proj &&
                (!inv.query_ranking_only_guard ||
                 (__builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) + live >
                  qwen4exp::QwenSparseFirstRankingLogicalRow));
            if (run_query)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                denseMixedProjGrid1024<4>(
                    inv.qsa_query, live, inv.hc.mixed_out, hc_sc.mixed_q8, hc_sc.mixed_meta,
                    decoder, shared.prefix, DirectRowMajorStore{inv.query_out, 512});
            }
        }

        const bool do_kv_append = inv.has_qsa_indexer || inv.has_dense_kv_append;
        const bool advance_kv_cursors = inv.has_dense_kv_append || (inv.d_ring_head_mut != nullptr);
        const int orig_ring_head = do_kv_append ? __builtin_amdgcn_readfirstlane(*inv.d_ring_head) : 0;
        const int orig_cached_tokens = advance_kv_cursors ? __builtin_amdgcn_readfirstlane(*inv.d_cached_tokens) : 0;
        gridBarrier1024<true>(hc_sc.bar, grid_size, barrier_phase, true);

        // Phase 5: Q/K RMSNorm + RoPE + FP16 / Hadamard Q8_1 KV Append + RetainCandidates
        if (advance_kv_cursors && bid == 0 && tid == 0)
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
#if defined(__GFX9__)
            const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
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
                        std::size_t kv_off = 0u;
                        if (do_kv_append)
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
                        const bool write_fp16_kv = do_kv_append && !inv.kv_is_q8_1;
                        qsaNormAndRoPE256Wave64(
                            k_head, inv.k_norm_gamma, inv.qk_norm_eps,
                            !inv.skip_k_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                            write_fp16_kv, write_fp16_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                            lane);
                        if (do_kv_append)
                        {
                            const float *v_head = inv.V_out +
                                                  static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_stride) +
                                                  static_cast<std::size_t>(kh) * 256u;
                            if (__builtin_expect(inv.kv_is_q8_1, 0))
                            {
                                __threadfence_block();
                                qsaAppendQ81Head256Wave64(
                                    k_head, static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off,
                                    inv.kv_k_hadamard_basis, inv.rotary_dim, lane);
                                qsaAppendQ81Head256Wave64(
                                    v_head, static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off,
                                    inv.kv_v_hadamard_basis, 0, lane);
                            }
                            else
                            {
                                const float4 vv = *reinterpret_cast<const float4 *>(v_head + lane * 4);
                                auto *dst_v2 = reinterpret_cast<uint2 *>(
                                                   static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) +
                                               lane;
                                *dst_v2 = make_uint2(packHalf2BitsExact(vv.x, vv.y), packHalf2BitsExact(vv.z, vv.w));
                            }
                        }
                    }
                }
            }
#else
            const int hslot = tid >> 6;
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
                        write_kv = do_kv_append;
                        if (write_kv)
                        {
                            const int cap = __builtin_amdgcn_readfirstlane(inv.kv_token_capacity);
                            const int slot = (orig_ring_head + kv_row) % cap;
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
                const bool write_fp16_kv = write_kv && !inv.kv_is_q8_1;
                qsaNormAndRoPE256Slot(
                    active, head_ptr, gamma, inv.qk_norm_eps,
                    do_rope, pos, inv.rotary_dim, inv.rope_neg_log_theta,
                    shared.norm.head_buf[safe_slot], shared.norm.sg_sq[safe_slot],
                    write_fp16_kv, write_fp16_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                    lane);
                if (inv.kv_is_q8_1)
                {
                    const bool do_q81_kv = active && !is_q && write_kv;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (do_q81_kv) __threadfence_block();
                    qsaAppendQ81Head256Slot(
                        do_q81_kv, head_ptr,
                        do_q81_kv ? (static_cast<std::uint8_t *>(inv.kv_keys_data) + kv_off) : nullptr,
                        shared.norm.head_buf[safe_slot],
                        inv.kv_k_hadamard_basis, inv.rotary_dim, lane);
                    const float *v_head = do_q81_kv
                        ? (inv.V_out +
                           static_cast<std::size_t>(kv_row) * static_cast<std::size_t>(kv_stride) +
                           static_cast<std::size_t>(kv_kh) * 256u)
                        : nullptr;
                    qsaAppendQ81Head256Slot(
                        do_q81_kv, v_head,
                        do_q81_kv ? (static_cast<std::uint8_t *>(inv.kv_values_data) + kv_off) : nullptr,
                        shared.norm.head_buf[safe_slot],
                        inv.kv_v_hadamard_basis, 0, lane);
                }
                else if (active && !is_q && write_kv)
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

    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierQSAPost1024FloatKernel(GroupedVerifierQSAPostInvocation inv)
    {
        __shared__ alignas(64) float lds_buf[kPrefix1024LdsFloats];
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
        const bool wo_is_quant = (inv.wo.encoding == WeightEncoding::NativeQuantised);
        unsigned barrier_phase = 0u;

        // Phase 1: Exact sigmoid(fa_gate) * attn_in_out -> FP32 (+ SingleQ8 if wo is quantised)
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
                    if (wo_is_quant)
                        quantizeBlock32Exact(gated, attn_q8, attn_meta, elem, static_cast<std::size_t>(blk));
                }
            }
            gridBarrier1024<true>(bar, grid_size, barrier_phase, bid < total_blocks);
        }

        // Phase 2: Mixed Q8_0 / Floating Wo [H, F] -> attn_proj_out (+ optional inline PeerPush AR on M=1)
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        denseMixedProjGrid1024<4>(
            inv.wo, live, inv.attn_in_out, attn_q8, attn_meta,
            decoder, lds_buf, DirectRowMajorStore{inv.attn_proj_out, H});

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (inv.inline_out_peer_push_enabled && live == 1 && H == 2048)
        {
            auto *lds_pp = reinterpret_cast<std::uint8_t *>(lds_buf);
            if (inline_pp::rocmRetireLastCTA(
                    bar + inline_pp::kRetireCounterWordOffset,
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
    const void *getQSAPreVerifierKernelFloat() noexcept
    {
        return reinterpret_cast<const void *>(&groupedVerifierQSAPre1024FloatKernel);
    }

    const void *getQSAPostVerifierKernelFloat() noexcept
    {
        return reinterpret_cast<const void *>(&groupedVerifierQSAPost1024FloatKernel);
    }
} // namespace detail
} // namespace llaminar2::rocm::grouped_verifier_qsa
