/**
 * @file CUDARetainedPrefillQSAShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA Prefill QSA Pre & Post shard for {BF16, FP16, FP32, Q8_0} mixes.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"

namespace llaminar2::cuda::retained_prefill_qsa
{
namespace
{
    template <bool kSkipHC>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaRetainedPrefillQSAPreFloatKernel(const __grid_constant__ PrefillQSAPreInvocation inv)
    {
        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillQSAPreShared sh;
        __shared__ volatile std::uintptr_t s_scratch_addr;
        __shared__ volatile int s_qsa_ctx[6];
        if (retained_prefill::localTid() == 0)
        {
            s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_qsa_ctx[0] = *inv.d_cached_tokens;
            s_qsa_ctx[1] = *inv.d_ring_head;
            s_qsa_ctx[2] = live_rows_init;
            s_qsa_ctx[3] = static_cast<int>(blockIdx.x);
            s_qsa_ctx[4] = static_cast<int>(gridDim.x);
            s_qsa_ctx[5] = 1;
        }
        __syncthreads();
        const volatile int &live_rows = s_qsa_ctx[2];
        const volatile int &cta_id    = s_qsa_ctx[3];
        const volatile int &num_ctas  = s_qsa_ctx[4];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };
        auto sptr = [&](int idx) -> unsigned char * {
            return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
        };

        // Phase 0: Pre-append replay & per-row AttentionDeviceParams
        {
            const int tid0 = retained_prefill::localTid();
            const int prefix = s_qsa_ctx[0];
            const int cursor = s_qsa_ctx[1];
            const int cap = inv.kv_token_capacity;
            const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
            const int pos0 = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;

            if (cta_id == 0 && tid0 == 0 && inv.replay_out != nullptr)
            {
                if (cursor < 0 || cursor >= cap || prefix < 0 || prefix + live_rows > cap || pos0 < prefix)
                    __trap();
                *inv.replay_out = {prefix, live_rows, pos0 - prefix};
            }
            if (inv.row_params_out != nullptr)
            {
                for (int r = cta_id * 256 + tid0; r < live_rows; r += num_ctas * 256)
                {
                    const int pos_r = inv.position_ids_device ? inv.position_ids_device[r] : (inv.first_position + r);
                    inv.row_params_out[r] = {prefix + r + 1, cap, pos_r, 0, origin, cap};
                }
            }
        }

        if constexpr (!kSkipHC)
        {
            // Phase 1 + 2a: HC Write + Norm + Injection + HC Down
            {
                auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
                auto *norm_scales = reinterpret_cast<float *>(sptr(1));
                auto *inj_parts   = (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr;
                retained_prefill::phasePrefillHCWriteNormQ8(
                    sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                    inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                    inv.trunk_out, inv.norm_gain, inv.normalized_out,
                    norm_codes, norm_scales, nullptr, inv.injection, inv.injection_out, cta_id, num_ctas,
                    (inv.hidden <= 2560) ? sh.norm_work.row : nullptr, inj_parts, nullptr);
                grid_sync();
                retained_prefill::phasePrefillHCFoldInjection(
                    inv.injection, inj_parts, inv.injection_out, live_rows, cta_id, num_ctas);
                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    retained_prefill::persistentHCInjectionQuant<19u>(
                        norm_codes, norm_scales, inv.injection.quantised, live_rows,
                        inv.injection_out, cta_id, num_ctas);
                }

                int dn_sk = 1;
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_down.encoding))
                {
                    const int max_sk = (inv.hidden * 4) / max(1, inv.low_rank);
                    dn_sk = retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.normalized_out, inv.hc_down.floating_weights, inv.hc_down.encoding,
                        inv.raw_down_out, nullptr, inv.read_logits_out, nullptr,
                        live_rows, inv.low_rank, 4 * inv.hidden, inv.low_rank, 0, max_sk, cta_id, num_ctas);
                }
                else
                {
                    dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                        sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                        inv.raw_down_out, inv.read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                        nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
                }
                if (retained_prefill::localTid() == 0) s_qsa_ctx[5] = dn_sk;
                __syncthreads();
                grid_sync();
            }

            // Phase 2b + 3a + 3b: /4-SiLU -> HC Up -> ResidualRead + SingleQ8(mixed_out)
            {
                const int dn_sk = s_qsa_ctx[5];
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                {
                    retained_prefill::phasePrefillHCDownSiluFloatOnly(
                        live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                        (dn_sk > 1) ? inv.read_logits_out : nullptr, dn_sk, cta_id, num_ctas);
                    grid_sync();
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.activated_down_out, inv.hc_up.floating_weights, inv.hc_up.encoding,
                        inv.read_logits_out, nullptr, nullptr, nullptr,
                        live_rows, 4 * inv.hidden, inv.low_rank, 4 * inv.hidden, 0, 1, cta_id, num_ctas);
                    grid_sync();
                }
                else
                {
                    auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
                    auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
                    auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
                    auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
                    retained_prefill::phasePrefillHCDownSiluTwoTerm(
                        live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                        (dn_sk > 1) ? inv.read_logits_out : nullptr, dn_sk);
                    grid_sync();
                    retained_prefill::persistentTwoTermImmaGemm<19>(
                        sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
                    grid_sync();
                }

                retained_prefill::phasePrefillHCReadNormQ8(
                    sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    reinterpret_cast<int8_t *>(sptr(7)),
                    reinterpret_cast<float *>(sptr(8)),
                    nullptr, nullptr, nullptr, cta_id, num_ctas);
                grid_sync();
            }
        }
        else
        {
            retained_prefill::phasePrefillSkipHCQuantizeMixed<false>(
                nullptr, live_rows, inv.hidden, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                reinterpret_cast<int8_t *>(sptr(7)),
                reinterpret_cast<float *>(sptr(8)),
                nullptr, nullptr, nullptr, cta_id, num_ctas);
            grid_sync();
        }

        // Phase 4: Wq (QSASplitQGate) + Wk + Wv + qsa_key + optional ranking-guarded qsa_query
        {
            const bool term_only = inv.terminal_row_only;
            const int q_rows = term_only ? 1 : static_cast<int>(live_rows);
            const std::size_t q_row_off = term_only ? static_cast<std::size_t>(live_rows - 1) : 0u;
            const std::size_t q_h_off = q_row_off * static_cast<std::size_t>(inv.hidden);
            const std::size_t q_blk_off = q_row_off * static_cast<std::size_t>(inv.hidden >> 5);
            const int q_dim = inv.local_q_heads * 256;
            const int kv_dim = inv.local_kv_heads * 256;
            const auto *mix_q8 = reinterpret_cast<const int8_t *>(sptr(7));
            const auto *mix_sc = reinterpret_cast<const float *>(sptr(8));

            // Wq -> Q & fa_gate
            float *q_dst = inv.Q + q_row_off * static_cast<std::size_t>(q_dim);
            float *gate_dst = inv.fa_gate + q_row_off * static_cast<std::size_t>(q_dim);
            if (retained_prefill::isFloatingWeightEncoding(inv.wq.encoding))
            {
                (void)retained_prefill::runPrefillFloatGemm(
                    reinterpret_cast<uint8_t *>(&sh.two_term),
                    inv.mixed_out + q_h_off, inv.wq.floating_weights, inv.wq.encoding,
                    q_dst, gate_dst, nullptr, nullptr,
                    q_rows, inv.wq.n, inv.hidden, q_dim, 0, 1, cta_id, num_ctas,
                    retained_prefill::FloatGemmEpilogue::QSASplitQGate);
            }
            else
            {
                retained_prefill::persistentImmaGemmTileLoop<19>(
                    sh.imma, mix_q8 + q_h_off, mix_sc + q_blk_off, nullptr,
                    inv.wq.quantised, q_rows, cta_id, num_ctas,
                    retained_prefill::QSASplitQGateEpilogue{q_dst, gate_dst, q_dim});
            }

            auto run_direct = [&](const PrefillMatrixOperand &op, const float *xf,
                                  const int8_t *xq, const float *xs, float *dst, int rows) {
                if (retained_prefill::isFloatingWeightEncoding(op.encoding))
                {
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        xf, op.floating_weights, op.encoding,
                        dst, nullptr, nullptr, nullptr,
                        rows, op.n, op.k, op.n, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::persistentImmaGemmTileLoop<19>(
                        sh.imma, xq, xs, nullptr, op.quantised, rows, cta_id, num_ctas,
                        retained_prefill::DirectStoreEpilogue{dst, op.n});
                }
            };

            run_direct(inv.wk, inv.mixed_out, mix_q8, mix_sc, inv.K, live_rows);
            run_direct(inv.wv, inv.mixed_out, mix_q8, mix_sc, inv.V, live_rows);
            if (inv.qsa_key.encoding != WeightEncoding::Absent && inv.qsa_key_out != nullptr)
                run_direct(inv.qsa_key, inv.mixed_out, mix_q8, mix_sc, inv.qsa_key_out, live_rows);
            if (inv.qsa_query.encoding != WeightEncoding::Absent && inv.qsa_query_out != nullptr &&
                (!inv.qsa_query_ranking_only ||
                 (s_qsa_ctx[0] + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow))
            {
                run_direct(inv.qsa_query, inv.mixed_out + q_h_off, mix_q8 + q_h_off, mix_sc + q_blk_off,
                           inv.qsa_query_out + q_row_off * 512u, q_rows);
            }
            (void)kv_dim;
            grid_sync();
        }

        // Phase 5: Per-(row, head) Q/K RMSNorm + RoPE + FP16/Q8_1 KV ring append + ring cursor advance
        const int tid = retained_prefill::localTid();
        const int prefix = s_qsa_ctx[0];
        const int cursor = s_qsa_ctx[1];
        const int cap = inv.kv_token_capacity;
        const int n_q = inv.local_q_heads;
        const int n_kv = inv.local_kv_heads;
        const int q_dim = n_q * 256;
        const int kv_dim = n_kv * 256;
        const int heads_per_row = n_q + n_kv;
        const int rotary_dim = inv.rotary_dim;
        const int half_rotary = rotary_dim >> 1;

        if (cta_id == 0 && tid == 0)
        {
            *inv.d_ring_head = (cursor + live_rows) % cap;
            const int next_cached = prefix + live_rows;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        auto process_head = [&](int row, int phys, int h, int pp) __attribute__((always_inline)) {
            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(row) * q_dim + h * 256;
                float val = q_head[tid];
                if (inv.q_norm_gamma != nullptr)
                    val = detail::qsaPrefillHeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                sh.post.vals[pp][tid] = val;
                __syncthreads();
                float out = val;
                if (tid < half_rotary)
                    out = sh.post.vals[pp][tid] * sh.post.s_cos[tid] -
                          sh.post.vals[pp][tid + half_rotary] * sh.post.s_sin[tid];
                else if (tid < rotary_dim)
                {
                    const int p = tid - half_rotary;
                    out = sh.post.vals[pp][p] * sh.post.s_sin[p] + sh.post.vals[pp][tid] * sh.post.s_cos[p];
                }
                q_head[tid] = out;
            }
            else
            {
                const int kv_h = h - n_q;
                float *k_head = inv.K + static_cast<std::size_t>(row) * kv_dim + kv_h * 256;
                const float *v_head = inv.V + static_cast<std::size_t>(row) * kv_dim + kv_h * 256;
                float kval = k_head[tid];
                const float vval = v_head[tid];
                if (inv.k_norm_gamma != nullptr)
                    kval = detail::qsaPrefillHeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                if (!inv.skip_k_rope)
                {
                    sh.post.vals[pp][tid] = kval;
                    __syncthreads();
                    if (tid < half_rotary)
                        kval = sh.post.vals[pp][tid] * sh.post.s_cos[tid] -
                               sh.post.vals[pp][tid + half_rotary] * sh.post.s_sin[tid];
                    else if (tid < rotary_dim)
                    {
                        const int p = tid - half_rotary;
                        kval = sh.post.vals[pp][p] * sh.post.s_sin[p] + sh.post.vals[pp][tid] * sh.post.s_cos[p];
                    }
                }
                else if (inv.k_norm_gamma != nullptr)
                {
                    __syncthreads();
                }
                k_head[tid] = kval;
                const std::size_t byte_off =
                    static_cast<std::size_t>(phys) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                if (!inv.kv_is_q8_1)
                {
                    auto *k_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                    auto *v_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                    k_dst[tid] = __float2half_rn(kval);
                    v_dst[tid] = __float2half_rn(vval);
                }
                else
                {
                    __syncthreads();
                    const int blk = tid >> 5;
                    const int lane = tid & 31;
#pragma unroll 1
                    for (int is_v = 0; is_v < 2; ++is_v)
                    {
                        const float src_val = is_v ? vval : kval;
                        const auto basis = is_v ? inv.kv_v_hadamard_basis : inv.kv_k_hadamard_basis;
                        void *const bank = is_v ? inv.kv_values_data : inv.kv_keys_data;
                        const float rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            src_val, sh.post.vals[pp], tid, 256, basis, rotary_dim);
                        auto *dst = reinterpret_cast<Q8_1Block *>(static_cast<unsigned char *>(bank) + byte_off);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(rot, dst + blk, lane);
                    }
                }
            }
        };

        auto load_rope_row = [&](int row) __attribute__((always_inline)) {
            __syncthreads();
            const int pos_r = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
            if (tid < half_rotary)
            {
                const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                __sincosf(static_cast<float>(pos_r) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
            }
            __syncthreads();
        };

        const bool term = inv.terminal_row_only;
        const int grp_sz = term ? 1 : ((live_rows >= num_ctas) ? heads_per_row : ((live_rows >= 64) ? 2 : 1));
        const int n_hgrps = term ? 1 : ((heads_per_row + grp_sz - 1) / grp_sz);
        const int kv_prefix_tasks = (live_rows - 1) * n_kv;
        const int total_tasks = term ? (kv_prefix_tasks + heads_per_row) : (live_rows * n_hgrps);
        int pp = 0;
        for (int task = cta_id; task < total_tasks; task += num_ctas)
        {
            int row, h0, h1;
            if (term)
            {
                if (task < kv_prefix_tasks)
                {
                    row = task / n_kv;
                    h0 = n_q + (task - row * n_kv);
                }
                else
                {
                    row = live_rows - 1;
                    h0 = task - kv_prefix_tasks;
                }
                h1 = h0 + 1;
            }
            else
            {
                row = task / n_hgrps;
                const int hg = task - row * n_hgrps;
                h0 = hg * grp_sz;
                h1 = min(heads_per_row, h0 + grp_sz);
            }
            if (h0 < n_q || !inv.skip_k_rope)
                load_rope_row(row);
            const int phys = (cursor + row) % cap;
            for (int h = h0; h < h1; ++h)
            {
                process_head(row, phys, h, pp);
                pp ^= 1;
            }
        }
    }

    /** @brief Roofline 2-CTA/SM persistent cooperative QSA Post-Attention kernel for floating Wo. */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaRetainedPrefillQSAPostFloatKernel(const __grid_constant__ PrefillQSAPostInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0)
            return;

        __shared__ alignas(128) uint8_t s_gemm[16640];
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const bool term_only = inv.terminal_row_only;
        const int post_rows = term_only ? 1 : live_rows;
        const std::size_t row_off = term_only
            ? static_cast<std::size_t>(live_rows - 1) * static_cast<std::size_t>(inv.feature_dim)
            : 0u;
        float *attn_base = inv.attn_in_out + row_off;
        const float *gate_base = inv.fa_gate + row_off;

        // Phase 1: In-place sigmoid output gate
        {
            const std::size_t total = static_cast<std::size_t>(post_rows) * static_cast<std::size_t>(inv.feature_dim);
            const std::size_t stride = static_cast<std::size_t>(num_ctas) * 256u;
            for (std::size_t off = static_cast<std::size_t>(cta_id) * 256u + threadIdx.x; off < total; off += stride)
            {
                const float gv = gate_base[off];
                const float g = 1.0f / (1.0f + expf(-gv));
                attn_base[off] *= g;
            }
        }
        cooperative_groups::this_grid().sync();

        // Phase 2: Floating Wo [H, feature_dim] (2-term BF16/FP16 TC + auto Split-K into scratch_off[2])
        auto *split_ptr = reinterpret_cast<float *>(static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[2]);
        const std::size_t avail_bytes = (inv.scratch_bytes > inv.scratch_off[2])
            ? (inv.scratch_bytes - inv.scratch_off[2]) : 0u;
        const int max_sk = term_only
            ? 1
            : min(4, static_cast<int>(avail_bytes /
                  (sizeof(float) * static_cast<std::size_t>(post_rows) * static_cast<std::size_t>(max(1, inv.hidden)))));
        const int sk = retained_prefill::runPrefillFloatGemm(
            s_gemm, attn_base, inv.wo.floating_weights, inv.wo.encoding,
            inv.wo_out, nullptr, (max_sk > 1) ? split_ptr : nullptr, nullptr,
            post_rows, inv.hidden, inv.feature_dim, inv.hidden, 0, max_sk, cta_id, num_ctas);
        if (sk > 1)
        {
            cooperative_groups::this_grid().sync();
            retained_prefill::foldHCDownSplitK(split_ptr, inv.wo_out, post_rows, inv.hidden, sk, cta_id, num_ctas);
        }
    }
} // namespace

namespace detail
{
    const void *lookupPrefillQSAPreShardFloatEntry(bool skip_hc) noexcept
    {
        return skip_hc
            ? reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreFloatKernel<true>)
            : reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreFloatKernel<false>);
    }

    const void *lookupPrefillQSAPostShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPostFloatKernel);
    }
} // namespace detail
} // namespace llaminar2::cuda::retained_prefill_qsa
