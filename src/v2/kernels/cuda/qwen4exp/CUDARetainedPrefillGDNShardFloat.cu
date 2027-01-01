/**
 * @file CUDARetainedPrefillGDNShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA Prefill GDN shard for {BF16, FP16, FP32, Q8_0} mixes.
 *
 * Covers 100% of `UD-Q8_K_XL` (Q8_0 hc_down/hc_inj/alpha/beta + BF16 hc_up/qkv/z/ssm_out) AND 100% of pure
 * `BF16`/`FP16`/`FP32` models with 2-term BF16/FP16 Tensor Cores + Q8_0 IMMA, `0 B` spills across sm_80;86;89;90,
 * and zero `.text` impact on quantized `Shard[1-3]`.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"

namespace llaminar2::cuda::retained_prefill_gdn
{
namespace
{
    template <bool kSkipHC>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, 2)
#endif
    void cudaRetainedPrefillGDNFloatKernel(const __grid_constant__ PrefillGDNInvocation inv)
    {
        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillGDNShared sh;
        __shared__ volatile std::uintptr_t s_scratch_addr;
        __shared__ volatile int s_gdn_ctx[8];
        if (retained_prefill::localTid() == 0)
        {
            s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_gdn_ctx[0] = live_rows_init;
            s_gdn_ctx[1] = static_cast<int>(blockIdx.x);
            s_gdn_ctx[2] = static_cast<int>(gridDim.x);
            s_gdn_ctx[3] = 1;
            s_gdn_ctx[4] = 0;
            s_gdn_ctx[5] = 0;
            s_gdn_ctx[6] = 0;
            s_gdn_ctx[7] = 0;
        }
        __syncthreads();
        const volatile int &live_rows = s_gdn_ctx[0];
        const volatile int &cta_id    = s_gdn_ctx[1];
        const volatile int &num_ctas  = s_gdn_ctx[2];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };
        auto sptr = [&](int idx) -> unsigned char * {
            return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
        };

        auto run_float_or_q8 = [&](const PrefillMatrixOperand &op,
                                   const float *x_fp32,
                                   const int8_t *x_q8,
                                   const float *x_sc,
                                   float *out,
                                   float *split_buf,
                                   int max_sk) -> int {
            if (retained_prefill::isFloatingWeightEncoding(op.encoding))
            {
                return retained_prefill::runPrefillFloatGemm(
                    reinterpret_cast<uint8_t *>(&sh.two_term),
                    x_fp32, op.floating_weights, op.encoding,
                    out, nullptr, split_buf, nullptr,
                    live_rows, op.n, op.k, op.n, 0, max_sk, cta_id, num_ctas);
            }
            retained_prefill::persistentImmaGemmTileLoop<19>(
                sh.imma, x_q8, x_sc, nullptr, op.quantised, live_rows,
                cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out, op.n});
            return 1;
        };

        if constexpr (!kSkipHC)
        {
            // Phase 1: Optional HC Write + BranchRMSNorm(4H) + SingleQ8 + Floating Injection
            {
                retained_prefill::phasePrefillHCWriteNormQ8(
                    sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                    inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                    inv.trunk_out, inv.norm_gain, inv.normalized_out,
                    reinterpret_cast<int8_t *>(sptr(0)),
                    reinterpret_cast<float *>(sptr(1)),
                    nullptr,
                    inv.injection, inv.injection_out, cta_id, num_ctas,
                    (inv.hidden <= 2560) ? sh.norm_work.row : nullptr,
                    (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                    nullptr);
                grid_sync();
                retained_prefill::phasePrefillHCFoldInjection(
                    inv.injection, (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                    inv.injection_out, live_rows, cta_id, num_ctas);

                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    retained_prefill::persistentHCInjectionQuant<19u>(
                        reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        inv.injection.quantised, live_rows, inv.injection_out, cta_id, num_ctas);
                }

                // Phase 2a: HC Down [R, 4H] (floating TC or Q8_0 IMMA, Split-K into unused read_logits_out)
                int hc_dn_sk = 1;
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_down.encoding))
                {
                    const int max_sk = (inv.hidden * 4) / max(1, inv.low_rank);
                    hc_dn_sk = retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.normalized_out, inv.hc_down.floating_weights, inv.hc_down.encoding,
                        inv.raw_down_out, nullptr, inv.read_logits_out, nullptr,
                        live_rows, inv.low_rank, 4 * inv.hidden, inv.low_rank, 0, max_sk, cta_id, num_ctas);
                }
                else
                {
                    hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        inv.hc_down.quantised, live_rows,
                        inv.raw_down_out, inv.read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                        nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
                }
                if (retained_prefill::localTid() == 0) s_gdn_ctx[3] = hc_dn_sk;
                __syncthreads();
                grid_sync();
            }

            // Phase 2b + 3a + 3b: /4-SiLU -> HC Up -> ResidualRead + SingleQ8(mixed_out)
            {
                const int hc_dn_sk = s_gdn_ctx[3];
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                {
                    retained_prefill::phasePrefillHCDownSiluFloatOnly(
                        live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                        (hc_dn_sk > 1) ? inv.read_logits_out : nullptr, hc_dn_sk, cta_id, num_ctas);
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
                        (hc_dn_sk > 1) ? inv.read_logits_out : nullptr, hc_dn_sk);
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
                    nullptr,
                    nullptr, nullptr, cta_id, num_ctas);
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
                nullptr,
                nullptr, nullptr, cta_id, num_ctas);
            grid_sync();
        }

        // Phase 4: QKV + Z + Alpha + Beta (any mix of BF16/FP16/FP32/Q8_0)
        {
            const auto *mix_q8 = reinterpret_cast<const int8_t *>(sptr(7));
            const auto *mix_sc = reinterpret_cast<const float *>(sptr(8));
            (void)run_float_or_q8(inv.w_qkv, inv.mixed_out, mix_q8, mix_sc, inv.qkv_out, nullptr, 1);
            (void)run_float_or_q8(inv.w_z,   inv.mixed_out, mix_q8, mix_sc, inv.z_out,   nullptr, 1);
            const bool can_fused_ab =
                retained_prefill::isFloatingWeightEncoding(inv.w_a.encoding) &&
                retained_prefill::isFloatingWeightEncoding(inv.w_b.encoding) &&
                (inv.n_v_heads > 0 && inv.n_v_heads <= 32) && ((inv.hidden & 3) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(inv.mixed_out) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(inv.w_a.floating_weights) &
                  ((inv.w_a.encoding == WeightEncoding::FP32) ? 15u : 7u)) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(inv.w_b.floating_weights) &
                  ((inv.w_b.encoding == WeightEncoding::FP32) ? 15u : 7u)) == 0u);
            if (can_fused_ab)
            {
                detail::phase4FusedAlphaBeta(
                    sh, inv.mixed_out, inv.w_a, inv.w_b, inv.a_out, inv.b_out,
                    live_rows, inv.n_v_heads, inv.hidden, cta_id, num_ctas);
            }
            else
            {
                (void)run_float_or_q8(inv.w_a, inv.mixed_out, mix_q8, mix_sc, inv.a_out, nullptr, 1);
                (void)run_float_or_q8(inv.w_b, inv.mixed_out, mix_q8, mix_sc, inv.b_out, nullptr, 1);
            }
            grid_sync();
        }

        // Phase 5 + 6: Causal ShortConv1d + SiLU + Q/K L2Norm + GDN Recurrence (exact shared helpers!)
        {
            const bool fuse_qk = ((inv.n_k_heads & 1) == 0) && ((inv.w_qkv.n & 255) == 0);
            detail::phase5ShortConvAndNorm(
                inv, sh.norm_256, live_rows, reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                cta_id, num_ctas, fuse_qk);
            grid_sync();
            if (!fuse_qk)
            {
                detail::phase5bQKL2Norm(
                    inv, live_rows, reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                    cta_id, num_ctas);
                grid_sync();
            }
            else if (detail::gdnShortConvChunkLen(live_rows, inv.w_qkv.n, num_ctas) < live_rows)
            {
                const int n_qkv = inv.w_qkv.n;
                const int tid = retained_prefill::localTid();
                const int total_threads = num_ctas * 256;
                for (int ch = cta_id * 256 + tid; ch < n_qkv; ch += total_threads)
                {
                    float *cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
                    cs[0] = inv.qkv_out[static_cast<std::size_t>(live_rows - 3) * n_qkv + ch];
                    cs[1] = inv.qkv_out[static_cast<std::size_t>(live_rows - 2) * n_qkv + ch];
                    cs[2] = inv.qkv_out[static_cast<std::size_t>(live_rows - 1) * n_qkv + ch];
                }
            }

            if (live_rows >= 32)
            {
                detail::phase6aWYChunkPrep(inv, sh, s_scratch_addr, live_rows, cta_id, num_ctas);
                grid_sync();
                detail::phase6bWYStatePropAndOutput(inv, sh, s_scratch_addr, live_rows, cta_id, num_ctas);
            }
            else
            {
                detail::phase6SerialRecurrence(
                    inv, sh, live_rows,
                    reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                    cta_id, num_ctas);
            }
            grid_sync();
        }

        // Phase 6d + 7: GatedRMSNorm -> ssm_out (floating TC or Q8_0 IMMA)
        {
            const bool out_float = retained_prefill::isFloatingWeightEncoding(inv.ssm_out.encoding);
            detail::phase6dGatedNormQ8(
                inv, live_rows,
                out_float ? nullptr : reinterpret_cast<int8_t *>(sptr(7)),
                out_float ? nullptr : reinterpret_cast<float *>(sptr(8)),
                nullptr, cta_id, num_ctas);
            grid_sync();

            if (out_float)
            {
                const int partials_per_row = (inv.scratch_bytes > inv.scratch_off[0])
                    ? static_cast<int>((inv.scratch_bytes - inv.scratch_off[0]) /
                                       (sizeof(float) * static_cast<std::size_t>(live_rows)))
                    : 0;
                const int max_sk = min(4, partials_per_row / max(1, inv.hidden));
                const int sk = retained_prefill::runPrefillFloatGemm(
                    reinterpret_cast<uint8_t *>(&sh.two_term),
                    inv.attn_output, inv.ssm_out.floating_weights, inv.ssm_out.encoding,
                    inv.attn_proj_out, nullptr, (max_sk > 1) ? reinterpret_cast<float *>(sptr(0)) : nullptr, nullptr,
                    live_rows, inv.hidden, inv.ssm_out.k, inv.hidden, 0, max_sk, cta_id, num_ctas);
                if (sk > 1)
                {
                    grid_sync();
                    retained_prefill::foldHCDownSplitK(
                        reinterpret_cast<const float *>(sptr(0)), inv.attn_proj_out,
                        live_rows, inv.hidden, sk, cta_id, num_ctas);
                }
            }
            else
            {
                retained_prefill::persistentImmaGemmTileLoop<19>(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    nullptr, inv.ssm_out.quantised, live_rows, cta_id, num_ctas,
                    retained_prefill::DirectStoreEpilogue{inv.attn_proj_out, inv.hidden});
            }
        }
    }
} // namespace

namespace detail
{
    const void *lookupPrefillGDNShardFloatEntry(bool skip_hc) noexcept
    {
        return skip_hc
            ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNFloatKernel<true>)
            : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNFloatKernel<false>);
    }
} // namespace detail
} // namespace llaminar2::cuda::retained_prefill_gdn
