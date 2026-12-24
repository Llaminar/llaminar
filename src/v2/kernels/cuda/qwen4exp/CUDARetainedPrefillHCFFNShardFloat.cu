/**
 * @file CUDARetainedPrefillHCFFNShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA Prefill HC+MoE FFN shard for {BF16, FP16, FP32, Q8_0} mixes.
 *
 * Covers BOTH:
 * - `UD-Q8_K_XL` `blk.0..39`: Q8_0 hc_down/hc_inj + BF16 hc_up + BF16 shared + **roofline V3 Q8_0 IMMA routed MoE**!
 * - `UD-Q8_K_XL` `blk.40` & pure `BF16`/`FP16`/`FP32`: BF16/FP16/FP32 HC + shared + **2-term TC BF16/FP16 routed MoE**
 *   with zero-copy `packed_src` gather and dynamic tile work-stealing across all resident CTAs!
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"

namespace llaminar2::cuda::retained_prefill_hc_ffn
{
namespace
{
    __device__ __forceinline__ const DeviceMoEPlacementBank *resolvePrefillFloatPlacementBank(
        const DeviceMoELayerRuntime *runtime) noexcept
    {
        if (!runtime)
            return nullptr;
        const DeviceMoEPlacementBank *banks =
            (runtime->current_batch_llep_transient_bank_active != 0u)
                ? runtime->banks
                : (runtime->overlay_placement_banks ? runtime->overlay_placement_banks : runtime->banks);
        const std::uint32_t bank_idx = runtime->overlay_epoch_ticket
            ? static_cast<std::uint32_t>(runtime->overlay_epoch_ticket->selector & 1u)
            : (runtime->active_bank & 1u);
        return &banks[bank_idx];
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaRetainedPrefillHCFFNFloatKernel(const __grid_constant__ PrefillHCFFNInvocation inv)
    {
        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillHCFFNShared sh;
        __shared__ volatile std::uintptr_t s_scratch_addr;
        __shared__ const DeviceMoEPlacementBank *s_bank;
        __shared__ volatile int s_ctx[6]; // [0]=live_rows, [1]=cta_id, [2]=num_ctas, [3]=r_sk, [4]=hc_dn_sk, [5]=status
        if (retained_prefill::localTid() == 0)
        {
            s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_bank = resolvePrefillFloatPlacementBank(inv.runtime_layer);
            s_ctx[0] = live_rows_init;
            s_ctx[1] = static_cast<int>(blockIdx.x);
            s_ctx[2] = static_cast<int>(gridDim.x);
            s_ctx[3] = 1;
            s_ctx[4] = 1;
            s_ctx[5] = 0;
        }
        __syncthreads();
        const volatile int &live_rows = s_ctx[0];
        const volatile int &cta_id    = s_ctx[1];
        const volatile int &num_ctas  = s_ctx[2];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };
        auto sptr = [&](int idx) -> unsigned char * {
            if (inv.overlay_routed_in_partials && idx >= 17 && idx <= 21)
                return reinterpret_cast<unsigned char *>(inv.route_partials) + inv.scratch_off[idx];
            return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
        };

        auto find_active_expert = [](const std::uint32_t *off, int n_act, std::uint32_t tile) -> int {
            int lo = 0, hi = n_act - 1;
            while (lo < hi)
            {
                const int mid = (lo + hi + 1) >> 1;
                if (off[mid] <= tile) lo = mid;
                else hi = mid - 1;
            }
            return lo;
        };

        // Zero expert_counts[0..E-1]
        {
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sptr(12));
            const int tid = retained_prefill::localTid();
            for (int e = cta_id * 256 + tid; e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
        }

        // Phase 1 + 2a: Optional HC Write + BranchRMSNorm + Injection + HC Down
        if (!inv.skip_hc_prefix)
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            auto *inj_parts   = (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr;
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales, nullptr,
                inv.hc_injection, inv.hc_injection_out, cta_id, num_ctas,
                (inv.hidden <= 2560) ? sh.norm_work.row : nullptr, inj_parts, nullptr);
            grid_sync();
            retained_prefill::phasePrefillHCFoldInjection(
                inv.hc_injection, inj_parts, inv.hc_injection_out, live_rows, cta_id, num_ctas);
            if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && inv.hc_injection_out != nullptr)
            {
                retained_prefill::persistentHCInjectionQuant<19u>(
                    norm_codes, norm_scales, inv.hc_injection.quantised, live_rows,
                    inv.hc_injection_out, cta_id, num_ctas);
            }

            int hc_dn_sk = 1;
            if (retained_prefill::isFloatingWeightEncoding(inv.hc_down.encoding))
            {
                const int max_sk = (inv.hidden * 4) / max(1, inv.low_rank);
                hc_dn_sk = retained_prefill::runPrefillFloatGemm(
                    sh.moe.raw, inv.hc_normalized_out, inv.hc_down.floating_weights, inv.hc_down.encoding,
                    inv.hc_raw_down_out, nullptr, inv.hc_read_logits_out, nullptr,
                    live_rows, inv.low_rank, 4 * inv.hidden, inv.low_rank, 0, max_sk, cta_id, num_ctas);
            }
            else
            {
                hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                    sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                    inv.hc_raw_down_out, inv.hc_read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                    nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
            }
            if (retained_prefill::localTid() == 0) s_ctx[4] = hc_dn_sk;
            __syncthreads();
            grid_sync();
        }

        // Phase 2b + 3a + 3b: /4-SiLU -> HC Up -> ResidualRead + FFN SingleQ8 + SharedGateDot
        {
            if (!inv.skip_hc_prefix)
            {
                const int hc_dn_sk = s_ctx[4];
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                {
                    retained_prefill::phasePrefillHCDownSiluFloatOnly(
                        live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                        (hc_dn_sk > 1) ? inv.hc_read_logits_out : nullptr, hc_dn_sk, cta_id, num_ctas);
                    grid_sync();
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, inv.hc_activated_down_out, inv.hc_up.floating_weights, inv.hc_up.encoding,
                        inv.hc_read_logits_out, nullptr, nullptr, nullptr,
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
                        live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                        (hc_dn_sk > 1) ? inv.hc_read_logits_out : nullptr, hc_dn_sk);
                    grid_sync();
                    retained_prefill::persistentTwoTermImmaGemm<19>(
                        sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                    grid_sync();
                }
            }

            retained_prefill::phasePrefillHCReadNormQ8(
                sh.norm_work.red, live_rows, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                inv.ffn_norm_gain != nullptr, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)), nullptr,
                inv.shared_gate_inp, reinterpret_cast<float *>(sptr(10)), cta_id, num_ctas,
                (inv.hidden <= 2560) ? sh.norm_work.row : nullptr, inv.skip_hc_prefix);
            grid_sync();
        }

        const float *ffn_in = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;

        // Phase 4a: Router GEMM -> router_logits (sptr(11)) [with optional Split-K into inv.route_partials]
        {
            auto *router_logits = reinterpret_cast<float *>(sptr(11));
            int r_sk_out = 1;
            if (inv.router_weights.encoding == WeightEncoding::NativeQuantised)
            {
                retained_prefill::persistentImmaGemmTileLoop<19>(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)), nullptr,
                    inv.router_weights.quantised, live_rows, cta_id, num_ctas,
                    retained_prefill::DirectStoreEpilogue{router_logits, inv.num_experts});
            }
            else if (inv.router_weights.encoding == WeightEncoding::FP32 &&
                     live_rows >= 16 && inv.num_experts >= 32 && ((inv.hidden & 31) == 0) &&
                     ((reinterpret_cast<std::uintptr_t>(ffn_in) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(inv.router_weights.floating_weights) & 15u) == 0u))
            {
                const int r_max_sk = (inv.top_k * inv.hidden) / max(1, inv.num_experts);
                const int r_sk = retained_prefill::persistentF32xF32Router64x64TC(
                    sh.moe.raw, ffn_in, static_cast<const float *>(inv.router_weights.floating_weights),
                    router_logits, inv.route_partials, r_max_sk,
                    live_rows, inv.num_experts, inv.hidden, cta_id, num_ctas);
                if (r_sk > 1)
                {
                    if (inv.num_experts <= 512 && inv.top_k <= 16)
                        r_sk_out = r_sk;
                    else
                    {
                        grid_sync();
                        retained_prefill::foldHCDownSplitK(
                            inv.route_partials, router_logits, live_rows, inv.num_experts, r_sk, cta_id, num_ctas);
                    }
                }
            }
            else
            {
                const int r_max_sk = (inv.num_experts <= 512 && inv.top_k <= 16)
                    ? ((inv.top_k * inv.hidden) / max(1, inv.num_experts)) : 1;
                const int r_sk = retained_prefill::runPrefillFloatGemm(
                    sh.moe.raw, ffn_in, inv.router_weights.floating_weights, inv.router_weights.encoding,
                    router_logits, nullptr, (r_max_sk > 1) ? inv.route_partials : nullptr, nullptr,
                    live_rows, inv.num_experts, inv.hidden, inv.num_experts, 0, r_max_sk, cta_id, num_ctas);
                if (r_sk > 1)
                    r_sk_out = r_sk;
            }
            if (retained_prefill::localTid() == 0) s_ctx[3] = r_sk_out;
            __syncthreads();
            grid_sync();
        }

        // Phase 4b: Exact Softmax + Top-K + local expert histogram
        {
            const int tid = retained_prefill::localTid();
            const int warp = tid >> 5;
            const unsigned lane = static_cast<unsigned>(tid & 31);
            auto *router_logits = reinterpret_cast<float *>(sptr(11));
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sptr(12));
            const std::uint8_t *local_mask = s_bank ? s_bank->local_compute_mask : inv.direct_local_mask;
            const int r_sk = s_ctx[3];
            const int n_exp = inv.num_experts;
            const int top_k = inv.top_k;
            const std::size_t split_stride = static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(n_exp);

            if (n_exp <= 512 && top_k <= 16)
            {
                const int wpr = min(8, max(1, (live_rows + num_ctas - 1) / num_ctas));
                if (warp < wpr)
                {
#pragma unroll 1
                    for (int row = cta_id * wpr + warp; row < live_rows; row += num_ctas * wpr)
                    {
                        const float *logits = (r_sk > 1)
                            ? (inv.route_partials + static_cast<std::size_t>(row) * n_exp)
                            : (router_logits + static_cast<std::size_t>(row) * n_exp);
                        float v[16];
                        float rmax = -INFINITY;
#pragma unroll
                        for (int i = 0; i < 16; ++i)
                        {
                            const int e = i * 32 + static_cast<int>(lane);
                            float val = -INFINITY;
                            if (e < n_exp)
                            {
                                val = logits[e];
                                for (int ks = 1; ks < r_sk; ++ks)
                                    val += logits[static_cast<std::size_t>(ks) * split_stride + e];
                            }
                            v[i] = val;
                            rmax = fmaxf(rmax, val);
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                            rmax = fmaxf(rmax, retained_prefill::ptxShflBflyF32(rmax, m));
                        float rsum = 0.0f;
#pragma unroll
                        for (int i = 0; i < 16; ++i)
                        {
                            const int e = i * 32 + static_cast<int>(lane);
                            v[i] = (e < n_exp) ? expf(v[i] - rmax) : 0.0f;
                            rsum += v[i];
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                            rsum += retained_prefill::ptxShflBflyF32(rsum, m);
                        const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
#pragma unroll
                        for (int i = 0; i < 16; ++i)
                        {
                            const int e = i * 32 + static_cast<int>(lane);
                            v[i] = (e < n_exp) ? (v[i] * inv_sum) : -2.0f;
                        }
                        float top_sum = 0.0f;
#pragma unroll 1
                        for (int k = 0; k < top_k; ++k)
                        {
                            float bv = -1.0f;
                            int32_t bi = n_exp;
#pragma unroll
                            for (int i = 0; i < 16; ++i)
                            {
                                const int e = i * 32 + static_cast<int>(lane);
                                if (v[i] > bv || (v[i] == bv && e < bi)) { bv = v[i]; bi = e; }
                            }
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                            {
                                const float ov = retained_prefill::ptxShflBflyF32(bv, m);
                                const int32_t oi = static_cast<int32_t>(retained_prefill::ptxShflBfly32(static_cast<uint32_t>(bi), m));
                                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                            }
                            if (lane == 0u)
                            {
                                sh.router.w_top_val[warp][k] = bv;
                                sh.router.w_top_idx[warp][k] = bi;
                            }
                            top_sum += bv;
                            if ((bi & 31) == static_cast<int>(lane))
                            {
                                const int idx_i = bi >> 5;
#pragma unroll
                                for (int i = 0; i < 16; ++i)
                                    if (i == idx_i) v[i] = -2.0f;
                            }
                        }
                        retained_prefill::ptxWarpSync();
                        if (static_cast<int>(lane) < top_k)
                        {
                            const int32_t eid = sh.router.w_top_idx[warp][lane];
                            float w = sh.router.w_top_val[warp][lane];
                            if (inv.norm_topk_prob && top_sum > 0.0f)
                                w /= top_sum;
                            const std::size_t flat_slot = static_cast<std::size_t>(row) * top_k + lane;
                            inv.routing_indices_out[flat_slot] = static_cast<float>(eid);
                            inv.routing_weights_out[flat_slot] = w;
                            const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                            if (is_local)
                                atomicAdd(&expert_counts[eid], 1u);
                            if (inv.record_prefill_demand && inv.runtime_layer != nullptr)
                            {
                                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ULL);
                                if (is_local)
                                    atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[eid]), 1ULL);
                            }
                        }
                        retained_prefill::ptxWarpSync();
                    }
                }
            }
            else
            {
                for (int row = cta_id; row < live_rows; row += num_ctas)
                {
                    float *logits = router_logits + static_cast<std::size_t>(row) * n_exp;
                    float rmax = -INFINITY;
                    for (int e = tid; e < n_exp; e += 256) rmax = fmaxf(rmax, logits[e]);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1) rmax = fmaxf(rmax, retained_prefill::ptxShflBflyF32(rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();
                    float rsum = 0.0f;
                    for (int e = tid; e < n_exp; e += 256) { const float p = expf(logits[e] - max_val); logits[e] = p; rsum += p; }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1) rsum += retained_prefill::ptxShflBflyF32(rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    for (int e = tid; e < n_exp; e += 256) logits[e] *= inv_sum;
                    __syncthreads();
                    for (int k = 0; k < top_k; ++k)
                    {
                        float bv = -1.0f; int32_t bi = n_exp;
                        for (int e = tid; e < n_exp; e += 256)
                        {
                            const float v = logits[e];
                            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = retained_prefill::ptxShflBflyF32(bv, m);
                            const int32_t oi = static_cast<int32_t>(retained_prefill::ptxShflBfly32(static_cast<uint32_t>(bi), m));
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                        __syncthreads();
                        if (tid == 0)
                        {
                            float gv = -1.0f; int32_t gi = n_exp;
                            for (int w = 0; w < 8; ++w)
                                if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                                { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                            sh.router.top_val[k] = gv;
                            sh.router.top_idx[k] = gi;
                            logits[gi] = -2.0f;
                        }
                        __syncthreads();
                    }
                    if (tid < top_k)
                    {
                        const int32_t eid = sh.router.top_idx[tid];
                        float w = sh.router.top_val[tid];
                        if (inv.norm_topk_prob)
                        {
                            float ts = 0.0f;
                            for (int k = 0; k < top_k; ++k) ts += sh.router.top_val[k];
                            if (ts > 0.0f) w /= ts;
                        }
                        const std::size_t flat_slot = static_cast<std::size_t>(row) * top_k + tid;
                        inv.routing_indices_out[flat_slot] = static_cast<float>(eid);
                        inv.routing_weights_out[flat_slot] = w;
                        const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                        if (is_local) atomicAdd(&expert_counts[eid], 1u);
                        if (inv.record_prefill_demand && inv.runtime_layer != nullptr)
                        {
                            atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ULL);
                            if (is_local)
                                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[eid]), 1ULL);
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if (inv.overlay != nullptr && inv.overlay->peer_route_publish != nullptr)
            mapped_overlay::phasePeerRouteBeginEarly(inv.overlay);
        grid_sync();

        // Phase 4c: Optional overlay remote dispatch / ticket publish
        if (inv.overlay != nullptr)
        {
            const std::uint32_t dispatch_st = mapped_overlay::phasePostRouterLedgerAndMeta(inv.overlay, live_rows);
            const bool has_remote = (inv.overlay->mapped_dispatch_lane_count > 0u);
            const bool has_ticket = inv.overlay->ticket_publish.valid();
            if (has_remote)
            {
                if (dispatch_st == 2u)
                    mapped_overlay::phaseMappedDispatchHidden(inv.overlay, live_rows, inv.overlay->mapped_dispatch_lane_count);
                else if (dispatch_st == 0u)
                {
                    grid_sync();
                    mapped_overlay::phaseMappedDispatchHidden(inv.overlay, live_rows, 0u);
                }
            }
            if (has_ticket) mapped_overlay::phaseMappedTicketPublishPayload(inv.overlay, live_rows);
            if (has_remote || has_ticket)
            {
                grid_sync();
                if (has_remote) mapped_overlay::phaseMappedDispatchRelease(inv.overlay);
                if (has_ticket) mapped_overlay::phaseMappedTicketPublishRelease(inv.overlay);
            }
        }

        // Phase 5a-prefix: Active-expert directory + tile offsets (supports BOTH Q8_0 V3 and Floating TC!)
        if (cta_id == 0)
        {
            const int tid = retained_prefill::localTid();
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sptr(13));
            auto *active_experts = reinterpret_cast<std::int32_t *>(sptr(14));
            auto *counters       = reinterpret_cast<std::uint32_t *>(sptr(15));
            auto *gu_tile_off    = counters + 8u;
            auto *dn_tile_off    = gu_tile_off + (inv.num_experts + 1);
            if (tid == 0)
            {
                const auto *rt_exp = s_bank ? s_bank->experts : nullptr;
                const std::uint32_t gu_tn64 = static_cast<std::uint32_t>((inv.routed_intermediate + 63) / 64);
                const std::uint32_t dn_tn64 = static_cast<std::uint32_t>((inv.hidden + 63) / 64);
                const std::uint32_t dn_tn128 = static_cast<std::uint32_t>((inv.hidden + 127) / 128);
                const std::uint32_t dn_grp_q8 = (live_rows >= 32) ? ((dn_tn128 % 5u == 0u) ? 5u : 4u) : 1u;
                std::uint32_t run_rows = 0u, run_act = 0u, run_gu = 0u, run_dn = 0u;
                for (int e = 0; e < inv.num_experts; ++e)
                {
                    const std::uint32_t cnt = expert_counts[e];
                    expert_offsets[e] = run_rows;
                    run_rows += cnt;
                    expert_counts[e] = 0u;
                    if (cnt > 0u)
                    {
                        const bool e_flt = rt_exp
                            ? deviceMoEWeightFormatIsFloating(rt_exp[e].weight_format)
                            : deviceMoEWeightFormatIsFloating(inv.direct_floating_format);
                        const std::uint32_t gu_w = e_flt
                            ? (((cnt + 31u) / 32u) * gu_tn64)
                            : (((cnt + 63u) / 64u) * gu_tn64);
                        const std::uint32_t dn_w = e_flt
                            ? (((cnt + 31u) / 32u) * dn_tn64)
                            : ((((cnt + 63u) / 64u) * dn_tn128 + dn_grp_q8 - 1u) / dn_grp_q8);
                        active_experts[run_act] = e;
                        gu_tile_off[run_act] = run_gu;
                        dn_tile_off[run_act] = run_dn;
                        run_gu += gu_w;
                        run_dn += dn_w;
                        ++run_act;
                    }
                }
                expert_offsets[inv.num_experts] = run_rows;
                gu_tile_off[run_act] = run_gu;
                dn_tile_off[run_act] = run_dn;
                counters[0] = run_act;
                counters[1] = 0u;
                counters[2] = 0u;
                counters[3] = run_act;
                counters[4] = 0u;
                counters[5] = 0u;
            }
        }
        grid_sync();

        // Phase 5a-scatter: Zero-copy packed_src (both Q8_0 V3 and Floating TC gather directly from ffn_in / sptr(7..8)!)
        {
            const int tid = retained_prefill::localTid();
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sptr(13));
            auto *packed_src     = reinterpret_cast<std::int32_t *>(sptr(16));
            const std::uint8_t *local_mask = s_bank ? s_bank->local_compute_mask : inv.direct_local_mask;
            const int total_pairs = live_rows * inv.top_k;
            const int total_threads = num_ctas * 256;
            for (int p = cta_id * 256 + tid; p < total_pairs; p += total_threads)
            {
                const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                if (local_mask == nullptr || local_mask[eid] != 0u)
                {
                    const int row = p / inv.top_k;
                    const int slot = p - row * inv.top_k;
                    const std::uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                    packed_src[pos] = (row << 8) | slot;
                }
            }
        }

        // Phase 5b: Shared Expert (Gate + Up + SwiGLU + Down) — strictly before Phase 6 so sptr(20..21) are 100% free!
        if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
        {
            grid_sync();
            auto *sh_gate_buf = reinterpret_cast<float *>(sptr(20));
            auto *sh_up_buf   = reinterpret_cast<float *>(sptr(21));
            const int Fs = inv.shared_intermediate;

            auto run_sh_proj = [&](const PrefillMatrixOperand &op, float *dst) {
                if (retained_prefill::isFloatingWeightEncoding(op.encoding))
                {
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, ffn_in, op.floating_weights, op.encoding,
                        dst, nullptr, nullptr, nullptr,
                        live_rows, Fs, inv.hidden, Fs, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::persistentImmaGemmTileLoop<19>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)), nullptr,
                        op.quantised, live_rows, cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{dst, Fs});
                }
            };
            run_sh_proj(inv.shared_gate, sh_gate_buf);
            run_sh_proj(inv.shared_up,   sh_up_buf);
            grid_sync();

            float *const shared_dst =
                (inv.overlay != nullptr &&
                 inv.overlay->direct_peer_shared_down != 0u &&
                 inv.overlay->peer_route_publish != nullptr &&
                 inv.overlay->epoch_slot != nullptr &&
                 *inv.overlay->epoch_slot != 0u &&
                 inv.overlay->peer_route_publish->lane.shared_payload != nullptr)
                    ? inv.overlay->peer_route_publish->lane.shared_payload
                    : inv.shared_output;

            if (retained_prefill::isFloatingWeightEncoding(inv.shared_down.encoding))
            {
                retained_prefill::phasePrefillSwiGLUFloat(
                    sh_gate_buf, sh_up_buf, sh_gate_buf,
                    static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs), cta_id, num_ctas);
                grid_sync();
                (void)retained_prefill::runPrefillFloatGemm(
                    sh.moe.raw, sh_gate_buf, inv.shared_down.floating_weights, inv.shared_down.encoding,
                    shared_dst, nullptr, nullptr, nullptr,
                    live_rows, inv.hidden, Fs, inv.hidden, 0, 1, cta_id, num_ctas);
            }
            else
            {
                // Quantize Shared SwiGLU into sptr(23) (safe even when routed_has_floating!)
                const std::size_t max_sw_elems = max(
                    static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs),
                    static_cast<std::size_t>(live_rows) * inv.top_k * static_cast<std::size_t>(inv.routed_intermediate));
                int8_t *q8_c = inv.routed_has_floating
                    ? reinterpret_cast<int8_t *>(sptr(23))
                    : reinterpret_cast<int8_t *>(sptr(22));
                float *q8_s = inv.routed_has_floating
                    ? reinterpret_cast<float *>(sptr(23) + ((max_sw_elems + 63u) & ~std::size_t{63}))
                    : reinterpret_cast<float *>(sptr(23));
                detail::phaseSwiGLUQ8(sh_gate_buf, sh_up_buf, q8_c, q8_s, nullptr, live_rows, Fs, cta_id, num_ctas);
                grid_sync();
                retained_prefill::persistentImmaGemmTileLoop<19>(
                    sh.imma, q8_c, q8_s, nullptr, inv.shared_down.quantised, live_rows, cta_id, num_ctas,
                    retained_prefill::DirectStoreEpilogue{shared_dst, inv.hidden});
            }
        }
        grid_sync();

        // Phase 6: Dynamic work-stealing Routed Gate + Up (thread-0 setup -> 0 LICM regs -> 2 CTAs/SM 0B spills!)
        {
            for (;;)
            {
                if (retained_prefill::localTid() == 0)
                {
                    auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                    const int num_active = static_cast<int>(counters[0]);
                    auto *gu_tile_off = counters + 8u;
                    const std::uint32_t total_gu_tiles = (num_active > 0) ? gu_tile_off[num_active] : 0u;
                    int mode = 0;
                    if (total_gu_tiles > 0u)
                    {
                        const std::uint32_t flat_tile = atomicAdd(&counters[1], 1u);
                        if (flat_tile < total_gu_tiles)
                        {
                            const int ae = find_active_expert(gu_tile_off, num_active, flat_tile);
                            const int local_tile = static_cast<int>(flat_tile - gu_tile_off[ae]);
                            const int32_t eid = reinterpret_cast<const std::int32_t *>(sptr(14))[ae];
                            const auto *e_off = reinterpret_cast<const std::uint32_t *>(sptr(13));
                            const std::uint32_t start_row = e_off[eid];
                            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                            const auto *pk_src = reinterpret_cast<const std::int32_t *>(sptr(16)) + start_row;
                            const auto *rt_exp = s_bank ? s_bank->experts : nullptr;
                            const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                            if (deviceMoEWeightFormatIsFloating(e_fmt))
                            {
                                sh.moe.loop_state[0] = static_cast<int>(start_row);
                                sh.moe.loop_state[1] = cnt;
                                sh.moe.loop_state[2] = eid;
                                sh.moe.loop_state[3] = local_tile;
                                mode = 1;
                            }
                            else
                            {
                                const int Fr = inv.routed_intermediate;
                                const int blocks_fr = Fr >> 5;
                                const std::size_t max_sw_elems = max(
                                    static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.shared_intermediate),
                                    static_cast<std::size_t>(live_rows) * inv.top_k * static_cast<std::size_t>(Fr));
                                int8_t *q8_sw_c = inv.routed_has_floating
                                    ? reinterpret_cast<int8_t *>(sptr(23))
                                    : reinterpret_cast<int8_t *>(sptr(22));
                                float *q8_sw_s = inv.routed_has_floating
                                    ? reinterpret_cast<float *>(sptr(23) + ((max_sw_elems + 63u) & ~std::size_t{63}))
                                    : reinterpret_cast<float *>(sptr(23));
                                const auto &g_desc = rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid];
                                const auto &u_desc = rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid];
                                auto &a = sh.moe.args;
                                a.A_codes = reinterpret_cast<const int8_t *>(sptr(7));
                                a.A_scales = reinterpret_cast<const float *>(sptr(8));
                                a.A_sub_sums = nullptr;
                                a.setWeight(g_desc);
                                a.setWeight2(u_desc);
                                a.M = cnt;
                                a.tile_start = local_tile;
                                a.tile_stride = 1;
                                a.tile_end = local_tile + 1;
                                a.ep_q8_codes = q8_sw_c + static_cast<std::size_t>(start_row) * Fr;
                                a.ep_ptr0 = q8_sw_s + static_cast<std::size_t>(start_row) * blocks_fr;
                                a.ep_q8_sums = nullptr;
                                a.ep_idx = pk_src;
                                a.ep_i0 = Fr;
                                a.ep_i1 = blocks_fr;
                                mode = (cnt <= 32) ? 2 : 3;
                            }
                        }
                    }
                    s_ctx[5] = mode;
                }
                __syncthreads();
                const int mode = s_ctx[5];
                if (mode == 0)
                    break;
                if (mode == 1)
                {
                    const std::uint32_t start_row = static_cast<std::uint32_t>(sh.moe.loop_state[0]);
                    const int cnt = sh.moe.loop_state[1];
                    const int32_t eid = sh.moe.loop_state[2];
                    const int local_tile = sh.moe.loop_state[3];
                    const int Fr = inv.routed_intermediate;
                    const auto *rt_exp = s_bank ? s_bank->experts : nullptr;
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    const auto enc = retained_prefill::moeWeightFormatToEncoding(e_fmt);
                    const auto &fg = rt_exp ? rt_exp[eid].floating_gate : inv.direct_floating_gate_descs[eid];
                    const auto &fu = rt_exp ? rt_exp[eid].floating_up   : inv.direct_floating_up_descs[eid];
                    const auto *pk_src = reinterpret_cast<const std::int32_t *>(sptr(16)) + start_row;
                    auto *g_dst = reinterpret_cast<float *>(sptr(20)) + static_cast<std::size_t>(start_row) * Fr;
                    auto *u_dst = reinterpret_cast<float *>(sptr(21)) + static_cast<std::size_t>(start_row) * Fr;
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, ffn_in, fg.data, enc, g_dst, nullptr, nullptr, pk_src,
                        cnt, Fr, inv.hidden, Fr, 0, 1, 0, 1,
                        retained_prefill::FloatGemmEpilogue::DirectStore, true, local_tile, local_tile + 1);
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, ffn_in, fu.data, enc, u_dst, nullptr, nullptr, pk_src,
                        cnt, Fr, inv.hidden, Fr, 0, 1, 0, 1,
                        retained_prefill::FloatGemmEpilogue::DirectStore, true, local_tile, local_tile + 1);
                }
                else if (mode == 2)
                {
                    retained_prefill::persistentRoutedGateUpLargeQuantBN64<19, false>(sh.moe, false);
                }
                else
                {
                    retained_prefill::persistentRoutedGateUpLargeQuantV3<19, false>(sh.moe, false);
                }
                __syncthreads();
            }
        }
        grid_sync();

        // Phase 7: Floating-only Routed SwiGLU -> FP32 sptr(22) (disjoint from route_partials!)
        if (inv.routed_has_floating)
        {
            const std::uint32_t total_scattered = reinterpret_cast<const std::uint32_t *>(sptr(13))[inv.num_experts];
            if (total_scattered > 0u)
            {
                retained_prefill::phasePrefillSwiGLUFloat(
                    reinterpret_cast<const float *>(sptr(20)),
                    reinterpret_cast<const float *>(sptr(21)),
                    reinterpret_cast<float *>(sptr(22)),
                    static_cast<std::size_t>(total_scattered) * static_cast<std::size_t>(inv.routed_intermediate),
                    cta_id, num_ctas);
            }
            grid_sync();
        }

        // Phase 8: Dynamic work-stealing Routed Down (thread-0 setup -> 0 LICM regs -> 2 CTAs/SM 0B spills!)
        {
            for (;;)
            {
                if (retained_prefill::localTid() == 0)
                {
                    auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
                    const int num_active = static_cast<int>(counters[0]);
                    auto *dn_tile_off = counters + 8u + (inv.num_experts + 1);
                    const std::uint32_t total_dn_tiles = (num_active > 0) ? dn_tile_off[num_active] : 0u;
                    int mode = 0;
                    if (total_dn_tiles > 0u)
                    {
                        const std::uint32_t flat_tile = atomicAdd(&counters[2], 1u);
                        if (flat_tile < total_dn_tiles)
                        {
                            const int ae = find_active_expert(dn_tile_off, num_active, flat_tile);
                            const int32_t eid = reinterpret_cast<const std::int32_t *>(sptr(14))[ae];
                            const auto *e_off = reinterpret_cast<const std::uint32_t *>(sptr(13));
                            const std::uint32_t start_row = e_off[eid];
                            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
                            const auto *pk_src = reinterpret_cast<const std::int32_t *>(sptr(16)) + start_row;
                            const auto *rt_exp = s_bank ? s_bank->experts : nullptr;
                            const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                            if (deviceMoEWeightFormatIsFloating(e_fmt))
                            {
                                sh.moe.loop_state[0] = static_cast<int>(start_row);
                                sh.moe.loop_state[1] = cnt;
                                sh.moe.loop_state[2] = eid;
                                sh.moe.loop_state[3] = static_cast<int>(flat_tile - dn_tile_off[ae]);
                                mode = 1;
                            }
                            else
                            {
                                const int Fr = inv.routed_intermediate;
                                const int blocks_fr = Fr >> 5;
                                const int dn_tn128 = (inv.hidden + 127) / 128;
                                const int dn_grp_q8 = (live_rows >= 32) ? ((dn_tn128 % 5 == 0) ? 5 : 4) : 1;
                                const int local_tile_start = static_cast<int>(flat_tile - dn_tile_off[ae]) * dn_grp_q8;
                                const std::size_t max_sw_elems = max(
                                    static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.shared_intermediate),
                                    static_cast<std::size_t>(live_rows) * inv.top_k * static_cast<std::size_t>(Fr));
                                const int8_t *q8_sw_c = inv.routed_has_floating
                                    ? reinterpret_cast<const int8_t *>(sptr(23))
                                    : reinterpret_cast<const int8_t *>(sptr(22));
                                const float *q8_sw_s = inv.routed_has_floating
                                    ? reinterpret_cast<const float *>(sptr(23) + ((max_sw_elems + 63u) & ~std::size_t{63}))
                                    : reinterpret_cast<const float *>(sptr(23));
                                float *pw_ptr = (inv.overlay != nullptr && inv.overlay->preweight_route_slots != 0u)
                                    ? const_cast<float *>(inv.routing_weights_out) : nullptr;
                                const auto &d_desc = rt_exp ? rt_exp[eid].down : inv.direct_down_descs[eid];
                                auto &a = sh.moe.args;
                                a.A_codes = q8_sw_c + static_cast<std::size_t>(start_row) * Fr;
                                a.A_scales = q8_sw_s + static_cast<std::size_t>(start_row) * blocks_fr;
                                a.A_sub_sums = nullptr;
                                a.setWeight(d_desc);
                                a.M = cnt;
                                a.tile_start = local_tile_start;
                                a.tile_stride = 1;
                                a.tile_end = local_tile_start + dn_grp_q8;
                                a.ep_ptr0 = inv.route_partials;
                                a.ep_ptr1 = pw_ptr;
                                a.ep_idx = pk_src;
                                a.ep_i0 = inv.top_k;
                                a.ep_i1 = inv.hidden;
                                mode = 2;
                            }
                        }
                    }
                    s_ctx[5] = mode;
                }
                __syncthreads();
                const int mode = s_ctx[5];
                if (mode == 0)
                    break;
                if (mode == 1)
                {
                    const std::uint32_t start_row = static_cast<std::uint32_t>(sh.moe.loop_state[0]);
                    const int cnt = sh.moe.loop_state[1];
                    const int32_t eid = sh.moe.loop_state[2];
                    const int local_tile = sh.moe.loop_state[3];
                    const int Fr = inv.routed_intermediate;
                    const auto *rt_exp = s_bank ? s_bank->experts : nullptr;
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    const auto enc = retained_prefill::moeWeightFormatToEncoding(e_fmt);
                    const auto &fd = rt_exp ? rt_exp[eid].floating_down : inv.direct_floating_down_descs[eid];
                    const auto *pk_src = reinterpret_cast<const std::int32_t *>(sptr(16)) + start_row;
                    const auto *sw_f32 = reinterpret_cast<const float *>(sptr(22)) + static_cast<std::size_t>(start_row) * Fr;
                    float *pw_ptr = (inv.overlay != nullptr && inv.overlay->preweight_route_slots != 0u)
                        ? const_cast<float *>(inv.routing_weights_out) : nullptr;
                    (void)retained_prefill::runPrefillFloatGemm(
                        sh.moe.raw, sw_f32, fd.data, enc, inv.route_partials, pw_ptr, nullptr, pk_src,
                        cnt, inv.hidden, Fr, inv.hidden, inv.top_k, 1, 0, 1,
                        retained_prefill::FloatGemmEpilogue::RoutedDownScatter, false, local_tile, local_tile + 1);
                }
                else
                {
                    retained_prefill::persistentRoutedDownLargeQuant<19, retained_prefill::PrefillEpilogueKind::RoutedDownScatter>(sh.moe);
                }
                __syncthreads();
            }
        }
        grid_sync();

        // Phase 9: Deterministic RouteFold + SharedGateAdd (or TieredOverlay publish)
        if (inv.overlay != nullptr)
        {
            if (inv.overlay->skip_nonlocal_zero == 0u)
                mapped_overlay::phasePublishRouteSlotsAndPeerBegin(inv.overlay, live_rows);
            if (inv.overlay->peer_route_publish != nullptr)
            {
                if (inv.overlay->skip_nonlocal_zero == 0u) grid_sync();
                mapped_overlay::phasePeerRoutePublishPayload(inv.overlay);
                grid_sync();
                mapped_overlay::phasePeerRoutePublishFinish(inv.overlay);
            }
        }
        else
        {
            const int tid = retained_prefill::localTid();
            auto *sh_gate_fac = reinterpret_cast<float *>(sptr(10));
            const std::uint8_t *local_mask = s_bank ? s_bank->local_compute_mask : inv.direct_local_mask;
            const int hidden4 = inv.hidden >> 2;
            const int total_v4 = live_rows * hidden4;
            const int total_threads = num_ctas * 256;
            const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
#pragma unroll 1
            for (int vidx = cta_id * 256 + tid; vidx < total_v4; vidx += total_threads)
            {
                const int row = vidx / hidden4;
                const int col4 = vidx - row * hidden4;
                const int col = col4 << 2;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                const std::size_t r_slot_base = static_cast<std::size_t>(row) * inv.top_k;
#pragma unroll 1
                for (int slot = 0; slot < inv.top_k; ++slot)
                {
                    if (local_mask != nullptr)
                    {
                        const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r_slot_base + slot]);
                        if (local_mask[eid] == 0u)
                            continue;
                    }
                    const float w = inv.routing_weights_out[r_slot_base + slot];
                    const float *pp = inv.route_partials + (r_slot_base + slot) * inv.hidden + col;
                    float p0, p1, p2, p3;
                    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                        : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3) : "l"(pp));
                    s0 = __fadd_rn(s0, __fmul_rn(w, p0));
                    s1 = __fadd_rn(s1, __fmul_rn(w, p1));
                    s2 = __fadd_rn(s2, __fmul_rn(w, p2));
                    s3 = __fadd_rn(s3, __fmul_rn(w, p3));
                }
                const std::size_t out_off = static_cast<std::size_t>(row) * inv.hidden + col;
                if (inv.routed_out != nullptr)
                {
                    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                        :: "l"(inv.routed_out + out_off), "f"(s0), "f"(s1), "f"(s2), "f"(s3));
                }
                if (has_shared)
                {
                    const float sg = sh_gate_fac[row];
                    const float4 shv = *reinterpret_cast<const float4 *>(inv.shared_output + out_off);
                    s0 = __fadd_rn(s0, __fmul_rn(sg, shv.x));
                    s1 = __fadd_rn(s1, __fmul_rn(sg, shv.y));
                    s2 = __fadd_rn(s2, __fmul_rn(sg, shv.z));
                    s3 = __fadd_rn(s3, __fmul_rn(sg, shv.w));
                }
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                    :: "l"(inv.combined_out + out_off), "f"(s0), "f"(s1), "f"(s2), "f"(s3));
            }
        }
    }
} // namespace

namespace detail
{
    const void *lookupPrefillHCFFNShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaRetainedPrefillHCFFNFloatKernel);
    }
} // namespace detail
} // namespace llaminar2::cuda::retained_prefill_hc_ffn
