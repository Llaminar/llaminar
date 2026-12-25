/**
 * @file CUDAMappedGroupedVerifierHCFFNShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA M = 1..16 TieredOverlay Continuation
 *        Grouped Verifier HC+MoE FFN shard for arbitrary {BF16, FP16, FP32, Q8_0} mixes
 *        (e.g., UD-Q8_K_XL blk.0..40 and pure BF16 on 2xCUDA+2xCPU / 1xCUDA+NxCPU).
 *
 * Preserves full TieredOverlay Region-1 protocol fidelity:
 *   - Request-pinned RCU placement bank resolution (`resolveMappedPlacementBank`).
 *   - Empty-bucket (`live_rows == 0`) deadlock-free protocol path (runtime ledger,
 *     multi-lane remote dispatch, colocated CPU ticket publish, peer sparse lane begin/finish).
 *   - Phase 1: Roofline HC Prefix (Float or Q8_0 hc_down/hc_inj/hc_up + ResidualRead + Q8).
 *   - Phase 2: Wide FP16/BF16/FP32 Router + Exact Deterministic Softmax + Top-K + Local Compaction.
 *   - Phase 2b: Runtime Route Ledger + Multi-Lane DispatchPackBatch + Colocated CPU Ticket Publish.
 *   - Phase 3a: Shared Expert (Float or Q8_0 -> shared_output).
 *   - Phase 3b: Local Routed Gate/Up/SwiGLU/Down -> DenseOriginalRouteSlots `route_partials`
 *     (roofline Q8_0 dual Gate+Up + 128-col coalesced fused-Preweighted Down on UD-Q8_K_XL blk.0..39;
 *      0-ULP streaming uint4 BF16/FP16/FP32 Gate+Up+SwiGLU + fused-Preweighted RoutedDownScatter
 *      on UD-Q8_K_XL blk.40 and pure BF16; non-local slots strictly zeroed).
 *   - Phase 3c: Optional inline non-root peer sparse publish (`has_node_local_publish`).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
namespace
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaMappedGroupedVerifierHCFFNFloatKernel(
        const __grid_constant__ MappedGroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows < 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::gv::VerifierHCFFNShared sh;
        __shared__ detail::MappedBankCache mapped_bank_sh;

        if (threadIdx.x == 0u)
        {
            const DeviceMoEPlacementBank *b = detail::resolveMappedPlacementBank(inv.runtime_layer);
            mapped_bank_sh.bank = b;
            mapped_bank_sh.rt_exp = b ? b->experts : nullptr;
            mapped_bank_sh.local_mask = b ? b->local_compute_mask : inv.direct_local_mask;
            mapped_bank_sh.phase_flags = 0u;
            sh.loop_meta[7] = live_rows;
        }
        __syncthreads();

        // Empty-bucket protocol path: keep remote followers and peer sparse lanes deadlock-free
        // without launching any HC/Router/Shared/Routed compute work.
        if (live_rows == 0)
        {
            detail::invokePublishRuntimeLedger(&sh.proj, inv, mapped_bank_sh, 0);
            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                if (inv.dispatch_has_begin_original)
                {
                    protocol::phaseMappedDispatchBeginOriginal(
                        inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                    cooperative_groups::this_grid().sync();
                }
                protocol::phaseMappedDispatchAcquireStage0(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                protocol::phaseMappedDispatchMetadata(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                cooperative_groups::this_grid().sync();
                if (static_cast<int>(blockIdx.x) == 0)
                    protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, inv.dispatch_lane_count);
            }
            if (inv.ticket_publish != nullptr && static_cast<int>(blockIdx.x) == 0)
            {
                protocol::phaseMappedTicketPublishSingleCta(inv.ticket_publish, 0);
            }
            if (inv.has_node_local_publish)
            {
                auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
                if (static_cast<int>(blockIdx.x) == 0)
                    protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                cooperative_groups::this_grid().sync();
                if (static_cast<int>(blockIdx.x) == 0)
                    protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
            }
            return;
        }

        // Zero expert_counts[0..E-1] & counters[0..7]
        {
            const int cta_id = static_cast<int>(blockIdx.x);
            const int num_ctas = static_cast<int>(gridDim.x);
            const unsigned tid = threadIdx.x;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
            auto *counters      = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            for (int e = cta_id * 256 + static_cast<int>(tid); e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid < 8u)
                counters[tid] = 0;
        }

        // ---------------------------------------------------------------------
        // Phase 1: Roofline HC Prefix (Float OR Q8_0 hc_down / hc_inj / hc_up)
        // ---------------------------------------------------------------------
        {
            const int cta_id = static_cast<int>(blockIdx.x);
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const int lr1 = detail::gv::readLmFresh(sh.loop_meta, 7);
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            const bool hc_down_float = inv.hc_down.isFloating();
            const bool hc_up_float   = retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding);

            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, lr1, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales,
                hc_down_float ? nullptr : &inv.hc_down.weights,
                cta_id, num_ctas);
            cooperative_groups::this_grid().sync();

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                retained_prefill::isFloatingWeightEncoding(inv.hc_injection.encoding);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);

            const unsigned hd_kb = hc_down_float ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) /
                                       static_cast<unsigned>(inv.low_rank);
            const bool use_allwarp_hd = (!hc_down_float) &&
                (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1) && (num_ctas >= 1);

            if (hc_down_float)
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.hc_normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                    lr1, inv.low_rank, cta_id, num_ctas, sh.norm_256);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.hc_normalized_out, inv.hc_injection, inv.hc_injection_out,
                        lr1, cta_id, num_ctas, sh.norm_256);
                }
                else if (has_quant_inj && cta_id == 0)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        inv.hc_injection_quant, lr1, norm_codes, norm_scales, sh.proj);
                }
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownAndInj<false>(
                    inv.hc_down, lr1, inv.hidden, inv.low_rank,
                    hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                    has_float_inj, has_quant_inj, inv.hc_normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.hc_injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas);
            }
            else
            {
                const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < down_tiles4; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierHCDownQ8SubWarp4Col(
                        inv.hc_down, tile << 2, lr1, norm_codes, norm_scales, sh.proj);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.hc_normalized_out, inv.hc_injection, inv.hc_injection_out,
                        lr1, cta_id, num_ctas, sh.norm_256);
                }
                else if (has_quant_inj && cta_id == 0)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        inv.hc_injection_quant, lr1, norm_codes, norm_scales, sh.proj);
                }
            }
            cooperative_groups::this_grid().sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            float *act_down = inv.hc_activated_down_out ? inv.hc_activated_down_out : inv.hc_down.output;

            if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    lr1, inv.low_rank, hd_kb, hd_slots0, inv.hc_read_logits_out,
                    hd_slots1, inv.route_partials, inv.hc_down.output, act_down,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (hc_up_float)
            {
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    lr1, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    lr1, inv.low_rank, inv.hc_down.output, act_down,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            cooperative_groups::this_grid().sync();

            if (hc_up_float)
            {
                grouped_verifier::runVerifierFloatOperand(
                    act_down, inv.hc_up_float, inv.hc_read_logits_out,
                    lr1, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, lr1,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_read_logits_out, sh.proj, cta_id, num_ctas);
            }
            cooperative_groups::this_grid().sync();

            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, lr1, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                false, nullptr, 1e-6f, false, nullptr,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                nullptr, nullptr, cta_id, num_ctas, nullptr);
            cooperative_groups::this_grid().sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2: Router Projection -> Exact Softmax + Top-K + Local Compaction
        // ---------------------------------------------------------------------
        {
            const int cta_id = static_cast<int>(blockIdx.x);
            const int num_ctas = static_cast<int>(gridDim.x);
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const int live_rows = detail::gv::readLmFresh(sh.loop_meta, 7);
            auto *router_logits  = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
            auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
            auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            auto *packed_src     = counters + 8;

            grouped_verifier::runVerifierFloatOperand(
                inv.hc_mixed_out, inv.router_weights_alt, router_logits,
                live_rows, cta_id, num_ctas, sh.norm_256);
            cooperative_groups::this_grid().sync();

            const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
            if (inv.num_experts <= 512)
            {
                for (int r = cta_id; r < live_rows; r += num_ctas)
                {
                    const float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                    const int e0 = static_cast<int>(tid);
                    const int e1 = e0 + 256;
                    float v0 = (e0 < inv.num_experts) ? logits[e0] : -INFINITY;
                    float v1 = (e1 < inv.num_experts) ? logits[e1] : -INFINITY;
                    float rmax = fmaxf(v0, v1);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();

                    v0 = (e0 < inv.num_experts) ? expf(v0 - max_val) : 0.0f;
                    v1 = (e1 < inv.num_experts) ? expf(v1 - max_val) : 0.0f;
                    float rsum = v0 + v1;
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    sh.router.probs[e0] = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
                    sh.router.probs[e1] = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;
                    __syncthreads();

                    if (warp == 0u)
                    {
#pragma unroll 1
                        for (int k = 0; k < inv.top_k; ++k)
                        {
                            float bv = -2.0f;
                            std::int32_t bi = 0;
#pragma unroll 1
                            for (int i = 0; i < 16; ++i)
                            {
                                const std::int32_t ei = static_cast<std::int32_t>(lane) + i * 32;
                                const float pv = sh.router.probs[ei];
                                if (pv > bv || (pv == bv && ei < bi)) { bv = pv; bi = ei; }
                            }
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                            {
                                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                            }
                            if (lane == 0u)
                            {
                                sh.router.top_val[k] = bv;
                                sh.router.top_idx[k] = bi;
                                sh.router.probs[bi] = -2.0f;
                            }
                            __syncwarp();
                        }
                    }
                    __syncthreads();

                    if (static_cast<int>(tid) < inv.top_k)
                    {
                        const std::int32_t eid = sh.router.top_idx[tid];
                        float w = sh.router.top_val[tid];
                        if (inv.norm_topk_prob)
                        {
                            float ts = 0.0f;
                            for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                            if (ts > 0.0f) w /= ts;
                        }
                        const std::size_t sidx = static_cast<std::size_t>(r) * inv.top_k + tid;
                        inv.routing_indices_out[sidx] = static_cast<float>(eid);
                        inv.routing_weights_out[sidx] = w;
                        if (live_rows > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                            atomicAdd(&expert_counts[eid], 1u);
                    }
                    __syncthreads();
                    if (live_rows == 1 && tid == 0u)
                    {
                        int n_active = 0;
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            const std::int32_t eid = sh.router.top_idx[slot];
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                active_experts[n_active] = eid;
                                expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                expert_counts[eid] = 1u;
                                packed_src[n_active] = slot;
                                ++n_active;
                            }
                        }
                        expert_offsets[inv.num_experts] = static_cast<std::uint32_t>(n_active);
                        counters[0] = n_active;
                    }
                }
            }
            else
            {
                for (int r = cta_id; r < live_rows; r += num_ctas)
                {
                    float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                    float rmax = -INFINITY;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        rmax = fmaxf(rmax, logits[e]);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();

                    float rsum = 0.0f;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    {
                        const float p = expf(logits[e] - max_val);
                        logits[e] = p;
                        rsum += p;
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        logits[e] *= inv_sum;
                    __syncthreads();

                    for (int k = 0; k < inv.top_k; ++k)
                    {
                        float bv = -1.0f;
                        std::int32_t bi = inv.num_experts;
                        for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        {
                            const float v = logits[e];
                            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                        __syncthreads();
                        if (tid == 0u)
                        {
                            float gv = -1.0f; std::int32_t gi = inv.num_experts;
                            for (int w = 0; w < 8; ++w)
                            {
                                if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                                { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                            }
                            sh.router.top_val[k] = gv;
                            sh.router.top_idx[k] = gi;
                            logits[gi] = -2.0f;
                        }
                        __syncthreads();
                    }

                    if (static_cast<int>(tid) < inv.top_k)
                    {
                        const std::int32_t eid = sh.router.top_idx[tid];
                        float w = sh.router.top_val[tid];
                        if (inv.norm_topk_prob)
                        {
                            float ts = 0.0f;
                            for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                            if (ts > 0.0f) w /= ts;
                        }
                        const std::size_t sidx = static_cast<std::size_t>(r) * inv.top_k + tid;
                        inv.routing_indices_out[sidx] = static_cast<float>(eid);
                        inv.routing_weights_out[sidx] = w;
                        if (live_rows > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                            atomicAdd(&expert_counts[eid], 1u);
                    }
                    __syncthreads();
                    if (live_rows == 1 && tid == 0u)
                    {
                        int n_active = 0;
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            const std::int32_t eid = sh.router.top_idx[slot];
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                active_experts[n_active] = eid;
                                expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                expert_counts[eid] = 1u;
                                packed_src[n_active] = slot;
                                ++n_active;
                            }
                        }
                        expert_offsets[inv.num_experts] = static_cast<std::uint32_t>(n_active);
                        counters[0] = n_active;
                    }
                }
            }
            cooperative_groups::this_grid().sync();

            if (live_rows > 1 && cta_id == 0)
            {
                if (inv.num_experts <= 512)
                {
                    const int E = inv.num_experts;
                    uint32_t c0 = (static_cast<int>(tid) < E) ? expert_counts[tid] : 0u;
                    uint32_t c1 = (static_cast<int>(tid + 256u) < E) ? expert_counts[tid + 256u] : 0u;
                    uint32_t a0 = (c0 > 0u) ? 1u : 0u;
                    uint32_t a1 = (c1 > 0u) ? 1u : 0u;
                    uint32_t sc0 = c0, sc1 = c1, sa0 = a0, sa1 = a1;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1)
                    {
                        const uint32_t vc0 = __shfl_up_sync(0xffffffffu, sc0, off);
                        const uint32_t vc1 = __shfl_up_sync(0xffffffffu, sc1, off);
                        const uint32_t va0 = __shfl_up_sync(0xffffffffu, sa0, off);
                        const uint32_t va1 = __shfl_up_sync(0xffffffffu, sa1, off);
                        if (lane >= static_cast<unsigned>(off))
                        {
                            sc0 += vc0; sc1 += vc1;
                            sa0 += va0; sa1 += va1;
                        }
                    }
                    if (lane == 31u)
                    {
                        sh.router.warp_cnt_sum[warp]      = sc0;
                        sh.router.warp_cnt_sum[warp + 8u] = sc1;
                        sh.router.warp_act_sum[warp]      = sa0;
                        sh.router.warp_act_sum[warp + 8u] = sa1;
                    }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        uint32_t rc = 0u, ra = 0u;
                        for (int w = 0; w < 16; ++w)
                        {
                            const uint32_t vc = sh.router.warp_cnt_sum[w];
                            const uint32_t va = sh.router.warp_act_sum[w];
                            sh.router.warp_cnt_sum[w] = rc;
                            sh.router.warp_act_sum[w] = ra;
                            rc += vc;
                            ra += va;
                        }
                        expert_offsets[E] = rc;
                        counters[0] = static_cast<std::int32_t>(ra);
                    }
                    __syncthreads();
                    if (static_cast<int>(tid) < E)
                    {
                        expert_offsets[tid] = sh.router.warp_cnt_sum[warp] + (sc0 - c0);
                        if (c0 > 0u) active_experts[sh.router.warp_act_sum[warp] + (sa0 - a0)] = static_cast<std::int32_t>(tid);
                        expert_counts[tid] = 0u;
                    }
                    if (static_cast<int>(tid + 256u) < E)
                    {
                        expert_offsets[tid + 256u] = sh.router.warp_cnt_sum[warp + 8u] + (sc1 - c1);
                        if (c1 > 0u) active_experts[sh.router.warp_act_sum[warp + 8u] + (sa1 - a1)] = static_cast<std::int32_t>(tid + 256u);
                        expert_counts[tid + 256u] = 0u;
                    }
                    __syncthreads();
                    const int total_pairs = live_rows * inv.top_k;
                    for (int p = static_cast<int>(tid); p < total_pairs; p += 256)
                    {
                        const int r = p / inv.top_k;
                        const int slot = p - r * inv.top_k;
                        const std::int32_t eid = static_cast<std::int32_t>(inv.routing_indices_out[p]);
                        if (local_mask == nullptr || local_mask[eid] != 0u)
                        {
                            const uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                            packed_src[pos] = (r << 8) | slot;
                        }
                    }
                }
                else if (tid == 0u)
                {
                    std::uint32_t running = 0u;
                    int n_active = 0;
                    for (int e = 0; e < inv.num_experts; ++e)
                    {
                        expert_offsets[e] = running;
                        const std::uint32_t cnt = expert_counts[e];
                        if (cnt > 0u)
                        {
                            active_experts[n_active++] = e;
                            running += cnt;
                        }
                        expert_counts[e] = 0u;
                    }
                    expert_offsets[inv.num_experts] = running;
                    counters[0] = n_active;
                    for (int r = 0; r < live_rows; ++r)
                    {
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            const std::int32_t eid = static_cast<std::int32_t>(inv.routing_indices_out[r * inv.top_k + slot]);
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                const std::uint32_t pos = expert_offsets[eid] + expert_counts[eid]++;
                                packed_src[pos] = (r << 8) | slot;
                            }
                        }
                    }
                }
            }
            cooperative_groups::this_grid().sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2b: Overlay Runtime Ledger + Remote DispatchPackBatch + CPU Ticket Publish
        // ---------------------------------------------------------------------
        {
            const int cta_id = static_cast<int>(blockIdx.x);
            const int num_ctas = static_cast<int>(gridDim.x);
            const int lr2b = detail::gv::readLmFresh(sh.loop_meta, 7);
            detail::invokePublishRuntimeLedger(&sh.proj, inv, mapped_bank_sh, lr2b);
            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                if (inv.dispatch_has_begin_original)
                {
                    protocol::phaseMappedDispatchBeginOriginal(
                        inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                    cooperative_groups::this_grid().sync();
                }
                protocol::phaseMappedDispatchAcquireStage0(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                protocol::phaseMappedDispatchMetadata(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.proj);
                cooperative_groups::this_grid().sync();
                protocol::phaseMappedDispatchHidden(
                    inv.dispatch_lanes, inv.dispatch_lane_count, lr2b, &sh.proj);
                cooperative_groups::this_grid().sync();
                if (cta_id == 0)
                    protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, inv.dispatch_lane_count);
            }
            if (inv.ticket_publish != nullptr && cta_id == 0)
            {
                protocol::phaseMappedTicketPublishSingleCta(inv.ticket_publish, lr2b);
            }
            if (mapped_bank_sh.local_mask != nullptr)
            {
                protocol::phaseMappedZeroNonLocalSlotsRange(
                    inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                    lr2b * inv.top_k, inv.hidden, cta_id, num_ctas);
            }
            cooperative_groups::this_grid().sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Shared Expert (Float OR Q8_0 -> inv.shared_output)
        // ---------------------------------------------------------------------
        if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
        {
            const int cta_id = static_cast<int>(blockIdx.x);
            const int num_ctas = static_cast<int>(gridDim.x);
            const unsigned warp = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const int live_rows = detail::gv::readLmFresh(sh.loop_meta, 7);
            const int Fs = inv.shared_intermediate;
            auto *sh_buf = reinterpret_cast<float *>(sb + inv.scratch_off[17]);
            const bool sh_gu_float = inv.shared_gate.isFloating() && inv.shared_up.isFloating();
            const bool sh_dn_float = inv.shared_down.isFloating();

            if (sh_gu_float)
            {
                grouped_verifier::verifierFloatFusedGateUpSwiGLUBody(
                    inv.hc_mixed_out, inv.shared_gate.floating_weights, inv.shared_up.floating_weights,
                    static_cast<std::uint8_t>(inv.shared_gate.encoding),
                    static_cast<std::uint8_t>(inv.shared_up.encoding),
                    nullptr, false, sh_buf, live_rows, Fs, inv.hidden, cta_id, num_ctas, sh.norm_256);
                cooperative_groups::this_grid().sync();
            }
            else
            {
                auto *ffn_qc = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
                auto *ffn_qs = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
                float *sh_g = sh_buf;
                float *sh_u = sh_buf + static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs);
#pragma unroll 1
                for (int gu = 0; gu < 2; ++gu)
                {
                    const auto &proj_ref = (gu == 0) ? inv.shared_gate : inv.shared_up;
                    float *dst_p = (gu == 0) ? sh_g : sh_u;
                    if (proj_ref.isFloating())
                    {
                        grouped_verifier::runVerifierFloatProjection(
                            inv.hc_mixed_out, proj_ref, dst_p, nullptr, live_rows, Fs, cta_id, num_ctas, sh.norm_256);
                    }
                    else
                    {
                        grouped_verifier::VerifierProjection sp = proj_ref;
                        sp.output = dst_p;
                        const unsigned tiles = (static_cast<unsigned>(Fs) + 15u) >> 4;
                        for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                            grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                                sp, t << 4, live_rows, ffn_qc, ffn_qs, sh.proj);
                    }
                    __syncthreads();
                }
                cooperative_groups::this_grid().sync();
                retained_prefill::phasePrefillSwiGLUFloat(
                    sh_g, sh_u, sh_buf, static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs),
                    cta_id, num_ctas);
                cooperative_groups::this_grid().sync();
            }

            if (sh_dn_float)
            {
                grouped_verifier::runVerifierFloatProjection(
                    sh_buf, inv.shared_down, inv.shared_output, nullptr,
                    live_rows, inv.hidden, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                auto *sh_qc = reinterpret_cast<int8_t *>(sb + inv.scratch_off[15]);
                auto *sh_qs = reinterpret_cast<float *>(sb + inv.scratch_off[16]);
                const unsigned total_blks = static_cast<unsigned>(live_rows) * static_cast<unsigned>(Fs >> 5);
                const unsigned g_warp = static_cast<unsigned>(cta_id) * 8u + warp;
                const unsigned g_warps = static_cast<unsigned>(num_ctas) * 8u;
                for (unsigned bi = g_warp; bi < total_blks; bi += g_warps)
                {
                    const float y = sh_buf[static_cast<std::size_t>(bi) * 32u + lane];
                    grouped_verifier::verifierQuantizeBlock32(y, sh_qc + static_cast<std::size_t>(bi) * 32u, sh_qs + bi, lane);
                }
                cooperative_groups::this_grid().sync();
                const unsigned dn_tiles = (static_cast<unsigned>(inv.hidden) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < dn_tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.shared_down, t << 4, live_rows, sh_qc, sh_qs, sh.proj);
            }
            cooperative_groups::this_grid().sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3b: Local Routed MoE -> DenseOriginalRouteSlots `inv.route_partials`
        //           (Fused `Preweighted` __fmul_rn when route_publication == Preweighted)
        // ---------------------------------------------------------------------
        if (threadIdx.x == 0u)
            mapped_bank_sh.phase_flags = 0u;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (!inv.routed_has_floating &&
            ((inv.routed_intermediate & 31) == 0) &&
            (inv.routed_gate_up_k_partitions <= 16) &&
            (detail::gv::readLmFresh(sh.loop_meta, 7) <= 16) && (inv.top_k <= 16))
        {
            namespace rl = ::llaminar2::cuda::grouped_verifier_hc_ffn::roofline_detail;
            if (threadIdx.x == 0u)
            {
                mapped_bank_sh.phase_flags = 1u;
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int n_act_q = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14])[0];
                const int rt_tiles32 = inv.routed_intermediate >> 5;
                sh.loop_meta[0] = rt_tiles32;
                sh.loop_meta[2] = n_act_q * rt_tiles32;
            }
            __syncthreads();
#pragma unroll 1
            while (true)
            {
                if (threadIdx.x == 0u)
                {
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    auto *ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                    const int tot_t32 = sh.loop_meta[2];
                    const int task = (tot_t32 > 0) ? atomicAdd(&ctrs[1], 1) : 0;
                    sh.loop_meta[3] = task;
                    sh.loop_meta[6] = 0;
                    if (task < tot_t32)
                    {
                        const auto *rt_exp_q = mapped_bank_sh.rt_exp;
                        const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                        const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                        const int rt_tiles32 = sh.loop_meta[0];
                        const int ae = task / rt_tiles32;
                        const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                        const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                        const int r_cnt_gu = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                        const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                        auto &a = *reinterpret_cast<rl::GvDualGuArgs *>(
                            reinterpret_cast<unsigned char *>(&sh.proj) + 23040u);
                        a.wg = rt_exp_q ? &rt_exp_q[eid].gate : &inv.direct_gate_descs[eid];
                        a.wu = rt_exp_q ? &rt_exp_q[eid].up   : &inv.direct_up_descs[eid];
                        a.packed_rows = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                        a.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                        a.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                        a.act_sums = nullptr;
                        a.rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                        a.rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                        a.rt_q8_asum = nullptr;
                        a.smem_iq3_lut = nullptr;
                        a.kb = kb_rt;
                        a.bps = bps_rt;
                        a.col_base32 = blk << 5;
                        a.start_row = start;
                        a.rt_tiles32 = static_cast<unsigned>(rt_tiles32);
                        a.blk_idx = blk;
                        a.r_cnt = r_cnt_gu;
                        sh.loop_meta[6] = (r_cnt_gu <= 4) ? 19 : 119;
                    }
                }
                __syncthreads();
                if (detail::gv::readLmFresh(sh.loop_meta, 3) >= detail::gv::readLmFresh(sh.loop_meta, 2))
                    break;
                if (detail::gv::readLmFresh(sh.loop_meta, 6) == 19)
                    rl::gvLargeQuantDualGateUpDp4a32<19, true, false, true>(&sh.proj);
                else
                    rl::gvDual32LdmTmmaSwiGLU<19>(&sh.proj);
                __syncthreads();
            }
            cooperative_groups::this_grid().sync();

            // Dynamic work-stealing 128-col coalesced Q8_0 Routed Down (chunked <= 4 rows -> all r_cnt 1..16 + fused Preweighted!)
            if (threadIdx.x == 0u)
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int n_act_d = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14])[0];
                const int d128 = (inv.hidden + 127) >> 7;
                sh.loop_meta[0] = d128;
                sh.loop_meta[2] = n_act_d * d128;
            }
            __syncthreads();
#pragma unroll 1
            while (true)
            {
                if (threadIdx.x == 0u)
                {
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    auto *ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                    const int tot_d = sh.loop_meta[2];
                    const int task = (tot_d > 0) ? atomicAdd(&ctrs[2], 1) : 0;
                    sh.loop_meta[3] = task;
                    if (task < tot_d)
                    {
                        const int d128 = sh.loop_meta[0];
                        const int ae = task / d128;
                        const int t128 = task - ae * d128;
                        const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                        const int r_cnt_d = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                        const std::uint32_t start_d = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                        sh.loop_meta[4] = eid;
                        sh.loop_meta[5] = r_cnt_d;
                        sh.loop_meta[6] = static_cast<int>(start_d);
                        sh.loop_meta[8] = t128 << 7;
                        sh.loop_meta[9] = 0;
                    }
                }
                __syncthreads();
                if (detail::gv::readLmFresh(sh.loop_meta, 3) >= detail::gv::readLmFresh(sh.loop_meta, 2))
                    break;
#pragma unroll 1
                while (detail::gv::readLmFresh(sh.loop_meta, 9) < detail::gv::readLmFresh(sh.loop_meta, 5))
                {
                    if (threadIdx.x == 0u)
                    {
                        auto *sbp = static_cast<unsigned char *>(inv.scratch);
                        const std::int32_t eid = sh.loop_meta[4];
                        const int r_cnt_d = sh.loop_meta[5];
                        const unsigned start_d = static_cast<unsigned>(sh.loop_meta[6]);
                        const int rb = sh.loop_meta[9];
                        const int chunk = ((r_cnt_d - rb) > 4) ? 4 : (r_cnt_d - rb);
                        const auto *rt_exp_d = mapped_bank_sh.rt_exp;
                        const DeviceNativeQuantisedMatrixDesc *wd = rt_exp_d ? &rt_exp_d[eid].down : &inv.direct_down_descs[eid];
                        const unsigned kb_d = static_cast<unsigned>(inv.routed_down_k_partitions);
                        const unsigned bps_d = (static_cast<unsigned>(wd->blocks_per_row) + kb_d - 1u) / kb_d;
                        auto &da = *reinterpret_cast<detail::MappedDown128Args *>(mapped_bank_sh.phase3_args);
                        da.w = wd;
                        da.packed_rows = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start_d + rb;
                        da.rt_q8_c = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]);
                        da.rt_q8_s = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]);
                        da.routing_weights_out = inv.routing_weights_out;
                        da.dst_out = inv.route_partials;
                        da.col_base128 = static_cast<unsigned>(sh.loop_meta[8]);
                        da.row_base = start_d + static_cast<unsigned>(rb);
                        da.kb = kb_d;
                        da.bps = bps_d;
                        da.r_cnt = chunk;
                        da.dst_stride_n = inv.hidden;
                        da.top_k = inv.top_k;
                        da.do_preweight = (inv.route_publication == MappedRoutePublicationMode::Preweighted) ? 1 : 0;
                        sh.loop_meta[9] = rb + chunk;
                    }
                    __syncthreads();
                    detail::mappedDirectDownCoalesced128PreQ8<19, true>(
                        reinterpret_cast<const detail::MappedDown128Args *>(mapped_bank_sh.phase3_args), &sh.proj);
                    __syncthreads();
                }
            }
        }
#endif

        if (mapped_bank_sh.phase_flags == 0u)
        {
            if (threadIdx.x == 0u)
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int n_active = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14])[0];
                const int c_id = static_cast<int>(blockIdx.x);
                const int n_c = static_cast<int>(gridDim.x);
                int ae_beg = c_id, ae_end = n_active, ae_step = n_c, eff_cta = 0, eff_nc = 1;
                if (n_active > 0 && n_active <= n_c)
                {
                    const int base = n_c / n_active;
                    const int extra = n_c % n_active;
                    const int big = extra * (base + 1);
                    if (c_id < big)
                    {
                        eff_nc = base + 1;
                        ae_beg = c_id / eff_nc;
                        eff_cta = c_id - ae_beg * eff_nc;
                    }
                    else
                    {
                        eff_nc = base;
                        const int rem = c_id - big;
                        ae_beg = extra + rem / eff_nc;
                        eff_cta = rem - (ae_beg - extra) * eff_nc;
                    }
                    ae_end = ae_beg + 1;
                    ae_step = 1;
                }
                sh.loop_meta[0] = n_active;
                sh.loop_meta[1] = ae_beg;
                sh.loop_meta[2] = ae_end;
                sh.loop_meta[3] = ae_step;
                sh.loop_meta[4] = eff_cta;
                sh.loop_meta[5] = eff_nc;
            }
            __syncthreads();

            if (detail::gv::readLmFresh(sh.loop_meta, 0) > 0)
            {
                // Routed Gate + Up + SwiGLU
                if (threadIdx.x == 0u) sh.loop_meta[6] = sh.loop_meta[1];
                __syncthreads();
#pragma unroll 1
                while (detail::gv::readLmFresh(sh.loop_meta, 6) < detail::gv::readLmFresh(sh.loop_meta, 2))
                {
                    const int ae = detail::gv::readLmFresh(sh.loop_meta, 6);
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    const auto *rt_exp = mapped_bank_sh.rt_exp;
                    const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                    const int r_cnt = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                    const std::int32_t *pk = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    const int Fr = inv.routed_intermediate;
                    auto *rt_swiglu_f32 = reinterpret_cast<float *>(sbp + inv.scratch_off[17]);

                    if (deviceMoEWeightFormatIsFloating(e_fmt))
                    {
                        const auto enc_u8 = static_cast<std::uint8_t>(retained_prefill::moeWeightFormatToEncoding(e_fmt));
                        const auto &fg = rt_exp ? rt_exp[eid].floating_gate : inv.direct_floating_gate_descs[eid];
                        const auto &fu = rt_exp ? rt_exp[eid].floating_up   : inv.direct_floating_up_descs[eid];
                        grouped_verifier::verifierFloatFusedGateUpSwiGLUBody(
                            inv.hc_mixed_out, fg.data, fu.data, enc_u8, enc_u8, pk, true,
                            rt_swiglu_f32 + static_cast<std::size_t>(start) * Fr,
                            r_cnt, Fr, inv.hidden,
                            detail::gv::readLmFresh(sh.loop_meta, 4),
                            detail::gv::readLmFresh(sh.loop_meta, 5), sh.norm_256);
                    }
                    else
                    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        namespace rl = ::llaminar2::cuda::grouped_verifier_hc_ffn::roofline_detail;
                        const unsigned tiles32 = (static_cast<unsigned>(Fr) + 31u) >> 5;
                        const unsigned eff_c = static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 4));
                        const unsigned eff_n = static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 5));
                        if (threadIdx.x == 0u) sh.loop_meta[8] = static_cast<int>(eff_c);
                        __syncthreads();
#pragma unroll 1
                        while (static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 8)) < tiles32)
                        {
                            const unsigned t = static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 8));
                            if (threadIdx.x == 0u)
                            {
                                const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                                const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                                auto &a = *reinterpret_cast<rl::GvDualGuArgs *>(
                                    reinterpret_cast<unsigned char *>(&sh.proj) + 23040u);
                                a.wg = rt_exp ? &rt_exp[eid].gate : &inv.direct_gate_descs[eid];
                                a.wu = rt_exp ? &rt_exp[eid].up   : &inv.direct_up_descs[eid];
                                a.packed_rows = pk;
                                a.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                                a.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                                a.act_sums = nullptr;
                                a.rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                                a.rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                                a.rt_q8_asum = nullptr;
                                a.smem_iq3_lut = nullptr;
                                a.kb = kb_rt;
                                a.bps = bps_rt;
                                a.col_base32 = t << 5;
                                a.start_row = start;
                                a.rt_tiles32 = tiles32;
                                a.blk_idx = t;
                                a.r_cnt = r_cnt;
                            }
                            __syncthreads();
                            if (r_cnt <= 4)
                                rl::gvLargeQuantDualGateUpDp4a32<19, true, false, true>(&sh.proj);
                            else
                                rl::gvDual32LdmTmmaSwiGLU<19>(&sh.proj);
                            __syncthreads();
                            if (threadIdx.x == 0u) sh.loop_meta[8] = static_cast<int>(t + eff_n);
                            __syncthreads();
                        }
#endif
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) sh.loop_meta[6] += sh.loop_meta[3];
                    __syncthreads();
                }
                cooperative_groups::this_grid().sync();

                // Routed Down -> inv.route_partials (fused Preweighted for BOTH Floating and Q8_0!)
                if (threadIdx.x == 0u) sh.loop_meta[6] = sh.loop_meta[1];
                __syncthreads();
#pragma unroll 1
                while (detail::gv::readLmFresh(sh.loop_meta, 6) < detail::gv::readLmFresh(sh.loop_meta, 2))
                {
                    const int ae = detail::gv::readLmFresh(sh.loop_meta, 6);
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    const auto *rt_exp = mapped_bank_sh.rt_exp;
                    const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                    const int r_cnt = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                    const std::int32_t *pk = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    const int Fr = inv.routed_intermediate;

                    if (deviceMoEWeightFormatIsFloating(e_fmt))
                    {
                        const auto &fd = rt_exp ? rt_exp[eid].floating_down : inv.direct_floating_down_descs[eid];
                        grouped_verifier::VerifierFloatGemmArgs a{};
                        a.x = reinterpret_cast<const float *>(sbp + inv.scratch_off[17]) + static_cast<std::size_t>(start) * Fr;
                        a.w = fd.data;
                        a.out0 = inv.route_partials;
                        a.out1 = (inv.route_publication == MappedRoutePublicationMode::Preweighted)
                            ? inv.routing_weights_out : nullptr;
                        a.packed_rows = pk;
                        a.live_rows = r_cnt;
                        a.N = inv.hidden;
                        a.K = Fr;
                        a.out_ld = inv.hidden;
                        a.top_k = inv.top_k;
                        a.cta_id = detail::gv::readLmFresh(sh.loop_meta, 4);
                        a.num_ctas = detail::gv::readLmFresh(sh.loop_meta, 5);
                        a.encoding = static_cast<std::uint8_t>(retained_prefill::moeWeightFormatToEncoding(e_fmt));
                        a.epilogue = static_cast<std::uint8_t>(grouped_verifier::VerifierFloatEpilogue::RoutedDownScatter);
                        a.gather_input = 0u;
                        grouped_verifier::verifierFloatGemmBody(a, sh.norm_256);
                    }
                    else
                    {
                        const DeviceNativeQuantisedMatrixDesc &wd = rt_exp ? rt_exp[eid].down : inv.direct_down_descs[eid];
                        const unsigned blocks_v = static_cast<unsigned>(wd.blocks_per_row);
                        const unsigned kb_d = static_cast<unsigned>(inv.routed_down_k_partitions);
                        const unsigned bps_d = (blocks_v + kb_d - 1u) / kb_d;
                        const int8_t *ac_v = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]) +
                            static_cast<std::size_t>(start) * Fr;
                        const float *as_v = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]) +
                            static_cast<std::size_t>(start) * (Fr >> 5);
                        const unsigned eff_c = static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 4));
                        const unsigned eff_n = static_cast<unsigned>(detail::gv::readLmFresh(sh.loop_meta, 5));
                        const bool prew = (inv.route_publication == MappedRoutePublicationMode::Preweighted);
                        for (unsigned col = eff_c * 256u + threadIdx.x; col < static_cast<unsigned>(inv.hidden); col += eff_n * 256u)
                        {
#pragma unroll 1
                            for (int r0 = 0; r0 < r_cnt; ++r0)
                            {
                                float acc = 0.0f, part = 0.0f;
                                unsigned rem = bps_d;
#pragma unroll 1
                                for (unsigned b = 0u; b < blocks_v; ++b)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * static_cast<unsigned>(wd.n) + col;
                                    const int32_t *wp = reinterpret_cast<const int32_t *>(
                                        static_cast<const uint8_t *>(wd.payload) + elem * 32u);
                                    const int32_t *ap = reinterpret_cast<const int32_t *>(
                                        ac_v + static_cast<std::size_t>(r0) * Fr + b * 32u);
                                    int32_t dot = 0;
#pragma unroll
                                    for (int j = 0; j < 8; ++j)
                                        dot = __dp4a(wp[j], ap[j], dot);
                                    const float ws = __half2float(__ushort_as_half(static_cast<const uint16_t *>(wd.scales)[elem]));
                                    const float term = device_native_quantised_contract::singleScaleBlock(
                                        dot, ws, __ldg(as_v + static_cast<std::size_t>(r0) * (Fr >> 5) + b));
                                    part = __fadd_rn(part, term);
                                    if (--rem == 0u || b + 1u == blocks_v)
                                    {
                                        acc = __fadd_rn(acc, part);
                                        part = 0.0f;
                                        rem = bps_d;
                                    }
                                }
                                const std::int32_t packed = pk[r0];
                                const std::size_t rs = static_cast<std::size_t>(packed >> 8) * static_cast<unsigned>(inv.top_k) +
                                                       static_cast<unsigned>(packed & 0xFF);
                                if (prew)
                                    acc = __fmul_rn(__ldg(inv.routing_weights_out + rs), acc);
                                inv.route_partials[rs * static_cast<unsigned>(inv.hidden) + col] = acc;
                            }
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) sh.loop_meta[6] += sh.loop_meta[3];
                    __syncthreads();
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 3c: Optional Inline Non-Root Peer Sparse Publish
        // ---------------------------------------------------------------------
        if (inv.has_node_local_publish)
        {
            cooperative_groups::this_grid().sync();
            auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
            if (static_cast<int>(blockIdx.x) == 0)
                protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
            cooperative_groups::this_grid().sync();
            const int lr_nl = detail::gv::readLmFresh(sh.loop_meta, 7);
            protocol::phaseMappedNodeLocalPayload(
                &inv.node_local_publish,
                nl_state,
                static_cast<std::uint32_t>(lr_nl * inv.top_k),
                inv.node_local_publish_shared ? inv.shared_output : nullptr,
                static_cast<std::uint32_t>(lr_nl),
                inv.routing_weights_out);
            cooperative_groups::this_grid().sync();
            if (static_cast<int>(blockIdx.x) == 0)
                protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
        }
    }
} // namespace

    const void *lookupMappedVerifierHCFFNShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNFloatKernel);
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
