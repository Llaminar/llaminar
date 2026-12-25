/**
 * @file ROCmMappedGroupedVerifierHCFFNShardFloat.hip
 * @brief 1024-thread zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm Mapped-Overlay
 *        Grouped Verifier (M = 1..16) Region-1 Post-Attention HC + Router + TopK +
 *        Inline CPU Ticket + Ungated Shared + Routed MoE megakernel (0-ULP).
 *
 * Covers BOTH:
 *   - FloatingRouted == false: `UD-Q8_K_XL` blk.0..39 (BF16 HC_Up/Shared + Q8_0 HC_Down/Routed,
 *     with 0-ULP ExactQ8 inline CPU dispatch ticket wire)
 *   - FloatingRouted == true : pure `BF16`/`FP16`/`FP32` models & floating routed layers
 *     (FP32 inline CPU dispatch ticket wire)
 */
#include "kernels/rocm/gemm/ROCmMappedGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN1024Common.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Float.cuh"
#include "kernels/rocm/moe/ROCmMappedOverlayDeviceHelpers.cuh"
#include "execution/moe/DeviceMoERuntimeABI.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm
{
namespace
{
    using namespace grouped_verifier;
    using namespace grouped_verifier_hc_ffn::detail;
    using native_runtime_abi::DeviceMoELayerRuntimeView;
    using native_runtime_abi::DeviceMoEPlacementBankView;

    __device__ __forceinline__ WeightEncoding toWeightEncoding(DeviceMoEWeightFormat fmt) noexcept
    {
        if (fmt == DeviceMoEWeightFormat::FP32) return WeightEncoding::FP32;
        if (fmt == DeviceMoEWeightFormat::BF16) return WeightEncoding::BF16;
        return WeightEncoding::FP16;
    }

    __device__ __forceinline__ WeightEncoding toRouterWeightEncoding(
        MappedGroupedRouterWeightType rtype) noexcept
    {
        if (rtype == MappedGroupedRouterWeightType::FP32) return WeightEncoding::FP32;
        if (rtype == MappedGroupedRouterWeightType::BF16) return WeightEncoding::BF16;
        return WeightEncoding::FP16;
    }

    __device__ __forceinline__ void resolveMappedHistogramBanks1024(
        DeviceMoELayerRuntimeView *rt,
        bool observe,
        std::uint64_t *&hist_selected,
        std::uint64_t *&hist_local) noexcept
    {
        hist_selected = nullptr;
        hist_local = nullptr;
        if (!observe || !rt)
            return;
        hist_selected = rt->decode_histogram;
        hist_local = rt->decode_local_histogram;
        auto *hist_banks = fast_cb::uniformPtr(rt->runtime_histogram_banks);
        const std::uint32_t *hist_active = fast_cb::uniformPtr(rt->runtime_histogram_active_bank);
        if (hist_banks || hist_active)
        {
            if (__builtin_expect(!hist_banks || !hist_active, 0))
                __builtin_trap();
            const std::uint32_t state = __builtin_amdgcn_readfirstlane(*hist_active);
            if (!llaminar2::moe_runtime_abi::validHistogramWriterState(state))
                __builtin_trap();
            if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
            {
                hist_selected = nullptr;
                hist_local = nullptr;
            }
            else
            {
                auto &writer = hist_banks[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                hist_selected = const_cast<std::uint64_t *>(fast_cb::uniformPtr(writer.selected[0]));
                hist_local = const_cast<std::uint64_t *>(fast_cb::uniformPtr(writer.local[0]));
            }
        }
    }

    template <bool FloatingRouted>
    __global__ __launch_bounds__(kThreads1024, 1)
    void fastMappedGroupedVerifierHCFFNFloatKernel(MappedGroupedVerifierHCFFNArgs inv)
    {
        __shared__ VerifierHCFFN1024Shared shared;
        static_assert(sizeof(shared) <= 65536u, "VerifierHCFFN1024Shared must fit in 64 KB LDS");

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int E = __builtin_amdgcn_readfirstlane(inv.experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_columns);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_columns);

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, top_k, Fr, Fs};
        unsigned barrier_phase = 0u;

        auto *rt = const_cast<DeviceMoELayerRuntimeView *>(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(fast_cb::uniformPtr(inv.runtime)));
        if (!rt)
            __builtin_trap();
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt));
        const DeviceMoEPlacementBankView *banks = fast_cb::uniformPtr(
            router_native::runtime_placement_banks(rt));
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(&banks[exec_bank_idx]);
        if (__builtin_expect(static_cast<int>(bank.expert_count) != E, 0))
            __builtin_trap();
        const int participant_id = __builtin_amdgcn_readfirstlane(
            static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));

        // =====================================================================
        // Phase 0: Empty live batch (`live == 0`): zero outputs, write sentinels, wake CPU!
        // =====================================================================
        if (__builtin_expect(live == 0, 0))
        {
            const std::size_t gtid =
                static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
            const std::size_t gstride = static_cast<std::size_t>(gdim) * kThreads1024;
            const std::size_t total_rc =
                static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(H);
            for (std::size_t idx = gtid; idx < total_rc; idx += gstride)
                inv.route_contributions[idx] = 0.0f;
            const std::size_t total_sh = static_cast<std::size_t>(cap) * static_cast<std::size_t>(H);
            for (std::size_t idx = gtid; idx < total_sh; idx += gstride)
                inv.shared_output[idx] = 0.0f;
            if (bid == 0)
            {
                const int total_slots = cap * top_k;
                for (int idx = tid; idx < total_slots; idx += kThreads1024)
                {
                    if (rt->route_expert_ids) rt->route_expert_ids[idx] = -1;
                    if (rt->route_weights) rt->route_weights[idx] = 0.0f;
                    if (rt->route_participant_ids) rt->route_participant_ids[idx] = -1;
                    if (static_cast<std::uint32_t>(idx) < rt->deferred_verifier_route_capacity)
                    {
                        if (rt->deferred_verifier_route_expert_ids)
                            rt->deferred_verifier_route_expert_ids[idx] = -1;
                        if (rt->deferred_verifier_route_participant_ids)
                            rt->deferred_verifier_route_participant_ids[idx] = -1;
                    }
                    if (inv.router_indices && inv.router_weights_output)
                    {
                        inv.router_indices[idx] = -1.0f;
                        inv.router_weights_output[idx] = 0.0f;
                    }
                }
                if (cap == 1 && tid < top_k)
                {
                    rt->topk_expert_ids[tid] = -1;
                    rt->topk_weights[tid] = 0.0f;
                }
            }
            gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);
            if (inv.ticket_publish.valid())
            {
                mapped_overlay_device::cooperativePublishMappedDispatchTicket<false, false>(
                    inv.ticket_publish, 0,
                    [&]() { gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true); });
            }
            return;
        }

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);

        // Floating SwiGLU tail scratch buffers (placed strictly past offSharedRaw + cap*H*4)
        const std::size_t slots_cap = static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k);
        const std::size_t float_tail_off =
            sc.offSharedRaw() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(H) * sizeof(float));
        float *routed_act_fp32 = reinterpret_cast<float *>(sc.base() + float_tail_off);
        const std::size_t sh_fp32_off =
            float_tail_off + (FloatingRouted ? align64(slots_cap * static_cast<std::size_t>(Fr) * sizeof(float)) : 0u);
        float *shared_act_fp32 = reinterpret_cast<float *>(sc.base() + sh_fp32_off);

        // =====================================================================
        // Phases 1..3: Mixed Q8_0 / Floating HC Prefix -> mixed_out
        // =====================================================================
        runHCPrefix1024Mixed<false, true, false>(
            inv.hc, hc_sc, live, inv.hc.two_term_up, decoder, shared.u.prefix, grid_size, barrier_phase);

        // =====================================================================
        // Phase 4a: Exact Router Logits (FP16 / FP32 / BF16) + mixed_q8 when needed
        // =====================================================================
        {
            VerifierMatrixOperand router_op{};
            router_op.encoding = toRouterWeightEncoding(inv.router_weight_type);
            router_op.floating_weights = inv.router_weights;
            router_op.n = E;
            router_op.k = H;
            (void)computeRouterLogits1024(
                router_op, inv.hc.mixed_out, sc.routerLogits(),
                live, E, H, shared.u.prefix,
                nullptr, nullptr, nullptr, nullptr);
            if (!FloatingRouted || inv.shared_gate_op.encoding == WeightEncoding::NativeQuantised)
            {
                const int b_per_h = H >> 5;
                const int total_blks = live * b_per_h;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = bid * 32 + sg; b < total_blks; b += gdim * 32)
                {
                    const std::size_t elem = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float v = __uint_as_float(fast_cb::loadG32<false>(inv.hc.mixed_out + elem));
                    quantizeBlock32Exact<true>(v, hc_sc.mixed_q8, hc_sc.mixed_meta, elem, static_cast<std::size_t>(b));
                }
            }
            gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);
        }

        // =====================================================================
        // Phase 4b: Exact Top-K + Mapped Runtime Route Publication + Active-Expert Directory (CTA 0)
        //        || Overlapped Floating Shared Gate+Up+SwiGLU (CTAs 1..gdim-1)
        // =====================================================================
        if (bid == 0)
        {
            const float *router_logits = sc.routerLogits();
            std::int32_t *g_slot_eid = sc.slotExpertId();
            float *g_slot_wt = sc.slotWeight();
            std::uint8_t *g_slot_loc = sc.slotIsLocal();
            if (tid < 16)
            {
                shared.u.dir.mask_all[tid] = 0u;
                shared.u.dir.mask[tid] = 0u;
                shared.u.dir.mask_heavy[tid] = 0u;
            }
#if defined(__GFX9__)
            if (__builtin_expect((E == 512 || E == 256) && live <= 16 && top_k >= 1 && top_k <= 16, 1))
            {
                const int row = __builtin_amdgcn_readfirstlane(tid >> 6);
                if (row < live)
                {
                    selectExact512Wave1PerRow(
                        router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E),
                        row, E, top_k, inv.normalize_router_weights, rt, bank,
                        inv.router_indices, inv.router_weights_output,
                        g_slot_eid, g_slot_wt, g_slot_loc,
                        shared.u.dir.slot_eid, shared.u.dir.slot_loc, nullptr);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            else
#endif
            {
                for (int row = 0; row < live; ++row)
                {
                    selectExactPortable1024(
                        router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E),
                        row, E, top_k, inv.normalize_router_weights, rt, bank, shared,
                        inv.router_indices, inv.router_weights_output,
                        g_slot_eid, g_slot_wt, g_slot_loc);
                }
            }

            std::uint64_t *hist_selected = nullptr;
            std::uint64_t *hist_local = nullptr;
            resolveMappedHistogramBanks1024(rt, inv.observe_histogram, hist_selected, hist_local);

            const int total_slots = live * top_k;
            const int cap_slots = cap * top_k;
            std::int32_t *g_act_eid = sc.activeExpertIds();
            std::int32_t *g_act_cnt = sc.activeSlotCounts();
            std::int16_t *g_act_slots = sc.activeSlots();
            const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);

            if (tid < total_slots)
            {
                const int eid = shared.u.dir.slot_eid[tid];
                const float wt = g_slot_wt[tid];
                const std::uint32_t bit = 1u << (eid & 31);
                atomicOr(&shared.u.dir.mask_all[eid >> 5], bit);
                bool local_compute = false;
                int slot_participant = -1;
                if (inv.intermediate_shard_runtime)
                {
                    if (local_mask_ptr[eid] != 0u)
                    {
                        local_compute = true;
                        slot_participant = participant_id;
                    }
                }
                else
                {
                    slot_participant = bank.experts[eid].owner_participant;
                    local_compute = (slot_participant == participant_id) && (local_mask_ptr[eid] != 0u);
                }
                const std::uint8_t is_loc = local_compute ? std::uint8_t{1} : std::uint8_t{0};
                g_slot_loc[tid] = is_loc;
                shared.u.dir.slot_loc[tid] = is_loc;

                if (rt->route_expert_ids) rt->route_expert_ids[tid] = local_compute ? eid : -1;
                if (rt->route_weights) rt->route_weights[tid] = local_compute ? wt : 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[tid] = slot_participant;
                if (static_cast<std::uint32_t>(tid) < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids)
                        rt->deferred_verifier_route_expert_ids[tid] = eid;
                    if (rt->deferred_verifier_route_participant_ids)
                        rt->deferred_verifier_route_participant_ids[tid] = slot_participant;
                }
                if (cap == 1 && tid < top_k)
                {
                    rt->topk_expert_ids[tid] = local_compute ? eid : -1;
                    rt->topk_weights[tid] = local_compute ? wt : 0.0f;
                }
                if (inv.observe_histogram && eid >= 0)
                {
                    if (hist_selected)
                    {
                        __hip_atomic_fetch_add(
                            reinterpret_cast<unsigned long long *>(hist_selected + eid),
                            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    if (local_compute && hist_local)
                    {
                        __hip_atomic_fetch_add(
                            reinterpret_cast<unsigned long long *>(hist_local + eid),
                            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                if (local_compute)
                {
                    const std::uint32_t old = atomicOr(&shared.u.dir.mask[eid >> 5], bit);
                    if (old & bit)
                        atomicOr(&shared.u.dir.mask_heavy[eid >> 5], bit);
                }
            }
            // Clear padded tail rows (live..cap-1) to exact sentinels.
            for (int tail = total_slots + tid; tail < cap_slots; tail += kThreads1024)
            {
                if (rt->route_expert_ids) rt->route_expert_ids[tail] = -1;
                if (rt->route_weights) rt->route_weights[tail] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[tail] = -1;
                if (static_cast<std::uint32_t>(tail) < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids)
                        rt->deferred_verifier_route_expert_ids[tail] = -1;
                    if (rt->deferred_verifier_route_participant_ids)
                        rt->deferred_verifier_route_participant_ids[tail] = -1;
                }
                if (inv.router_indices && inv.router_weights_output)
                {
                    inv.router_indices[tail] = -1.0f;
                    inv.router_weights_output[tail] = 0.0f;
                }
                g_slot_loc[tail] = 0u;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 16)
            {
                const std::uint32_t mh = shared.u.dir.mask_heavy[tid];
                const std::uint32_t ms = shared.u.dir.mask[tid] & ~mh;
                const std::uint32_t ch = __popc(mh);
                const std::uint32_t cs = __popc(ms);
                std::uint32_t inc_h = ch, inc_s = cs;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t up_h = __shfl_up(inc_h, d, 16);
                    const std::uint32_t up_s = __shfl_up(inc_s, d, 16);
                    if (tid >= d) { inc_h += up_h; inc_s += up_s; }
                }
                const std::uint32_t n_heavy = __shfl(inc_h, 15, 16);
                shared.u.dir.word_off_heavy[tid] = inc_h - ch;
                shared.u.dir.word_off_single[tid] = n_heavy + (inc_s - cs);
                if (tid == 15) shared.u.dir.n_active = static_cast<int>(n_heavy + inc_s);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < E)
            {
                const int w_idx = tid >> 5;
                const std::uint32_t mh = shared.u.dir.mask_heavy[w_idx];
                const std::uint32_t ms = shared.u.dir.mask[w_idx] & ~mh;
                const int bit = tid & 31;
                const std::uint32_t below_mask = (1u << bit) - 1u;
                if ((mh >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.dir.word_off_heavy[w_idx]) + __popc(mh & below_mask);
                    shared.u.dir.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    shared.u.dir.act_cnt[b] = 0u;
                }
                else if ((ms >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.dir.word_off_single[w_idx]) + __popc(ms & below_mask);
                    shared.u.dir.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    shared.u.dir.act_cnt[b] = 0u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < total_slots && shared.u.dir.slot_loc[tid])
            {
                const int b = static_cast<int>(shared.u.dir.expert_to_bucket[shared.u.dir.slot_eid[tid]]);
                const std::uint32_t pos = atomicAdd(&shared.u.dir.act_cnt[b], 1u);
                g_act_slots[b * cap + static_cast<int>(pos)] = static_cast<std::int16_t>(tid);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            const int na = shared.u.dir.n_active;
            if (tid < na) g_act_cnt[tid] = static_cast<std::int32_t>(shared.u.dir.act_cnt[tid]);
            if (tid == 0)
            {
                *sc.numActiveExperts() = static_cast<std::uint32_t>(na);
                *sc.phase5TileCounter() = 0u;
                *sc.phase6TileCounter() = 0u;
            }
        }

        // Overlap Phase 5a (Floating Shared Gate + Up + SwiGLU) on CTAs 1..gdim-1 while CTA 0 runs Top-K + Dir!
        const bool sh_dn_is_quant = (inv.shared_down_op.encoding == WeightEncoding::NativeQuantised);
        float *sh_sw_dst = sh_dn_is_quant ? sc.sharedRaw() : shared_act_fp32;
        const bool overlap_float_shgu =
            (gdim > 1 && inv.shared_gate_op.encoding != WeightEncoding::NativeQuantised);
        if (overlap_float_shgu && bid > 0)
        {
            const int w_ctas = gdim - 1;
            const int w_bid = bid - 1;
            const int c0 = __builtin_amdgcn_readfirstlane((w_bid * Fs) / w_ctas);
            const int c1 = __builtin_amdgcn_readfirstlane(((w_bid + 1) * Fs) / w_ctas);
            denseFloatingGateUpSwiGLU1024<2>(
                inv.shared_gate_op.floating_weights, inv.shared_up_op.floating_weights,
                inv.shared_gate_op.encoding, live, nullptr, H, inv.hc.mixed_out,
                c0, c1, shared.u.prefix,
                [&](int row, int col, float rg, float ru) __attribute__((always_inline)) {
                    sh_sw_dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                              static_cast<std::size_t>(col)] =
                        rocm::decode_equivalent::swigluValue(rg, ru);
                });
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 4c: Zero-Node Inline Early CPU Dispatch Ticket (wakes Rank 0 CPU NOW!)
        // =====================================================================
        if (inv.ticket_publish.valid())
        {
            if constexpr (!FloatingRouted)
            {
                mapped_overlay_device::cooperativePublishMappedDispatchTicket<true, false>(
                    inv.ticket_publish, live,
                    [&]() { gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true); },
                    hc_sc.mixed_q8, hc_sc.mixed_meta, nullptr,
                    fast_cb::uniformPtr(bank.local_compute_mask));
            }
            else
            {
                mapped_overlay_device::cooperativePublishMappedDispatchTicket<false, false>(
                    inv.ticket_publish, live,
                    [&]() { gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true); });
            }
        }

        const int n_active = __builtin_amdgcn_readfirstlane(static_cast<int>(*sc.numActiveExperts()));
        const std::int32_t *g_act_eid = sc.activeExpertIds();
        const std::int32_t *g_act_cnt = sc.activeSlotCounts();
        const std::int16_t *g_act_slots = sc.activeSlots();
        const float *g_slot_wt = sc.slotWeight();

        // =====================================================================
        // Phase 5a: Shared Gate + Up + SwiGLU (skipped when overlapped with Phase 4b!)
        // =====================================================================
        if (!overlap_float_shgu)
        {
            if (inv.shared_gate_op.encoding != WeightEncoding::NativeQuantised)
            {
                const int c0 = __builtin_amdgcn_readfirstlane((bid * Fs) / gdim);
                const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * Fs) / gdim);
                denseFloatingGateUpSwiGLU1024<2>(
                    inv.shared_gate_op.floating_weights, inv.shared_up_op.floating_weights,
                    inv.shared_gate_op.encoding, live, nullptr, H, inv.hc.mixed_out,
                    c0, c1, shared.u.prefix,
                    [&](int row, int col, float rg, float ru) __attribute__((always_inline)) {
                        sh_sw_dst[static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                  static_cast<std::size_t>(col)] =
                            rocm::decode_equivalent::swigluValue(rg, ru);
                    });
            }
            else
            {
                const int sh_tiles = Fs >> 2;
                for (int tile = bid; tile < sh_tiles; tile += gdim)
                {
                    for (int r0 = 0; r0 < live; r0 += 8)
                    {
                        const int rc = (live - r0 < 8) ? (live - r0) : 8;
                        fusedSharedGateUp4Col1024<19>(
                            inv.shared_gate_op.quantised, inv.shared_up_op.quantised,
                            inv.shared_gate_op.k_partitions, tile * 4, Fs, H, r0, rc,
                            hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, shared.u.prefix,
                            sh_sw_dst, nullptr, nullptr);
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        // =====================================================================
        // Phase 5b: Routed Gate + Up + SwiGLU across active local experts
        // =====================================================================
        const int routed_gate_kb = __builtin_amdgcn_readfirstlane(
            static_cast<int>(inv.routed_gate_policy.maximum));
        const int routed_down_kb = __builtin_amdgcn_readfirstlane(
            static_cast<int>(inv.routed_down_policy.maximum));
        const int R_hc = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const bool used_fast_m1_sw =
            (!FloatingRouted && live == 1 && routed_gate_kb == 16 &&
             (H == 2048 || H == 2560) && (Fr & 31) == 0 &&
             n_active > 0 && n_active * Fr <= 16 * R_hc &&
             (static_cast<std::size_t>(H) + static_cast<std::size_t>(H >> 5) * sizeof(float2) + 8192u <=
              kPrefix1024LdsFloats * sizeof(float)));
        if constexpr (!FloatingRouted)
        {
            if (used_fast_m1_sw)
            {
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.u.prefix);
                const std::size_t q8_bytes = align64(static_cast<std::size_t>(H));
                const std::size_t meta_bytes = align64(static_cast<std::size_t>(H >> 5) * sizeof(float2));
                auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
                auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + q8_bytes);
                auto *lds_fold = reinterpret_cast<float *>(lds_raw + q8_bytes + meta_bytes);
                {
                    const auto *sq8 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(hc_sc.mixed_q8));
                    auto *dq8 = reinterpret_cast<uint4 *>(lds_q8);
                    const int q8_u4 = H >> 4;
                    for (int i = tid; i < q8_u4; i += kThreads1024)
                        dq8[i] = fast_cb::loadG4<false>(sq8 + i);
                    const int mcnt = H >> 5;
                    for (int i = tid; i < mcnt; i += kThreads1024)
                        lds_meta[i] = hc_sc.mixed_meta[i];
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int bpr = H >> 5;
                const int bpp = bpr >> 4;
                const int fr_c16 = Fr >> 4;
                const int total_r_tiles = n_active * fr_c16;
                const int cl = tid & 15;
                const int p_idx = (tid >> 4) & 15;
                const int half = __builtin_amdgcn_readfirstlane((tid >> 8) & 1);
                const int is_up = __builtin_amdgcn_readfirstlane((tid >> 9) & 1);
                const int h_cnt = (bpp == 4) ? 2 : (half == 0 ? 3 : 2);
                const int h_off = (bpp == 4) ? (half << 1) : (half == 0 ? 0 : 3);
                const int4 *a_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);
                float *sw_scratch = sc.hc.hcDownPartials();

#pragma unroll 1
                for (int tile = bid; tile < total_r_tiles; tile += gdim)
                {
                    const int u = tile / fr_c16;
                    const int c16 = tile - u * fr_c16;
                    const int col = (c16 << 4) + cl;
                    const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const DeviceNativeQuantisedMatrixDesc wdesc = is_up ? ed.up : ed.gate;
                    const auto up_w = fast_cb::hoistUniformPlanes(wdesc, static_cast<std::uint32_t>(Fr));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_w.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_w.scales);
#endif
                    const int b_part0 = p_idx * bpp;
                    float t_hi0 = 0.0f, t_hi1 = 0.0f;
                    float loc = 0.0f;
#pragma unroll 1
                    for (int j = 0; j < h_cnt; ++j)
                    {
                        const int b = b_part0 + h_off + j;
                        const std::uint32_t lin =
                            static_cast<std::uint32_t>(b) * up_w.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const uint4 w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                        const uint4 w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                        const std::uint16_t sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                        const uint4 w0 = fast_cb::loadG4<true>(up_w.payload + (lin << 5u));
                        const uint4 w1 = fast_cb::loadG4<true>(up_w.payload + ((lin << 5u) | 16u));
                        const std::uint16_t sv = fast_cb::loadG16<false>(
                            static_cast<const std::uint16_t *>(up_w.scales) + lin);
#endif
                        const int4 a0 = a_q8_i4[b << 1];
                        const int4 a1 = a_q8_i4[(b << 1) | 1];
                        int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                        d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                        d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                        d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                        d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                        d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                        d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                        d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                        const float term = device_native_quantised_contract::singleScaleBlock(
                            d, __half2float(__ushort_as_half(sv)), lds_meta[b].x);
                        if (half == 0)
                            loc = rocm_native_quantised_accumulate_rn(loc, term);
                        else if (j == 0)
                            t_hi0 = term;
                        else
                            t_hi1 = term;
                    }
                    const int base_s = (is_up * 16 + p_idx) * 48 + cl;
                    if (half == 0)
                        lds_fold[base_s] = loc;
                    else
                    {
                        lds_fold[base_s + 16] = t_hi0;
                        lds_fold[base_s + 32] = t_hi1;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < 16)
                    {
                        float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                        for (int p = 0; p < 16; ++p)
                        {
                            const int bg = p * 48 + tid;
                            const int bu = (16 + p) * 48 + tid;
                            const float pg = rocm_native_quantised_accumulate_rn(
                                rocm_native_quantised_accumulate_rn(lds_fold[bg], lds_fold[bg + 16]),
                                lds_fold[bg + 32]);
                            const float pu = rocm_native_quantised_accumulate_rn(
                                rocm_native_quantised_accumulate_rn(lds_fold[bu], lds_fold[bu + 16]),
                                lds_fold[bu + 32]);
                            gv = rocm_native_quantised_accumulate_rn(gv, pg);
                            uv = rocm_native_quantised_accumulate_rn(uv, pu);
                        }
                        sw_scratch[static_cast<std::size_t>(u) * static_cast<std::size_t>(Fr) +
                                   static_cast<std::size_t>((c16 << 4) + tid)] =
                            rocm::decode_equivalent::swigluValue(gv, uv);
                    }
                    if (tile + gdim < total_r_tiles)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else
            {
                const int fr_blks = Fr >> 5;
                const int total_r_tiles = n_active * fr_blks;
                for (int tile = bid; tile < total_r_tiles; tile += gdim)
                {
                    const int u = tile / fr_blks;
                    const int blk = tile - u * fr_blks;
                    const int eid = g_act_eid[u];
                    const int count = g_act_cnt[u];
                    const auto &ed = bank.experts[eid];
                    if (count == 1)
                    {
                        const int sl = static_cast<int>(g_act_slots[u * cap]);
                        fusedGateUpSingleRow1024<19>(
                            ed.gate, ed.up, routed_gate_kb,
                            blk * 32, Fr, H, sl / top_k, sl, blk, fr_blks,
                            hc_sc.mixed_q8, hc_sc.mixed_meta, sc.routedQ8(), sc.routedMeta(),
                            decoder, nullptr, nullptr, shared.u.prefix);
                    }
                    else
                    {
                        for (int r0 = 0; r0 < count; r0 += 4)
                        {
                            const int rc = (count - r0 < 4) ? (count - r0) : 4;
                            int src_rows[4]{};
                            int dst_slots[4]{};
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < rc)
                                {
                                    const int sl = static_cast<int>(g_act_slots[u * cap + r0 + r]);
                                    dst_slots[r] = sl;
                                    src_rows[r] = sl / top_k;
                                }
                            }
                            fusedGateUpMultiRow1024<19, 4>(
                                ed.gate, ed.up, routed_gate_kb,
                                blk * 32, Fr, H, rc, src_rows,
                                hc_sc.mixed_q8, hc_sc.mixed_meta, decoder, nullptr, nullptr,
                                shared.u.prefix, 4,
                                [&](int lr, int cl, float rg, float ru) __attribute__((always_inline)) {
                                    const int sl = dst_slots[lr];
                                    const std::size_t eoff =
                                        static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) +
                                        static_cast<std::size_t>(blk * 32 + cl);
                                    const std::size_t boff =
                                        static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blks) +
                                        static_cast<std::size_t>(blk);
                                    quantizeBlock32MoE1024(
                                        rocm::decode_equivalent::swigluValue(rg, ru),
                                        sc.routedQ8(), sc.routedMeta(), eoff, boff);
                                });
                        }
                    }
                }
            }
        }
        else
        {
            const WeightEncoding r_enc = toWeightEncoding(inv.routed_weight_format);
            const int n_chunks = (Fr + 15) >> 4;
            const int total_r_tiles = n_active * n_chunks;
            for (int tile = bid; tile < total_r_tiles; tile += gdim)
            {
                const int u = tile / n_chunks;
                const int nc = tile - u * n_chunks;
                const int c0 = nc * 16;
                const int c1 = (c0 + 16 < Fr) ? (c0 + 16) : Fr;
                const int eid = g_act_eid[u];
                const int count = g_act_cnt[u];
                const auto &ed = bank.experts[eid];
                for (int r0 = 0; r0 < count; r0 += 2)
                {
                    const int rc = (count - r0 < 2) ? (count - r0) : 2;
                    const int sl0 = static_cast<int>(g_act_slots[u * cap + r0]);
                    const int sl1 = (rc > 1) ? static_cast<int>(g_act_slots[u * cap + r0 + 1]) : sl0;
                    const int src_rows[2] = {sl0 / top_k, sl1 / top_k};
                    denseFloatingGateUpSwiGLU1024<2>(
                        ed.floating_gate.data, ed.floating_up.data, r_enc,
                        rc, src_rows, H, inv.hc.mixed_out, c0, c1, shared.u.prefix,
                        [&](int ri, int col, float rg, float ru) __attribute__((always_inline)) {
                            const int sl = (ri == 0) ? sl0 : sl1;
                            routed_act_fp32[static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) +
                                            static_cast<std::size_t>(col)] =
                                rocm::decode_equivalent::swigluValue(rg, ru);
                        });
                }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);

        if (sh_dn_is_quant)
        {
            const int fs_blks = Fs >> 5;
            const int total_sh_blks = live * fs_blks;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int b = bid * 32 + sg; b < total_sh_blks; b += gdim * 32)
            {
                const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                quantizeBlock32MoE1024(sh_sw_dst[eoff], sc.sharedQ8(), sc.sharedMeta(), eoff, static_cast<std::size_t>(b));
            }
            gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);
        }

        // =====================================================================
        // Phase 6a: Shared Down [H, Fs] -> UNGATED inv.shared_output
        // =====================================================================
        if (!sh_dn_is_quant)
        {
            denseFloatingProjGrid1024<2>(
                inv.shared_down_op, live, shared_act_fp32, shared.u.prefix,
                [&](int r, int c, float raw) __attribute__((always_inline)) {
                    inv.shared_output[static_cast<std::size_t>(r) * static_cast<std::size_t>(H) +
                                      static_cast<std::size_t>(c)] =
                        rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                });
        }
        else
        {
            denseMixedProjGrid1024<2>(
                inv.shared_down_op, live, nullptr, sc.sharedQ8(), sc.sharedMeta(), decoder, shared.u.prefix,
                [&](int r, int c, float raw) __attribute__((always_inline)) {
                    inv.shared_output[static_cast<std::size_t>(r) * static_cast<std::size_t>(H) +
                                      static_cast<std::size_t>(c)] =
                        rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                });
        }

        // =====================================================================
        // Phase 6b: Routed Down [H, Fr] -> inv.route_contributions (unweighted or pre-weighted)
        // =====================================================================
        const bool unweighted = inv.route_partials_unweighted;
        if constexpr (!FloatingRouted)
        {
            const int fr_blks = Fr >> 5;
            const int dn_kb = __builtin_amdgcn_readfirstlane(
                (routed_down_kb > 0) ? ((routed_down_kb > fr_blks) ? fr_blks : routed_down_kb) : 1);
            const int dn_stride = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(fr_blks, dn_kb));
            const int dn_parts = __builtin_amdgcn_readfirstlane(ceilDivSmall1024(fr_blks, dn_stride));
            if (used_fast_m1_sw)
            {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                const int total_sw_blks = n_active * fr_blks;
                const std::size_t lds_q8_bytes =
                    align64(static_cast<std::size_t>(n_active) * static_cast<std::size_t>(Fr));
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(shared.u.prefix);
                auto *lds_q8 = reinterpret_cast<std::int8_t *>(lds_raw);
                auto *lds_meta = reinterpret_cast<float2 *>(lds_raw + lds_q8_bytes);
                const float *sw_scratch = fast_cb::uniformPtr(sc.hc.hcDownPartials());
                const int sg = tid >> 5;
                const int wl = tid & 31;
                for (int b = sg; b < total_sw_blks; b += 32)
                {
                    const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float sw = __uint_as_float(fast_cb::loadG32<false>(sw_scratch + eoff));
                    float mx = fabsf(sw);
                    mx = fmaxf(mx, swizzleXorFloat1024<16>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<8>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<4>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<2>(mx));
                    mx = fmaxf(mx, swizzleXorFloat1024<1>(mx));
                    const float d = fastCanonicalQ8Scale(mx);
                    const int qv = rocm::decode_equivalent::quantizeQ8FromScale(sw, d);
                    lds_q8[eoff] = static_cast<std::int8_t>(qv);
                    if (wl == 0)
                        lds_meta[b] = make_float2(d, 0.0f);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                int gd_loc = gdim;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+s"(gd_loc));
#endif
                const int c0 = __builtin_amdgcn_readfirstlane((bid * H) / gd_loc);
                const int c1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / gd_loc);
                const int nc = c1 - c0;
#if defined(__GFX9__)
                constexpr int kP6WaveW = 64;
#else
                constexpr int kP6WaveW = 32;
#endif
                const int wave_loc = tid / kP6WaveW;
                const int lane_w = tid - wave_loc * kP6WaveW;
                const int waves_cta = kThreads1024 / kP6WaveW;
                const int4 *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8);
                for (int u = wave_loc; u < n_active; u += waves_cta)
                {
                    const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                    const int sl = __builtin_amdgcn_readfirstlane(static_cast<int>(g_act_slots[u * cap]));
                    const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                        __float_as_uint(g_slot_wt[sl])));
                    const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                    const auto up_d = fast_cb::hoistUniformPlanes(ed.down, static_cast<std::uint32_t>(H));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
#endif
                    const int4 *exp_q8 = lds_q8_i4 + static_cast<std::size_t>(u) * static_cast<std::size_t>(fr_blks * 2);
                    const float2 *exp_meta = lds_meta + static_cast<std::size_t>(u) * static_cast<std::size_t>(fr_blks);
                    for (int ci = lane_w; ci < nc; ci += kP6WaveW)
                    {
                        const int col = c0 + ci;
                        float tot = 0.0f;
#pragma unroll 1
                        for (int p = 0; p < dn_parts; ++p)
                        {
                            const int b0 = p * dn_stride;
                            const int b1 = (b0 + dn_stride < fr_blks) ? (b0 + dn_stride) : fr_blks;
                            float part = 0.0f;
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const std::uint32_t lin =
                                    static_cast<std::uint32_t>(b) * up_d.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                const uint4 w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                                const uint4 w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                                const std::uint16_t sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                                const uint4 w0 = fast_cb::loadG4<true>(up_d.payload + (lin << 5u));
                                const uint4 w1 = fast_cb::loadG4<true>(up_d.payload + ((lin << 5u) | 16u));
                                const std::uint16_t sv = fast_cb::loadG16<false>(
                                    static_cast<const std::uint16_t *>(up_d.scales) + lin);
#endif
                                const int4 a0 = exp_q8[b << 1];
                                const int4 a1 = exp_q8[(b << 1) | 1];
                                int d = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(w0.x), 0);
                                d = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(w0.y), d);
                                d = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(w0.z), d);
                                d = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(w0.w), d);
                                d = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(w1.x), d);
                                d = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(w1.y), d);
                                d = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(w1.z), d);
                                d = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(w1.w), d);
                                const float term = device_native_quantised_contract::singleScaleBlock(
                                    d, __half2float(__ushort_as_half(sv)), exp_meta[b].x);
                                part = rocm_native_quantised_accumulate_rn(part, term);
                            }
                            tot = rocm_native_quantised_accumulate_rn(tot, part);
                        }
                        inv.route_contributions[static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) +
                                                static_cast<std::size_t>(col)] =
                            unweighted ? tot : rocm_native_quantised_weight_route_rn(wt, tot);
                    }
                }
            }
            else
            {
#if defined(__GFX9__)
                constexpr int kP6WaveW = 64;
#else
                constexpr int kP6WaveW = 32;
#endif
                const int waves_per_cta = kThreads1024 / kP6WaveW;
                const int total_waves = gdim * waves_per_cta;
                const int wave_loc = tid / kP6WaveW;
                const int lane_w = tid - wave_loc * kP6WaveW;
                const int wave_gid = bid * waves_per_cta + wave_loc;
                const int h_tiles = (H + kP6WaveW - 1) / kP6WaveW;
                const int routed_tiles = n_active * h_tiles;
                const int4 *rt_q8_i4 = reinterpret_cast<const int4 *>(fast_cb::uniformPtr(sc.routedQ8()));
                const float2 *rt_meta = fast_cb::uniformPtr(sc.routedMeta());
                for (int rt_tile = wave_gid; rt_tile < routed_tiles; rt_tile += total_waves)
                {
                    const int u = rt_tile / h_tiles;
                    const int ht = rt_tile - u * h_tiles;
                    const int col = ht * kP6WaveW + lane_w;
                    if (col < H)
                    {
                        const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                        const int count = __builtin_amdgcn_readfirstlane(g_act_cnt[u]);
                        const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                        const auto up_d = fast_cb::hoistUniformPlanes(ed.down, static_cast<std::uint32_t>(H));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                        const auto r_ws = fast_cb::makeSlcBufferRsrc(up_d.scales);
#endif
#pragma unroll 1
                        for (int ri = 0; ri < count; ri += 2)
                        {
                            const bool has1 = (ri + 1 < count);
                            const int sl0 = __builtin_amdgcn_readfirstlane(static_cast<int>(g_act_slots[u * cap + ri]));
                            const int sl1 = has1 ? __builtin_amdgcn_readfirstlane(static_cast<int>(g_act_slots[u * cap + ri + 1])) : sl0;
                            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll 1
                            for (int p = 0; p < dn_parts; ++p)
                            {
                                const int b0 = p * dn_stride;
                                const int b1 = (b0 + dn_stride < fr_blks) ? (b0 + dn_stride) : fr_blks;
                                float part0 = 0.0f, part1 = 0.0f;
#pragma unroll 1
                                for (int b = b0; b < b1; ++b)
                                {
                                    const std::uint32_t lin =
                                        static_cast<std::uint32_t>(b) * up_d.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                    const uint4 w0 = fast_cb::loadBufSlc4(r_wp, lin << 5u);
                                    const uint4 w1 = fast_cb::loadBufSlc4(r_wp, (lin << 5u) | 16u);
                                    const std::uint16_t sv = fast_cb::loadBufSlc16(r_ws, lin << 1u);
#else
                                    const uint4 w0 = fast_cb::loadG4<true>(up_d.payload + (lin << 5u));
                                    const uint4 w1 = fast_cb::loadG4<true>(up_d.payload + ((lin << 5u) | 16u));
                                    const std::uint16_t sv = fast_cb::loadG16<false>(
                                        static_cast<const std::uint16_t *>(up_d.scales) + lin);
#endif
                                    const float ws = __half2float(__ushort_as_half(sv));
                                    const std::size_t m0 =
                                        static_cast<std::size_t>(sl0) * static_cast<std::size_t>(fr_blks) + static_cast<std::size_t>(b);
                                    const int4 a00 = rt_q8_i4[m0 << 1], a01 = rt_q8_i4[(m0 << 1) | 1];
                                    int d0 = rocm_integer_contract::signedDot4(a00.x, static_cast<int>(w0.x), 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, static_cast<int>(w0.y), d0);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, static_cast<int>(w0.z), d0);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, static_cast<int>(w0.w), d0);
                                    d0 = rocm_integer_contract::signedDot4(a01.x, static_cast<int>(w1.x), d0);
                                    d0 = rocm_integer_contract::signedDot4(a01.y, static_cast<int>(w1.y), d0);
                                    d0 = rocm_integer_contract::signedDot4(a01.z, static_cast<int>(w1.z), d0);
                                    d0 = rocm_integer_contract::signedDot4(a01.w, static_cast<int>(w1.w), d0);
                                    part0 = rocm_native_quantised_accumulate_rn(
                                        part0, device_native_quantised_contract::singleScaleBlock(d0, ws, rt_meta[m0].x));
                                    if (has1)
                                    {
                                        const std::size_t m1 =
                                            static_cast<std::size_t>(sl1) * static_cast<std::size_t>(fr_blks) + static_cast<std::size_t>(b);
                                        const int4 a10 = rt_q8_i4[m1 << 1], a11 = rt_q8_i4[(m1 << 1) | 1];
                                        int d1 = rocm_integer_contract::signedDot4(a10.x, static_cast<int>(w0.x), 0);
                                        d1 = rocm_integer_contract::signedDot4(a10.y, static_cast<int>(w0.y), d1);
                                        d1 = rocm_integer_contract::signedDot4(a10.z, static_cast<int>(w0.z), d1);
                                        d1 = rocm_integer_contract::signedDot4(a10.w, static_cast<int>(w0.w), d1);
                                        d1 = rocm_integer_contract::signedDot4(a11.x, static_cast<int>(w1.x), d1);
                                        d1 = rocm_integer_contract::signedDot4(a11.y, static_cast<int>(w1.y), d1);
                                        d1 = rocm_integer_contract::signedDot4(a11.z, static_cast<int>(w1.z), d1);
                                        d1 = rocm_integer_contract::signedDot4(a11.w, static_cast<int>(w1.w), d1);
                                        part1 = rocm_native_quantised_accumulate_rn(
                                            part1, device_native_quantised_contract::singleScaleBlock(d1, ws, rt_meta[m1].x));
                                    }
                                }
                                tot0 = rocm_native_quantised_accumulate_rn(tot0, part0);
                                if (has1) tot1 = rocm_native_quantised_accumulate_rn(tot1, part1);
                            }
                            inv.route_contributions[static_cast<std::size_t>(sl0) * static_cast<std::size_t>(H) +
                                                    static_cast<std::size_t>(col)] =
                                unweighted ? tot0 : rocm_native_quantised_weight_route_rn(g_slot_wt[sl0], tot0);
                            if (has1)
                            {
                                inv.route_contributions[static_cast<std::size_t>(sl1) * static_cast<std::size_t>(H) +
                                                        static_cast<std::size_t>(col)] =
                                    unweighted ? tot1 : rocm_native_quantised_weight_route_rn(g_slot_wt[sl1], tot1);
                            }
                        }
                    }
                }
            }
        }
        else
        {
            const WeightEncoding r_enc = toWeightEncoding(inv.routed_weight_format);
            const int h_chunks = (H + 255) >> 8;
            const int total_dn_tiles = n_active * h_chunks;
            for (int tile = bid; tile < total_dn_tiles; tile += gdim)
            {
                const int u = tile / h_chunks;
                const int hc_i = tile - u * h_chunks;
                const int c0 = hc_i * 256;
                const int c1 = (c0 + 256 < H) ? (c0 + 256) : H;
                const int eid = g_act_eid[u];
                const int count = g_act_cnt[u];
                const auto &ed = bank.experts[eid];
                for (int r0 = 0; r0 < count; r0 += 2)
                {
                    const int rc = (count - r0 < 2) ? (count - r0) : 2;
                    const int sl0 = static_cast<int>(g_act_slots[u * cap + r0]);
                    const int sl1 = (rc > 1) ? static_cast<int>(g_act_slots[u * cap + r0 + 1]) : sl0;
                    const int slots_pair[2] = {sl0, sl1};
                    denseFloatingProjRows1024<2>(
                        ed.floating_down.data, r_enc, false,
                        rc, slots_pair, Fr, routed_act_fp32, c0, c1, shared.u.prefix,
                        [&](int ri, int col, float raw) __attribute__((always_inline)) {
                            const int sl = (ri == 0) ? sl0 : sl1;
                            inv.route_contributions[static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) +
                                                    static_cast<std::size_t>(col)] =
                                unweighted ? raw : rocm_native_quantised_weight_route_rn(g_slot_wt[sl], raw);
                        });
                }
            }
        }

        // =====================================================================
        // Phase 7: Zero all remote/unowned route_contributions slots & inactive tail rows
        // (100% disjoint from Phase 6a/6b writes -> ZERO extra grid barrier!)
        // =====================================================================
        {
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const int cap_slots = cap * top_k;
            const int live_slots = live * top_k;
            for (int slot = bid; slot < cap_slots; slot += gdim)
            {
                if (slot < live_slots && slot_loc[slot] != 0u)
                    continue;
                float *dst = inv.route_contributions + static_cast<std::size_t>(slot) * static_cast<std::size_t>(H);
                for (int col = tid; col < H; col += kThreads1024)
                    dst[col] = 0.0f;
            }
            for (int row = live + bid; row < cap; row += gdim)
            {
                float *dst = inv.shared_output + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                for (int col = tid; col < H; col += kThreads1024)
                    dst[col] = 0.0f;
            }
        }
    }
} // namespace

const void *fastMappedGroupedVerifierHCFFNShardFloatFunction(bool floating_routed) noexcept
{
    return floating_routed
        ? reinterpret_cast<const void *>(&fastMappedGroupedVerifierHCFFNFloatKernel<true>)
        : reinterpret_cast<const void *>(&fastMappedGroupedVerifierHCFFNFloatKernel<false>);
}

} // namespace llaminar2::rocm
