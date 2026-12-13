/**
 * @file ROCmMappedGroupedVerifierHCFFNBody.hip.inc
 * @brief Device implementation of the 256-thread persistent cooperative ROCm mapped-overlay
 *        Grouped Verifier (M=1..16) HC + Router + TopK + Inline Ticket + FFN megakernel.
 *
 * Uses `grouped_verifier::executeVerifierHCPrefix<-1, -1, true>` (exact 0-ULP multi-row HC
 * prefix across all 19 codebooks in 3 barriers), 1-CTA-per-row parallel exact TopK + runtime
 * route publication, inline zero-node early CPU dispatch ticket publication, and 4-wave exact
 * `fastPartition`/`fastDownRow` FFN evaluation. At `__launch_bounds__(256, 1)`, both `gfx906`
 * and `gfx1100` provide 256 VGPRs/wave for guaranteed 0B spills across all 5 codebook shards.
 */
#pragma once

#include "ROCmFastFullNativeHCFFNBody.hip.inc"
#include "ROCmMappedGroupedVerifierHCFFN.h"

namespace llaminar2::rocm::fast_full_hc_ffn
{
    inline constexpr unsigned kMgvMaxTasks = 256u; // M <= 16, top_k <= 16 => M * top_k <= 256

    /** @brief Phase-exclusive static LDS for 256-thread mapped grouped verifier megakernel. */
    struct alignas(16) FastMappedGroupedVerifierShared
    {
        FastValidatedRuntimeBank bank;
        FastIQTablesLds iq_tables;
        unsigned local_count;
        unsigned remote_count;
        union
        {
            router_native::RouterSelectionShared selection;
            struct
            {
                std::uint16_t local_row_slot[kMgvMaxTasks];
                int local_expert[kMgvMaxTasks];
                float local_weight[kMgvMaxTasks];
                std::uint16_t remote_row_slot[kMgvMaxTasks];
            } tasks;
        } phase;
    };
    static_assert(sizeof(FastMappedGroupedVerifierShared) <= 4096u);

    /** @brief Exact 8-partition FP32 router dot matching canonical K_PART=8 reduction order. */
    __device__ __forceinline__ float mgvRouterFP32_128(
        const float *hidden_row,
        const float *weight_row,
        unsigned hidden,
        unsigned lane)
    {
        const unsigned u_h = waveUniform(hidden);
        const unsigned part_cols = (u_h + 7u) >> 3u;
        float acc = 0.0f;
        if (lane < 8u)
        {
            const unsigned k0 = lane * part_cols;
            const unsigned k1 = min(k0 + part_cols, u_h);
            for (unsigned i = k0; i < k1; ++i)
                acc = fmaf(globalWeight<float>(hidden_row + i), globalWeight<float>(weight_row + i), acc);
        }
        return router_native::router_fp16_reduce_kparts8(acc);
    }

    /** @brief Exact 8-partition BF16 router dot matching canonical K_PART=8 reduction order. */
    __device__ __forceinline__ float mgvRouterBF16_128(
        const float *hidden_row,
        const std::uint16_t *weight_row,
        unsigned hidden,
        unsigned lane)
    {
        const unsigned u_h = waveUniform(hidden);
        const unsigned part_cols = (u_h + 7u) >> 3u;
        float acc = 0.0f;
        if (lane < 8u)
        {
            const unsigned k0 = lane * part_cols;
            const unsigned k1 = min(k0 + part_cols, u_h);
            for (unsigned i = k0; i < k1; ++i)
            {
                const std::uint32_t bits = static_cast<std::uint32_t>(globalWeight<std::uint16_t>(weight_row + i)) << 16u;
                const float w = __builtin_bit_cast(float, bits);
                acc = fmaf(globalWeight<float>(hidden_row + i), w, acc);
            }
        }
        return router_native::router_fp16_reduce_kparts8(acc);
    }

    /** @brief Load one row's pre-quantized Q8 blocks (`mixed_q8` + `mixed_meta`) into 48B bank-free AS3 LDS. */
    __device__ __forceinline__ void mgvLoadMixedQ8RowToLds(
        const std::int8_t *mixed_q8,
        const float2 *mixed_meta,
        unsigned row,
        unsigned H,
        unsigned tid,
        LdsPtr<FastQ8Block48> q8_lds)
    {
        const unsigned blocks = H >> 5;
        const std::size_t q8_base = std::size_t(row) * H;
        const std::size_t meta_base = std::size_t(row) * blocks;
        const auto *src4 = reinterpret_cast<const int4 *>(mixed_q8 + q8_base);
#pragma unroll 1
        for (unsigned b = tid; b < blocks; b += 256u)
        {
            const int4 lo = globalWeight<int4>(src4 + b * 2u);
            const int4 hi = globalWeight<int4>(src4 + b * 2u + 1u);
            const float2 meta = globalWeight<float2>(mixed_meta + meta_base + b);
            auto dst_i4 = reinterpret_cast<LdsPtr<RawInt4>>(&q8_lds[b].codes[0]);
            ldsStoreInt4(dst_i4, 0u, lo);
            ldsStoreInt4(dst_i4, 1u, hi);
            q8_lds[b].scale = meta.x;
            q8_lds[b].sum = static_cast<std::int32_t>(meta.y);
        }
    }

    /** @brief Publish one grouped verifier route slot (row r, slot s) to runtime & public tensors. */
    __device__ __forceinline__ void mgvPublishGroupedRouteSlot(
        LdsPtr<const FastValidatedRuntimeBank> bank,
        unsigned row,
        unsigned row_capacity,
        int slot,
        unsigned routes,
        LdsPtr<const int> selected_ids,
        LdsPtr<const float> selected_weights,
        unsigned num_experts,
        float *legacy_indices,
        float *legacy_weights,
        bool observe_histogram,
        bool intermediate_shard_runtime)
    {
        auto *runtime = asGlobal(bank->runtime);
        const int expert_id = selected_ids[slot];
        const float weight = selected_weights[slot];
        bool local_compute = false;
        int participant = -1;
        if (expert_id != -1)
        {
            if (__builtin_expect(expert_id < 0 || static_cast<unsigned>(expert_id) >= num_experts, 0))
                __builtin_trap();
            if (intermediate_shard_runtime)
            {
                if (globalWeight<std::uint8_t>(bank->local_compute_mask + expert_id) != 0u)
                {
                    local_compute = true;
                    participant = bank->participant_id;
                }
            }
            else
            {
                participant = asGlobal(bank->experts)[expert_id].owner_participant;
                local_compute =
                    (participant == bank->participant_id) &&
                    (globalWeight<std::uint8_t>(bank->local_compute_mask + expert_id) != 0u);
            }
        }
        const std::size_t linear = std::size_t(row) * routes + static_cast<std::size_t>(slot);
        if (runtime->route_expert_ids)
            asGlobal(runtime->route_expert_ids)[linear] = local_compute ? expert_id : -1;
        if (runtime->route_weights)
            asGlobal(runtime->route_weights)[linear] = local_compute ? weight : 0.0f;
        if (runtime->route_participant_ids)
            asGlobal(runtime->route_participant_ids)[linear] = participant;
        if (linear < static_cast<std::size_t>(runtime->deferred_verifier_route_capacity))
        {
            if (runtime->deferred_verifier_route_expert_ids)
                asGlobal(runtime->deferred_verifier_route_expert_ids)[linear] = expert_id;
            if (runtime->deferred_verifier_route_participant_ids)
                asGlobal(runtime->deferred_verifier_route_participant_ids)[linear] = participant;
        }
        if (row == 0u && row_capacity == 1u)
        {
            asGlobal(runtime->topk_expert_ids)[slot] = local_compute ? expert_id : -1;
            asGlobal(runtime->topk_weights)[slot] = local_compute ? weight : 0.0f;
        }
        if (legacy_indices && legacy_weights)
        {
            asGlobal(legacy_indices)[linear] = static_cast<float>(expert_id);
            asGlobal(legacy_weights)[linear] = weight;
        }
        if (observe_histogram && expert_id >= 0)
        {
            std::uint64_t *hist_sel = bank->hist_selected;
            if (hist_sel)
            {
                __hip_atomic_fetch_add(
                    asGlobal(reinterpret_cast<unsigned long long *>(hist_sel + expert_id)),
                    1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            if (local_compute)
            {
                std::uint64_t *hist_loc = bank->hist_local;
                if (hist_loc)
                {
                    __hip_atomic_fetch_add(
                        asGlobal(reinterpret_cast<unsigned long long *>(hist_loc + expert_id)),
                        1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }
    }

    /** @brief Acquire and validate execution bank for either IntermediateShard or CompleteExpert runtime. */
    __device__ __forceinline__ void mgvAcquireRuntimeBank(
        LdsPtr<FastValidatedRuntimeBank> dst,
        DeviceMoELayerRuntimeView *rt,
        unsigned experts,
        unsigned routes,
        bool observe,
        bool intermediate_shard_runtime,
        const DeviceMoEIntermediateShardBinding &original,
        unsigned lane)
    {
        if (intermediate_shard_runtime)
        {
            fastAcquireValidatedBank(dst, rt, experts, routes, observe, original, lane);
            return;
        }
        auto *u_rt = waveUniform(rt);
        if (!u_rt) __builtin_trap();
        const std::uint32_t bank_idx = waveUniform(router_native::runtime_require_decode_execution_bank(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(u_rt)));
        const DeviceMoEPlacementBankView *banks = waveUniform(router_native::runtime_placement_banks(
            reinterpret_cast<const DeviceMoELayerRuntimeView *>(u_rt)));
        if (!banks) __builtin_trap();
        const auto *bank_g = asGlobal(banks + bank_idx);
        const std::uint32_t bank_experts = waveUniform(bank_g->expert_count);
        if (bank_experts != experts) __builtin_trap();

        std::uint64_t *h_sel = nullptr;
        std::uint64_t *h_loc = nullptr;
        if (observe)
        {
            h_sel = u_rt->decode_histogram;
            h_loc = u_rt->decode_local_histogram;
            auto *hist_banks = waveUniform(asGlobal(u_rt)->runtime_histogram_banks);
            const std::uint32_t *hist_active = waveUniform(asGlobal(u_rt)->runtime_histogram_active_bank);
            if (hist_banks || hist_active)
            {
                if (__builtin_expect(!hist_banks || !hist_active, 0)) __builtin_trap();
                const std::uint32_t state = waveUniform(*asGlobal(hist_active));
                if (!llaminar2::moe_runtime_abi::validHistogramWriterState(state)) __builtin_trap();
                if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
                {
                    h_sel = nullptr;
                    h_loc = nullptr;
                }
                else
                {
                    auto &writer = asGlobal(hist_banks)[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                    h_sel = waveUniform(writer.selected[0]);
                    h_loc = waveUniform(writer.local[0]);
                }
            }
        }
        const std::uint32_t participant_id = waveUniform(asGlobal(u_rt)->participant_id);
        if (lane == 0u)
        {
            dst->runtime = u_rt;
            dst->experts = banks[bank_idx].experts;
            dst->local_compute_mask = banks[bank_idx].local_compute_mask;
            dst->hist_selected = h_sel;
            dst->hist_local = h_loc;
            dst->expert_count = bank_experts;
            dst->participant_id = static_cast<int>(participant_id);
        }
    }

    /** @brief Load Gate+Up descriptors validating IntermediateShard OR CompleteExpert projection set. */
    template <std::uint8_t GateCB, bool AllowExpanded, std::uint8_t UpCB = GateCB>
    __device__ __forceinline__ FastGateUpDescPair mgvMakeGateUpDescPair(
        const DeviceMoEExpertDescriptorView *experts_table,
        const std::uint8_t *local_mask,
        unsigned expert,
        unsigned policy_parts,
        std::uint32_t execution_mask,
        unsigned reduction,
        bool intermediate_shard_runtime)
    {
        if (waveUniform(intermediate_shard_runtime))
        {
            return makeFastGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                experts_table, local_mask, expert, policy_parts, execution_mask, reduction);
        }
        FastGateUpDescPair out{};
        out.gate.parts = 1u;
        out.gate.partition_blocks = reduction >> 5;
        out.up.parts = 1u;
        out.up.partition_blocks = reduction >> 5;
        const unsigned u_exp = waveUniform(expert);
        const auto *row = waveUniform(experts_table) + u_exp;
        const std::uint8_t is_local = waveUniform(globalWeight<std::uint8_t>(waveUniform(local_mask) + u_exp));
        if (is_local == 0u) return out;
        const unsigned proj_set = waveUniform(static_cast<unsigned>(asGlobal(row)->projection_set));
        if (__builtin_expect(proj_set != static_cast<unsigned>(DeviceMoEProjectionSet::CompleteExpert), 0))
            __builtin_trap();
        const unsigned wt_fmt = waveUniform(static_cast<unsigned>(asGlobal(row)->weight_format));
        if (__builtin_expect(wt_fmt != static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised), 0))
            return out;
        out.local_native = true;
        out.gate = makeFastProjectionDesc(&row->gate, policy_parts, execution_mask, reduction);
        out.up = makeFastProjectionDesc(&row->up, policy_parts, execution_mask, reduction);
        return out;
    }

    /**
     * @brief Single-kernel 256-thread persistent cooperative ROCm mapped Grouped Verifier (M=1..16) HC+FFN megakernel.
     */
    template <std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t SharedCB, bool AllowExpanded = false,
              std::uint8_t SharedDownCB = SharedCB, std::uint8_t UpCB = GateCB>
    __global__ __launch_bounds__(256, 1) void fastMappedGroupedVerifierHCFFNKernel(
        MappedGroupedVerifierHCFFNArgs inv)
    {
        __shared__ FastMappedGroupedVerifierShared shared;
        extern __shared__ __align__(16) unsigned char dynamic_storage[];

        const unsigned tid = threadIdx.x;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned wave = waveUniform(tid >> 6);
        const unsigned lane = lane64();

        const unsigned cap = waveUniform(static_cast<unsigned>(inv.row_capacity));
        const unsigned H = waveUniform(static_cast<unsigned>(inv.hc.hidden));
        const unsigned R = waveUniform(static_cast<unsigned>(inv.hc.low_rank));
        const unsigned E = waveUniform(static_cast<unsigned>(inv.experts));
        const unsigned K = waveUniform(static_cast<unsigned>(inv.top_k));
        const unsigned F = waveUniform(static_cast<unsigned>(inv.routed_columns));
        const unsigned S = waveUniform(static_cast<unsigned>(inv.shared_columns));
        const unsigned live = waveUniform(static_cast<unsigned>(
            grouped_verifier::readLiveRows(inv.live_rows, static_cast<int>(cap))));

        std::size_t hc_tail = 0u;
        const grouped_verifier::VerifierHCScratch hc_sc = grouped_verifier::bindHCScratch(
            inv.scratch, static_cast<int>(cap), static_cast<int>(H), static_cast<int>(R), hc_tail);
        unsigned barrier_phase = 0u;

        // Scratch sub-banks after HC prefix scratch.
        auto *tail_base = static_cast<std::uint8_t *>(inv.scratch) + hc_tail;
        const std::size_t router_bytes = grouped_verifier::align64(std::size_t(cap) * E * sizeof(float));
        const std::size_t routed_gp_bytes = grouped_verifier::align64(std::size_t(cap) * K * F * sizeof(float));
        auto *router_logits_buf = reinterpret_cast<float *>(tail_base);
        auto *routed_gate_partials = reinterpret_cast<float *>(tail_base + router_bytes);
        auto *shared_gate_partials = reinterpret_cast<float *>(tail_base + router_bytes + routed_gp_bytes);

        if (tid == 0u)
        {
            shared.iq_tables.iq3s = inv.iq_tables.iq3s;
            shared.iq_tables.iq3xxs = inv.iq_tables.iq3xxs;
            shared.iq_tables.iq2s = inv.iq_tables.iq2s;
            shared.iq_tables.iq2xs = inv.iq_tables.iq2xs;
            shared.iq_tables.iq2xxs = inv.iq_tables.iq2xxs;
            shared.iq_tables.iq1s = inv.iq_tables.iq1s;
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // =====================================================================
        // Phase 0: Empty live batch (`live == 0`): zero outputs, write sentinels, wake CPU ticket!
        // =====================================================================
        if (__builtin_expect(live == 0u, 0))
        {
            const std::size_t total_rc = std::size_t(cap) * K * H;
            for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < total_rc; idx += std::size_t(gdim) * 256u)
                asGlobal(inv.route_contributions)[idx] = 0.0f;
            const std::size_t total_sh = std::size_t(cap) * H;
            for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < total_sh; idx += std::size_t(gdim) * 256u)
                asGlobal(inv.shared_output)[idx] = 0.0f;

            if (bid == 0u)
            {
                if (wave == 0u)
                {
                    auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(waveUniform(inv.runtime));
                    mgvAcquireRuntimeBank(
                        asLds<FastValidatedRuntimeBank>(&shared.bank), rt,
                        E, K, false, inv.intermediate_shard_runtime, inv.original, lane);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                auto *rt = asGlobal(shared.bank.runtime);
                const unsigned total_slots = cap * K;
                for (unsigned idx = tid; idx < total_slots; idx += 256u)
                {
                    if (rt->route_expert_ids) asGlobal(rt->route_expert_ids)[idx] = -1;
                    if (rt->route_weights) asGlobal(rt->route_weights)[idx] = 0.0f;
                    if (rt->route_participant_ids) asGlobal(rt->route_participant_ids)[idx] = -1;
                    if (idx < rt->deferred_verifier_route_capacity)
                    {
                        if (rt->deferred_verifier_route_expert_ids)
                            asGlobal(rt->deferred_verifier_route_expert_ids)[idx] = -1;
                        if (rt->deferred_verifier_route_participant_ids)
                            asGlobal(rt->deferred_verifier_route_participant_ids)[idx] = -1;
                    }
                    if (inv.router_indices && inv.router_weights_output)
                    {
                        asGlobal(inv.router_indices)[idx] = -1.0f;
                        asGlobal(inv.router_weights_output)[idx] = 0.0f;
                    }
                }
                if (cap == 1u && tid < K)
                {
                    asGlobal(rt->topk_expert_ids)[tid] = -1;
                    asGlobal(rt->topk_weights)[tid] = 0.0f;
                }
            }
            grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);
            if (inv.ticket_publish.valid())
            {
                mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                    inv.ticket_publish, 0,
                    [&]() { grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase); });
            }
            return;
        }

        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);

        // =====================================================================
        // Phase 1: Multi-row 0-ULP HC Prefix (specialized Q8_0 / IQ4_NL fast path; all-19 in compat)
        // =====================================================================
        if constexpr (GateCB == kFastDynamicCodebook || DownCB == kFastDynamicCodebook ||
                      SharedCB == kFastDynamicCodebook || SharedDownCB == kFastDynamicCodebook)
        {
            grouped_verifier::executeVerifierHCPrefix<-1, -1, true>(
                inv.hc, hc_sc, static_cast<int>(live), decoder,
                reinterpret_cast<float *>(dynamic_storage), barrier_phase);
        }
        else if constexpr (GateCB == 4u || DownCB == 4u || SharedCB == 4u)
        {
            if (waveUniform(inv.hc.hc_down.quantised.codebook_id) == 4u &&
                waveUniform(inv.hc.hc_up.quantised.codebook_id) == 4u)
            {
                grouped_verifier::executeVerifierHCPrefix<4, 4, true>(
                    inv.hc, hc_sc, static_cast<int>(live), decoder,
                    reinterpret_cast<float *>(dynamic_storage), barrier_phase);
            }
            else
            {
                grouped_verifier::executeVerifierHCPrefix<19, 19, true>(
                    inv.hc, hc_sc, static_cast<int>(live), decoder,
                    reinterpret_cast<float *>(dynamic_storage), barrier_phase);
            }
        }
        else
        {
            grouped_verifier::executeVerifierHCPrefix<19, 19, true>(
                inv.hc, hc_sc, static_cast<int>(live), decoder,
                reinterpret_cast<float *>(dynamic_storage), barrier_phase);
        }

        // =====================================================================
        // Phase 2: Multi-row Exact K_PART=8 Router across all live * E pairs (4 waves/CTA)
        // =====================================================================
        {
            const auto rwt = waveUniform(inv.router_weight_type);
            if (__builtin_expect(rwt == MappedGroupedRouterWeightType::FP16, 1))
            {
                const unsigned pair_count = H >> 1;
                auto h2_lds = asLds<std::uint32_t>(dynamic_storage);
                const std::uint32_t *mixed_h2_all = hc_sc.mixedHalf2();
                const auto *w_all = reinterpret_cast<const __half2 *>(waveUniform(inv.router_weights));
                const unsigned total_tasks = live * E;
                int cached_row = -1;
#pragma unroll 1
                for (unsigned row = 0u; row < live; ++row)
                {
                    const auto router_rows = NativeLayoutDownGeometry::rows(E, bid, gdim);
                    const unsigned nl = waveUniform(router_rows.end - router_rows.begin);
                    if (nl > 0u)
                    {
                        if (cached_row != static_cast<int>(row))
                        {
                            const std::uint32_t *src_h2 = mixed_h2_all + std::size_t(row) * pair_count;
                            for (unsigned p = tid; p < pair_count; p += 256u)
                                h2_lds[p] = globalWeight<std::uint32_t>(src_h2 + p);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            cached_row = static_cast<int>(row);
                        }
                        float *row_logits = router_logits_buf + std::size_t(row) * E;
#pragma unroll 1
                        for (unsigned task = wave; task < nl; task += 4u)
                        {
                            const unsigned expert = router_rows.begin + task;
                            const float val = fastRouter128(
                                h2_lds, w_all + std::size_t(expert) * pair_count, pair_count, lane);
                            if (lane == 0u) asGlobal(row_logits)[expert] = val;
                        }
                        if (row + 1u < live) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                (void)total_tasks;
            }
            else if (rwt == MappedGroupedRouterWeightType::FP32)
            {
                const auto *w_all = reinterpret_cast<const float *>(waveUniform(inv.router_weights));
                const unsigned total_tasks = live * E;
#pragma unroll 1
                for (unsigned task = bid * 4u + wave; task < total_tasks; task += gdim * 4u)
                {
                    const unsigned row = task / E;
                    const unsigned expert = task - row * E;
                    const float val = mgvRouterFP32_128(
                        inv.hc.mixed_out + std::size_t(row) * H,
                        w_all + std::size_t(expert) * H, H, lane);
                    if (lane == 0u) asGlobal(router_logits_buf)[task] = val;
                }
            }
            else
            {
                const auto *w_all = reinterpret_cast<const std::uint16_t *>(waveUniform(inv.router_weights));
                const unsigned total_tasks = live * E;
#pragma unroll 1
                for (unsigned task = bid * 4u + wave; task < total_tasks; task += gdim * 4u)
                {
                    const unsigned row = task / E;
                    const unsigned expert = task - row * E;
                    const float val = mgvRouterBF16_128(
                        inv.hc.mixed_out + std::size_t(row) * H,
                        w_all + std::size_t(expert) * H, H, lane);
                    if (lane == 0u) asGlobal(router_logits_buf)[task] = val;
                }
            }
        }
        grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

        // =====================================================================
        // Phase 3: Parallel 1-CTA-per-row Canonical TopK + Publish + Inline CPU Ticket
        // =====================================================================
        {
            for (unsigned row = bid; row < live; row += gdim)
            {
                if (wave == 0u)
                {
                    auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(waveUniform(inv.runtime));
                    mgvAcquireRuntimeBank(
                        asLds<FastValidatedRuntimeBank>(&shared.bank), rt,
                        E, K, inv.observe_histogram, inv.intermediate_shard_runtime, inv.original, lane);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                router_native::selectProbabilities<false, 256, false, WorkgroupJoinMemory::LDSOnly,
                    router_native::TopKTransferPolicy::RowNativeRoot,
                    router_native::SelectorIntermediateStorage::ThreadPair, true, true>(
                    router_logits_buf + std::size_t(row) * E, nullptr,
                    static_cast<int>(E), static_cast<int>(K),
                    inv.normalize_router_weights, shared.phase.selection);
                if (tid < K)
                {
                    mgvPublishGroupedRouteSlot(
                        asLds<const FastValidatedRuntimeBank>(&shared.bank),
                        row, cap, static_cast<int>(tid), K,
                        asLds<const int>(shared.phase.selection.selected_ids),
                        asLds<const float>(shared.phase.selection.selected_weights),
                        E, inv.router_indices, inv.router_weights_output, inv.observe_histogram,
                        inv.intermediate_shard_runtime);
                }
                if (row + gdim < live) workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }

            if (bid == 0u && live < cap)
            {
                auto *rt = asGlobal(shared.bank.runtime);
                const unsigned total_tail = (cap - live) * K;
                const std::size_t base_linear = std::size_t(live) * K;
                for (unsigned idx = tid; idx < total_tail; idx += 256u)
                {
                    const std::size_t linear = base_linear + idx;
                    if (rt->route_expert_ids) asGlobal(rt->route_expert_ids)[linear] = -1;
                    if (rt->route_weights) asGlobal(rt->route_weights)[linear] = 0.0f;
                    if (rt->route_participant_ids) asGlobal(rt->route_participant_ids)[linear] = -1;
                    if (linear < static_cast<std::size_t>(rt->deferred_verifier_route_capacity))
                    {
                        if (rt->deferred_verifier_route_expert_ids)
                            asGlobal(rt->deferred_verifier_route_expert_ids)[linear] = -1;
                        if (rt->deferred_verifier_route_participant_ids)
                            asGlobal(rt->deferred_verifier_route_participant_ids)[linear] = -1;
                    }
                    if (inv.router_indices && inv.router_weights_output)
                    {
                        asGlobal(inv.router_indices)[linear] = -1.0f;
                        asGlobal(inv.router_weights_output)[linear] = 0.0f;
                    }
                }
            }
        }
        grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

        // Inline zero-node early CPU dispatch ticket publication (wakes CPU BEFORE Phase 4!).
        if (inv.ticket_publish.valid())
        {
            mapped_overlay_device::cooperativePublishMappedDispatchTicket(
                inv.ticket_publish, static_cast<int>(live),
                [&]() { grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase); });
        }

        // =====================================================================
        // Phase 4: Build Compact Active Local/Remote Task Lists + 4-Wave Gate/Up/SwiGLU
        // =====================================================================
        {
            if (wave == 0u)
            {
                auto *rt = reinterpret_cast<DeviceMoELayerRuntimeView *>(waveUniform(inv.runtime));
                mgvAcquireRuntimeBank(
                    asLds<FastValidatedRuntimeBank>(&shared.bank), rt,
                    E, K, false, inv.intermediate_shard_runtime, inv.original, lane);
                if (lane == 0u)
                {
                    const auto *v_rt = reinterpret_cast<const volatile DeviceMoELayerRuntimeView *>(rt);
                    const bool use_grouped_table = (v_rt->route_expert_ids != nullptr);
                    unsigned lc = 0u, rc = 0u;
                    for (unsigned r = 0u; r < live; ++r)
                    {
                        const std::size_t row_base = std::size_t(r) * K;
                        for (unsigned s = 0u; s < K; ++s)
                        {
                            const int eid = use_grouped_table
                                ? asGlobal(v_rt->route_expert_ids)[row_base + s]
                                : v_rt->topk_expert_ids[s];
                            const std::uint16_t packed_rs = static_cast<std::uint16_t>((r << 8u) | s);
                            if (eid >= 0)
                            {
                                const float rw = use_grouped_table
                                    ? (v_rt->route_weights ? asGlobal(v_rt->route_weights)[row_base + s] : 1.0f)
                                    : v_rt->topk_weights[s];
                                shared.phase.tasks.local_row_slot[lc] = packed_rs;
                                shared.phase.tasks.local_expert[lc] = eid;
                                shared.phase.tasks.local_weight[lc] = rw;
                                ++lc;
                            }
                            else
                            {
                                shared.phase.tasks.remote_row_slot[rc] = packed_rs;
                                ++rc;
                            }
                        }
                    }
                    shared.local_count = lc;
                    shared.remote_count = rc;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        const unsigned local_count = waveUniform(shared.local_count);
        const unsigned remote_count = waveUniform(shared.remote_count);
        const unsigned blocks_h = H >> 5;
        auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
        int loaded_row = -1;

        // Phase 4a: Shared Expert Gate + Up + SwiGLU (8 cols/tile across 4 waves: 2 cols/wave)
        // Contiguous per-CTA tile chunks keep `loaded_row` resident in LDS across adjacent col tiles!
        {
            const unsigned tiles_per_row = (S + 7u) >> 3;
            const unsigned total_sh_tiles = live * tiles_per_row;
            const unsigned sh_chunk = (total_sh_tiles + gdim - 1u) / gdim;
            const unsigned sh_begin = bid * sh_chunk;
            const unsigned sh_end = min(total_sh_tiles, sh_begin + sh_chunk);
            const FastPhaseProjection s_g_rec = makeFastProjectionDescFromValue(
                inv.shared_gate, inv.shared_gate_policy.maximum, inv.execution.shared_gate, H);
            const FastPhaseProjection s_u_rec = makeFastProjectionDescFromValue(
                inv.shared_up, inv.shared_gate_policy.maximum, inv.execution.shared_gate, H);
            if constexpr (SharedCB != kFastDynamicCodebook)
            {
                if (__builtin_expect((s_g_rec.ready && waveUniform(s_g_rec.codebook) != SharedCB) ||
                                     (s_u_rec.ready && waveUniform(s_u_rec.codebook) != SharedCB), 0))
                    __builtin_trap();
            }
#pragma unroll 1
            for (unsigned tile_idx = sh_begin; tile_idx < sh_end; ++tile_idx)
            {
                const unsigned row = tile_idx / tiles_per_row;
                const unsigned col_tile = (tile_idx - row * tiles_per_row) * 8u;
                const unsigned tile_cols = min(8u, S - col_tile);
                if (loaded_row != static_cast<int>(row))
                {
                    mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, row, H, tid, q8_lds);
                    loaded_row = static_cast<int>(row);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                const unsigned wave_col = wave * 2u;
                if (wave_col < tile_cols)
                {
                    const bool paired = waveUniform((wave_col + 1u) < tile_cols);
                    float gf = 0.0f, uf = 0.0f;
                    if constexpr (SharedCB == kFastDynamicCodebook)
                    {
#pragma unroll 1
                        for (unsigned r_idx = 0u; r_idx < 2u; ++r_idx)
                        {
                            const FastPhaseProjection &rec = (r_idx == 0u) ? s_g_rec : s_u_rec;
                            const unsigned parts = waveUniform(rec.parts);
                            const unsigned width = waveUniform(rec.partition_blocks);
                            const unsigned cur_lane = threadIdx.x & 63u;
                            const unsigned cur_col = cur_lane & 1u;
                            const unsigned cur_role = (cur_lane >> 1) & 1u;
                            const unsigned cur_part = cur_lane >> 2;
                            const unsigned local_col = wave_col + cur_col;
                            float partial = 0.0f;
                            if (local_col < tile_cols && cur_role == r_idx && waveUniform(rec.ready) && cur_part < parts)
                            {
                                const unsigned bf = cur_part * width;
                                const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                                partial = fastPartitionDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col_tile + local_col, S, bf, bl, q8_lds);
                            }
                            const float folded = __builtin_expect(paired, 1)
                                ? fastFoldFourColumns(partial, parts, threadIdx.x & 63u)
                                : fastFoldStrided(partial, parts, r_idx * 2u, 4u);
                            if (r_idx == 0u) gf = folded;
                            else uf = __builtin_expect(paired, 1) ? moe_wave_contract::rowShiftNativeBits<2>(folded) : folded;
                        }
                    }
                    else
                    {
                        const unsigned col = lane & 1u;
                        const unsigned role = (lane >> 1) & 1u;
                        const unsigned part = lane >> 2;
                        const unsigned local_col = wave_col + col;
                        const bool is_up = (role != 0u);
                        const FastPhaseProjection &rec = is_up ? s_u_rec : s_g_rec;
                        const unsigned parts = waveUniform(s_g_rec.parts);
                        const unsigned width = waveUniform(s_g_rec.partition_blocks);
                        float partial = 0.0f;
                        if (local_col < tile_cols && waveUniform(rec.ready) && part < parts)
                        {
                            const unsigned bf = part * width;
                            const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                            partial = fastPartition<SharedCB>(
                                decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout,
                                col_tile + local_col, S, bf, bl, q8_lds);
                        }
                        if (__builtin_expect(paired, 1))
                        {
                            gf = fastFoldFourColumns(partial, parts, lane);
                            uf = moe_wave_contract::rowShiftNativeBits<2>(gf);
                        }
                        else
                        {
                            gf = fastFoldStrided(partial, parts, 0u, 4u);
                            uf = fastFoldStrided(partial, parts, 2u, 4u);
                        }
                    }
                    const unsigned lane_out = threadIdx.x & 63u;
                    if (lane_out < 2u && (wave_col + lane_out) < tile_cols)
                    {
                        asGlobal(shared_gate_partials)[std::size_t(row) * S + col_tile + wave_col + lane_out] =
                            (SharedCB == kFastDynamicCodebook)
                                ? fastDynamicSwiglu(gf, uf)
                                : decode_equivalent::swigluValue(gf, uf);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }

        // Phase 4b: Compact Active Local Routed Gate + Up + SwiGLU (16 cols/tile across 4 waves: 4 cols/wave)
        // Contiguous per-CTA tile chunks keep `loaded_row` Q8 LDS resident across consecutive col tiles!
        if (local_count > 0u)
        {
            const unsigned tiles_per_task = (F + 15u) >> 4;
            const unsigned total_rt_tiles = local_count * tiles_per_task;
            const unsigned rt_chunk = (total_rt_tiles + gdim - 1u) / gdim;
            const unsigned rt_begin = bid * rt_chunk;
            const unsigned rt_end = min(total_rt_tiles, rt_begin + rt_chunk);
            auto bank = asLds<const FastValidatedRuntimeBank>(&shared.bank);
            const DeviceMoEExpertDescriptorView *experts_table = waveUniform(bank->experts);
            const std::uint8_t *local_mask = waveUniform(bank->local_compute_mask);
            const unsigned expert_count = waveUniform(bank->expert_count);
            constexpr bool kDynamicGate = (GateCB == kFastDynamicCodebook);
#pragma unroll 1
            for (unsigned tile_idx = rt_begin; tile_idx < rt_end; ++tile_idx)
            {
                const unsigned task_i = tile_idx / tiles_per_task;
                const unsigned col_tile = (tile_idx - task_i * tiles_per_task) * 16u;
                const unsigned tile_cols = min(16u, F - col_tile);
                const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[task_i]);
                const unsigned row = packed_rs >> 8u;
                const int expert = waveUniform(shared.phase.tasks.local_expert[task_i]);
                if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                    __builtin_trap();

                if (loaded_row != static_cast<int>(row))
                {
                    mgvLoadMixedQ8RowToLds(hc_sc.mixed_q8, hc_sc.mixed_meta, row, H, tid, q8_lds);
                    loaded_row = static_cast<int>(row);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                const FastGateUpDescPair pair = mgvMakeGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                    experts_table, local_mask, static_cast<unsigned>(expert),
                    inv.routed_gate_policy.maximum, inv.execution.routed_gate, H,
                    inv.intermediate_shard_runtime);
                if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0))
                {
                    if (tid < tile_cols)
                        asGlobal(routed_gate_partials)[std::size_t(task_i) * F + col_tile + tid] = 0.0f;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    continue;
                }

                const FastPhaseProjection &g_rec = pair.gate;
                const FastPhaseProjection &u_rec = pair.up;
                if constexpr (!AllowExpanded && !kDynamicGate)
                {
                    if constexpr (GateCB == UpCB)
                    {
                        if (__builtin_expect(!g_rec.ready || !u_rec.ready ||
                                             g_rec.codebook != GateCB || u_rec.codebook != GateCB, 0))
                            __builtin_trap();
                    }
                    else
                    {
                        const bool g_ok = (g_rec.codebook == GateCB || g_rec.codebook == UpCB);
                        const bool u_ok = (u_rec.codebook == GateCB || u_rec.codebook == UpCB);
                        if (__builtin_expect(!g_rec.ready || !u_rec.ready || !g_ok || !u_ok, 0))
                            __builtin_trap();
                    }
                }

                const unsigned wave_col = wave * 4u;
                if (wave_col < tile_cols)
                {
                    const unsigned row_in_wave = lane & 3u;
                    const unsigned part = lane >> 2;
                    const unsigned local_col = wave_col + row_in_wave;
                    const unsigned n = col_tile + local_col;
                    float gg = 0.0f, uu = 0.0f;
                    if constexpr (kDynamicGate)
                    {
#pragma unroll 1
                        for (unsigned role = 0u; role < 2u; ++role)
                        {
                            const FastPhaseProjection &rec = (role == 0u) ? g_rec : u_rec;
                            const unsigned cur_lane = threadIdx.x & 63u;
                            const unsigned cur_local = wave_col + (cur_lane & 3u);
                            const unsigned cur_part = cur_lane >> 2;
                            const unsigned parts = waveUniform(rec.parts);
                            float val = 0.0f;
                            if (cur_local < tile_cols && waveUniform(rec.ready) && cur_part < parts)
                            {
                                const unsigned width = waveUniform(rec.partition_blocks);
                                const unsigned bf = cur_part * width;
                                const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                                val = fastPartitionDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col_tile + cur_local, F, bf, bl, q8_lds);
                            }
                            const float folded = fastFoldFourColumns(val, parts, threadIdx.x & 63u);
                            if (role == 0u) gg = folded; else uu = folded;
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned role = 0u; role < 2u; ++role)
                        {
                            const FastPhaseProjection &rec = (role == 0u) ? g_rec : u_rec;
                            const unsigned parts = waveUniform(rec.parts);
                            float val = 0.0f;
                            if (local_col < tile_cols && waveUniform(rec.ready) && part < parts)
                            {
                                const unsigned width = waveUniform(rec.partition_blocks);
                                const unsigned bf = part * width;
                                const unsigned bl = (bf < blocks_h) ? min(blocks_h, bf + width) : bf;
                                if (__builtin_expect(rec.codebook == GateCB, 1))
                                {
                                    val = fastPartition<GateCB>(
                                        decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout,
                                        n, F, bf, bl, q8_lds);
                                }
                                else if constexpr (UpCB != GateCB)
                                {
                                    if (rec.codebook == UpCB)
                                        val = fastPartition<UpCB>(
                                            decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout,
                                            n, F, bf, bl, q8_lds);
                                    else
                                        __builtin_trap();
                                }
                                else
                                {
                                    __builtin_trap();
                                }
                            }
                            const float folded = fastFoldFourColumns(val, parts, lane);
                            if (role == 0u) gg = folded; else uu = folded;
                        }
                    }
                    const unsigned lane_out = threadIdx.x & 63u;
                    if (lane_out < 4u && (wave_col + lane_out) < tile_cols)
                    {
                        asGlobal(routed_gate_partials)[std::size_t(task_i) * F + col_tile + wave_col + lane_out] =
                            kDynamicGate ? fastDynamicSwiglu(gg, uu) : decode_equivalent::swigluValue(gg, uu);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        grouped_verifier::gridBarrier(hc_sc.bar, gdim, barrier_phase);

        // =====================================================================
        // Phase 5: Quantize Activated Gate Partials + Direct Coalesced Down + Zero Remote/Tail
        // =====================================================================
        {
            auto d_q8 = asLds<FastQ8Block48>(dynamic_storage);
            const unsigned h_tiles = (H + 255u) >> 8;
            auto bank = asLds<const FastValidatedRuntimeBank>(&shared.bank);
            const DeviceMoEExpertDescriptorView *experts_table = waveUniform(bank->experts);
            const unsigned expert_count = waveUniform(bank->expert_count);
            const bool unweighted = waveUniform(inv.route_partials_unweighted);

            // Phase 5a: Compact Active Local Routed Down (256 cols/tile across 4 waves: 64 cols/wave)
            // Contiguous per-CTA tile chunks eliminate ~10x redundant `routed_gate_partials` Q8 quantizations!
            if (local_count > 0u)
            {
                const unsigned total_dn_tiles = local_count * h_tiles;
                const unsigned dn_chunk = (total_dn_tiles + gdim - 1u) / gdim;
                const unsigned dn_begin = bid * dn_chunk;
                const unsigned dn_end = min(total_dn_tiles, dn_begin + dn_chunk);
                const unsigned f_blocks = F >> 5;
                int loaded_task = -1;
#pragma unroll 1
                for (unsigned tile_idx = dn_begin; tile_idx < dn_end; ++tile_idx)
                {
                    const unsigned task_i = tile_idx / h_tiles;
                    const unsigned col_base = (tile_idx - task_i * h_tiles) * 256u;
                    if (loaded_task != static_cast<int>(task_i))
                    {
                        const auto *gp4 = reinterpret_cast<const float4 *>(routed_gate_partials + std::size_t(task_i) * F);
                        for (unsigned quad = tid; quad < (F >> 2); quad += 256u)
                            fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8);
                        loaded_task = static_cast<int>(task_i);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    const std::uint16_t packed_rs = waveUniform(shared.phase.tasks.local_row_slot[task_i]);
                    const unsigned row = packed_rs >> 8u;
                    const unsigned slot = packed_rs & 0xFFu;
                    const int expert = waveUniform(shared.phase.tasks.local_expert[task_i]);
                    const float rw = waveUniform(shared.phase.tasks.local_weight[task_i]);
                    if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                        __builtin_trap();
                    const FastPhaseProjection rec = makeFastProjectionDesc(
                        &experts_table[static_cast<unsigned>(expert)].down,
                        inv.routed_down_policy.maximum, inv.execution.routed_down, F);
                    const unsigned col = col_base + tid;
                    if (col < H)
                    {
                        float out_val = 0.0f;
                        if (__builtin_expect(waveUniform(rec.ready), 1))
                        {
                            const std::uint8_t cb = waveUniform(rec.codebook);
                            const unsigned parts = waveUniform(rec.parts);
                            const unsigned width = waveUniform(rec.partition_blocks);
                            float val = 0.0f;
                            if constexpr (DownCB == kFastDynamicCodebook)
                            {
                                val = fastDownRowDynamicLds(
                                    cb, asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, H, f_blocks, parts, width, d_q8);
                            }
                            else if (__builtin_expect(cb == DownCB, 1))
                            {
                                val = fastDownRow<DownCB>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, H, f_blocks, parts, width, d_q8);
                            }
                            else
                            {
                                __builtin_trap();
                            }
                            out_val = unweighted ? val : device_fp32_contract::multiply(rw, val);
                        }
                        asGlobal(inv.route_contributions)[(std::size_t(row) * K + slot) * H + col] = out_val;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }

            // Phase 5b: Shared Expert Down (256 cols/tile across 4 waves)
            {
                const FastPhaseProjection rec = makeFastProjectionDescFromValue(
                    inv.shared_down, inv.shared_down_policy.maximum, inv.execution.shared_down, S);
                if constexpr (SharedDownCB != kFastDynamicCodebook)
                {
                    if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != SharedDownCB, 0))
                        __builtin_trap();
                }
                const unsigned total_sh_dn_tiles = live * h_tiles;
                const unsigned sh_dn_chunk = (total_sh_dn_tiles + gdim - 1u) / gdim;
                const unsigned sh_dn_begin = bid * sh_dn_chunk;
                const unsigned sh_dn_end = min(total_sh_dn_tiles, sh_dn_begin + sh_dn_chunk);
                const unsigned s_blocks = S >> 5;
                int loaded_sh_row = -1;
#pragma unroll 1
                for (unsigned tile_idx = sh_dn_begin; tile_idx < sh_dn_end; ++tile_idx)
                {
                    const unsigned row = tile_idx / h_tiles;
                    const unsigned col_base = (tile_idx - row * h_tiles) * 256u;
                    if (loaded_sh_row != static_cast<int>(row))
                    {
                        const auto *gp4 = reinterpret_cast<const float4 *>(shared_gate_partials + std::size_t(row) * S);
                        for (unsigned quad = tid; quad < (S >> 2); quad += 256u)
                            fastQuantizeFourLds(globalWeight<float4>(gp4 + quad), quad, d_q8);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        loaded_sh_row = static_cast<int>(row);
                    }
                    const unsigned col = col_base + tid;
                    if (col < H)
                    {
                        float out_val = 0.0f;
                        if (__builtin_expect(waveUniform(rec.ready), 1))
                        {
                            if constexpr (SharedDownCB == kFastDynamicCodebook)
                            {
                                out_val = fastDownRowDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&shared.iq_tables),
                                    waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, H, s_blocks, waveUniform(rec.parts), waveUniform(rec.partition_blocks), d_q8);
                            }
                            else
                            {
                                out_val = fastDownRow<SharedDownCB>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, H, s_blocks, waveUniform(rec.parts), waveUniform(rec.partition_blocks), d_q8);
                            }
                        }
                        asGlobal(inv.shared_output)[std::size_t(row) * H + col] = out_val;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }

            // Phase 5c: Zero remote slots (`route_contributions`) and inactive tail rows (`live..cap-1`)
            if (remote_count > 0u)
            {
                const std::size_t total_rem_elems = std::size_t(remote_count) * H;
                for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < total_rem_elems; idx += std::size_t(gdim) * 256u)
                {
                    const unsigned rem_i = static_cast<unsigned>(idx / H);
                    const unsigned col = static_cast<unsigned>(idx - std::size_t(rem_i) * H);
                    const std::uint16_t packed_rs = shared.phase.tasks.remote_row_slot[rem_i];
                    const unsigned row = packed_rs >> 8u;
                    const unsigned slot = packed_rs & 0xFFu;
                    asGlobal(inv.route_contributions)[(std::size_t(row) * K + slot) * H + col] = 0.0f;
                }
            }
            if (live < cap)
            {
                const std::size_t tail_rc_base = std::size_t(live) * K * H;
                const std::size_t tail_rc_elems = std::size_t(cap - live) * K * H;
                for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < tail_rc_elems; idx += std::size_t(gdim) * 256u)
                    asGlobal(inv.route_contributions)[tail_rc_base + idx] = 0.0f;
                const std::size_t tail_sh_base = std::size_t(live) * H;
                const std::size_t tail_sh_elems = std::size_t(cap - live) * H;
                for (std::size_t idx = std::size_t(bid) * 256u + tid; idx < tail_sh_elems; idx += std::size_t(gdim) * 256u)
                    asGlobal(inv.shared_output)[tail_sh_base + idx] = 0.0f;
            }
        }
    }

} // namespace llaminar2::rocm::fast_full_hc_ffn
