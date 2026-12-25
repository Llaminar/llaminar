    // =========================================================================
    // Phase 7a: Routed SwiGLU + SingleQ8 + A_sum over ONLY exact total_active_tokens
    // =========================================================================
    __device__ __forceinline__ void phase7aRoutedSwiGLUQ8Sum(
        const PrefillHCFFNInvocation &inv,
        int total_active_tokens,
        const float *__restrict__ gate_out,
        const float *__restrict__ up_out,
        int8_t *__restrict__ act_q8,
        float *__restrict__ act_scales,
        std::int32_t *__restrict__ act_sums)
    {
        if (total_active_tokens <= 0) return;
        const int tid = freshTid();
        const int Fr = inv.routed_intermediate;
        const int bpr = Fr >> 5;
        const int total_blocks = total_active_tokens * bpr;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk = c * 8 + sg;
            if (blk >= total_blocks) continue;
            const int tok = blk / bpr;
            const int b = blk - tok * bpr;
            const int col = b * 32 + lane;
            const std::size_t off = static_cast<std::size_t>(tok) * Fr + col;
            const float g = gate_out[off];
            const float u = up_out[off];
            const float val = (g / (1.0f + __expf(-g))) * u;
            quantizeSubgroup32(val, act_q8, act_scales, act_sums, off, static_cast<std::size_t>(tok) * bpr + b);
        }
    }


    // =========================================================================
    // Phase 9: Deterministic 1-CTA-per-Row RouteFold (0..top_k-1) + SharedGateAdd
    //   2-way prefetched non-temporal loads preserving exact 0..top_k-1 add order!
    // =========================================================================
    __device__ __forceinline__ void phase9FoldAndSharedGateAdd(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        const uint8_t *__restrict__ local_mask,
        const float *__restrict__ shared_gate_sc)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const int tid = freshTid();
        const int H = inv.hidden;
        const int vh = H >> 2;
        const int top_k = inv.top_k;
        const int total_rows = inv.row_capacity;
        const f32x4 zero_v{0.0f, 0.0f, 0.0f, 0.0f};
        const auto *rp4 = reinterpret_cast<const f32x4 *>(inv.route_partials);
        const std::size_t vh_sz = static_cast<std::size_t>(vh);

        // Fast Wave64 10-wide burst NT fold when every (row, k) slot is locally owned (all_local):
        // 64 float4s = 256 floats/chunk -> zero wasted threads on H=2560 (10 chunks/row), 760 GB/s on MI50!
        const auto *ctrl_p9 = reinterpret_cast<const std::int32_t *>(
            static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
        const bool all_local = (!local_mask) || (__builtin_amdgcn_readfirstlane(ctrl_p9[3]) == live_rows * top_k);
        if (top_k == 10 && all_local && (vh & 63) == 0)
        {
            const int chunks_per_row = vh >> 6;
            const int live_tasks = live_rows * chunks_per_row;
            const int total_tasks = total_rows * chunks_per_row;
            const int wave = tid >> 6;
            const int lane = tid & 63;
            auto *sh4_all = reinterpret_cast<f32x4 *>(inv.shared_output);
            auto *rt4_all = inv.routed_out ? reinterpret_cast<f32x4 *>(inv.routed_out) : nullptr;
            auto *cb4_all = reinterpret_cast<f32x4 *>(inv.combined_out);

            #pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x) * 4 + wave; task < total_tasks; task += static_cast<int>(gridDim.x) * 4)
            {
                const int row = task / chunks_per_row;
                const int ch = task - row * chunks_per_row;
                const std::size_t i = static_cast<std::size_t>(ch * 64 + lane);
                const std::size_t row_off4 = static_cast<std::size_t>(row) * vh_sz + i;
                if (task >= live_tasks)
                {
                    if (rt4_all)
                    {
                        __builtin_nontemporal_store(zero_v, &sh4_all[row_off4]);
                        __builtin_nontemporal_store(zero_v, &rt4_all[row_off4]);
                    }
                    __builtin_nontemporal_store(zero_v, &cb4_all[row_off4]);
                    continue;
                }
                const float gate = 1.0f / (1.0f + __expf(-shared_gate_sc[row]));
                const std::size_t sb = static_cast<std::size_t>(row) * 10u;
                auto add4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> f32x4 {
                    return f32x4{
                        device_fp32_contract::add(a[0], b[0]),
                        device_fp32_contract::add(a[1], b[1]),
                        device_fp32_contract::add(a[2], b[2]),
                        device_fp32_contract::add(a[3], b[3])};
                };
                f32x4 rsum;
                f32x4 sv;
                if (inv.route_partials_internal_fp16)
                {
                    // Unweighted FP16 route_partials (50% less HBM reads + wave-uniform SGPR rw0..rw9 + exact 0..9 FP32 fold!)
                    const auto *rp_h4 = reinterpret_cast<const std::uint64_t *>(inv.route_partials);
                    const float *rw_row = inv.routing_weights_out + sb;
                    auto readfirstlaneF32 = [](float v) __attribute__((always_inline)) -> float {
                        return __uint_as_float(static_cast<std::uint32_t>(
                            __builtin_amdgcn_readfirstlane(static_cast<int>(__float_as_uint(v)))));
                    };
                    const float rw0 = readfirstlaneF32(rw_row[0]);
                    const float rw1 = readfirstlaneF32(rw_row[1]);
                    const float rw2 = readfirstlaneF32(rw_row[2]);
                    const float rw3 = readfirstlaneF32(rw_row[3]);
                    const float rw4 = readfirstlaneF32(rw_row[4]);
                    const float rw5 = readfirstlaneF32(rw_row[5]);
                    const float rw6 = readfirstlaneF32(rw_row[6]);
                    const float rw7 = readfirstlaneF32(rw_row[7]);
                    const float rw8 = readfirstlaneF32(rw_row[8]);
                    const float rw9 = readfirstlaneF32(rw_row[9]);
                    const std::uint64_t h0 = __builtin_nontemporal_load(&rp_h4[(sb + 0u) * vh_sz + i]);
                    const std::uint64_t h1 = __builtin_nontemporal_load(&rp_h4[(sb + 1u) * vh_sz + i]);
                    const std::uint64_t h2 = __builtin_nontemporal_load(&rp_h4[(sb + 2u) * vh_sz + i]);
                    const std::uint64_t h3 = __builtin_nontemporal_load(&rp_h4[(sb + 3u) * vh_sz + i]);
                    const std::uint64_t h4 = __builtin_nontemporal_load(&rp_h4[(sb + 4u) * vh_sz + i]);
                    const std::uint64_t h5 = __builtin_nontemporal_load(&rp_h4[(sb + 5u) * vh_sz + i]);
                    const std::uint64_t h6 = __builtin_nontemporal_load(&rp_h4[(sb + 6u) * vh_sz + i]);
                    const std::uint64_t h7 = __builtin_nontemporal_load(&rp_h4[(sb + 7u) * vh_sz + i]);
                    const std::uint64_t h8 = __builtin_nontemporal_load(&rp_h4[(sb + 8u) * vh_sz + i]);
                    const std::uint64_t h9 = __builtin_nontemporal_load(&rp_h4[(sb + 9u) * vh_sz + i]);
                    sv = __builtin_nontemporal_load(&sh4_all[row_off4]);
                    auto unpackMul4 = [](std::uint64_t h, float w) __attribute__((always_inline)) -> f32x4 {
                        const std::uint32_t lo_u = static_cast<std::uint32_t>(h);
                        const std::uint32_t hi_u = static_cast<std::uint32_t>(h >> 32);
                        __half2 hlo, hhi;
                        std::memcpy(&hlo, &lo_u, sizeof(hlo));
                        std::memcpy(&hhi, &hi_u, sizeof(hhi));
                        const float2 flo = __half22float2(hlo);
                        const float2 fhi = __half22float2(hhi);
                        return f32x4{
                            device_fp32_contract::multiply(flo.x, w),
                            device_fp32_contract::multiply(flo.y, w),
                            device_fp32_contract::multiply(fhi.x, w),
                            device_fp32_contract::multiply(fhi.y, w)};
                    };
                    rsum = unpackMul4(h0, rw0);
                    rsum = add4(rsum, unpackMul4(h1, rw1));
                    rsum = add4(rsum, unpackMul4(h2, rw2));
                    rsum = add4(rsum, unpackMul4(h3, rw3));
                    rsum = add4(rsum, unpackMul4(h4, rw4));
                    rsum = add4(rsum, unpackMul4(h5, rw5));
                    rsum = add4(rsum, unpackMul4(h6, rw6));
                    rsum = add4(rsum, unpackMul4(h7, rw7));
                    rsum = add4(rsum, unpackMul4(h8, rw8));
                    rsum = add4(rsum, unpackMul4(h9, rw9));
                }
                else if (live_rows > 128)
                {
                    // C1 (M=512): Burst-issue all 10 route_partials + shared_output NT loads before deterministic 0..9 add chain (0-ULP!).
                    const f32x4 v0 = __builtin_nontemporal_load(&rp4[(sb + 0u) * vh_sz + i]);
                    const f32x4 v1 = __builtin_nontemporal_load(&rp4[(sb + 1u) * vh_sz + i]);
                    const f32x4 v2 = __builtin_nontemporal_load(&rp4[(sb + 2u) * vh_sz + i]);
                    const f32x4 v3 = __builtin_nontemporal_load(&rp4[(sb + 3u) * vh_sz + i]);
                    const f32x4 v4 = __builtin_nontemporal_load(&rp4[(sb + 4u) * vh_sz + i]);
                    const f32x4 v5 = __builtin_nontemporal_load(&rp4[(sb + 5u) * vh_sz + i]);
                    const f32x4 v6 = __builtin_nontemporal_load(&rp4[(sb + 6u) * vh_sz + i]);
                    const f32x4 v7 = __builtin_nontemporal_load(&rp4[(sb + 7u) * vh_sz + i]);
                    const f32x4 v8 = __builtin_nontemporal_load(&rp4[(sb + 8u) * vh_sz + i]);
                    const f32x4 v9 = __builtin_nontemporal_load(&rp4[(sb + 9u) * vh_sz + i]);
                    sv = __builtin_nontemporal_load(&sh4_all[row_off4]);
                    rsum = add4(add4(add4(add4(add4(add4(add4(add4(add4(v0, v1), v2), v3), v4), v5), v6), v7), v8), v9);
                }
                else
                {
                    {
                        const f32x4 v0 = __builtin_nontemporal_load(&rp4[(sb + 0u) * vh_sz + i]);
                        const f32x4 v1 = __builtin_nontemporal_load(&rp4[(sb + 1u) * vh_sz + i]);
                        const f32x4 v2 = __builtin_nontemporal_load(&rp4[(sb + 2u) * vh_sz + i]);
                        const f32x4 v3 = __builtin_nontemporal_load(&rp4[(sb + 3u) * vh_sz + i]);
                        const f32x4 v4 = __builtin_nontemporal_load(&rp4[(sb + 4u) * vh_sz + i]);
                        rsum = add4(add4(add4(add4(v0, v1), v2), v3), v4);
                    }
                    {
                        const f32x4 v5 = __builtin_nontemporal_load(&rp4[(sb + 5u) * vh_sz + i]);
                        const f32x4 v6 = __builtin_nontemporal_load(&rp4[(sb + 6u) * vh_sz + i]);
                        const f32x4 v7 = __builtin_nontemporal_load(&rp4[(sb + 7u) * vh_sz + i]);
                        const f32x4 v8 = __builtin_nontemporal_load(&rp4[(sb + 8u) * vh_sz + i]);
                        const f32x4 v9 = __builtin_nontemporal_load(&rp4[(sb + 9u) * vh_sz + i]);
                        rsum = add4(add4(add4(add4(add4(rsum, v5), v6), v7), v8), v9);
                    }
                    sv = __builtin_nontemporal_load(&sh4_all[row_off4]);
                }
                if (rt4_all) __builtin_nontemporal_store(rsum, &rt4_all[row_off4]);
                const f32x4 gated{
                    device_fp32_contract::multiply(gate, sv[0]),
                    device_fp32_contract::multiply(gate, sv[1]),
                    device_fp32_contract::multiply(gate, sv[2]),
                    device_fp32_contract::multiply(gate, sv[3])};
                if (rt4_all) __builtin_nontemporal_store(gated, &sh4_all[row_off4]);
                __builtin_nontemporal_store(add4(rsum, gated), &cb4_all[row_off4]);
            }
            return;
        }

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < total_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t row_off = static_cast<std::size_t>(row) * H;
            auto *sh4 = reinterpret_cast<f32x4 *>(inv.shared_output + row_off);
            auto *rt4 = inv.routed_out ? reinterpret_cast<f32x4 *>(inv.routed_out + row_off) : nullptr;
            auto *cb4 = reinterpret_cast<f32x4 *>(inv.combined_out + row_off);

            if (row >= live_rows)
            {
                for (int i = tid; i < vh; i += kThreads)
                {
                    if (rt4)
                    {
                        __builtin_nontemporal_store(zero_v, &sh4[i]);
                        __builtin_nontemporal_store(zero_v, &rt4[i]);
                    }
                    __builtin_nontemporal_store(zero_v, &cb4[i]);
                }
                continue;
            }

            if (tid < top_k)
            {
                const int eid = static_cast<int>(inv.routing_indices_out[static_cast<std::size_t>(row) * top_k + tid]);
                smem.fold.eid[tid] = eid;
                smem.fold.rw[tid] = inv.routing_weights_out[static_cast<std::size_t>(row) * top_k + tid];
                smem.fold.owned[tid] = (eid >= 0 && eid < inv.num_experts && (!local_mask || local_mask[eid] != 0u)) ? 1u : 0u;
            }
            __syncthreads();

            const float gate = 1.0f / (1.0f + __expf(-shared_gate_sc[row]));
            const std::size_t slot_base = static_cast<std::size_t>(row) * top_k;
            const auto *rp_h4 = reinterpret_cast<const std::uint64_t *>(inv.route_partials);
            auto unpackMul4Gen = [](std::uint64_t h, float w) __attribute__((always_inline)) -> f32x4 {
                const std::uint32_t lo_u = static_cast<std::uint32_t>(h);
                const std::uint32_t hi_u = static_cast<std::uint32_t>(h >> 32);
                __half2 hlo, hhi;
                std::memcpy(&hlo, &lo_u, sizeof(hlo));
                std::memcpy(&hhi, &hi_u, sizeof(hhi));
                const float2 flo = __half22float2(hlo);
                const float2 fhi = __half22float2(hhi);
                return f32x4{
                    device_fp32_contract::multiply(flo.x, w),
                    device_fp32_contract::multiply(flo.y, w),
                    device_fp32_contract::multiply(fhi.x, w),
                    device_fp32_contract::multiply(fhi.y, w)};
            };

            #pragma unroll 1
            for (int i = tid; i < vh; i += kThreads)
            {
                f32x4 rsum = zero_v;
                if (inv.route_partials_internal_fp16)
                {
                    #pragma unroll 1
                    for (int k = 0; k < top_k; ++k)
                    {
                        if (smem.fold.owned[k] != 0u)
                        {
                            const std::uint64_t h = __builtin_nontemporal_load(&rp_h4[(slot_base + static_cast<std::size_t>(k)) * vh_sz + static_cast<std::size_t>(i)]);
                            const f32x4 v = unpackMul4Gen(h, smem.fold.rw[k]);
                            rsum[0] = device_fp32_contract::add(rsum[0], v[0]);
                            rsum[1] = device_fp32_contract::add(rsum[1], v[1]);
                            rsum[2] = device_fp32_contract::add(rsum[2], v[2]);
                            rsum[3] = device_fp32_contract::add(rsum[3], v[3]);
                        }
                    }
                }
                else
                {
                    int k = 0;
                    #pragma unroll 1
                    for (; k + 1 < top_k; k += 2)
                    {
                        const bool o0 = (smem.fold.owned[k] != 0u);
                        const bool o1 = (smem.fold.owned[k + 1] != 0u);
                        const f32x4 v0 = o0 ? __builtin_nontemporal_load(&rp4[(slot_base + static_cast<std::size_t>(k)) * vh_sz + static_cast<std::size_t>(i)]) : zero_v;
                        const f32x4 v1 = o1 ? __builtin_nontemporal_load(&rp4[(slot_base + static_cast<std::size_t>(k + 1)) * vh_sz + static_cast<std::size_t>(i)]) : zero_v;
                        if (o0)
                        {
                            rsum[0] = device_fp32_contract::add(rsum[0], v0[0]);
                            rsum[1] = device_fp32_contract::add(rsum[1], v0[1]);
                            rsum[2] = device_fp32_contract::add(rsum[2], v0[2]);
                            rsum[3] = device_fp32_contract::add(rsum[3], v0[3]);
                        }
                        if (o1)
                        {
                            rsum[0] = device_fp32_contract::add(rsum[0], v1[0]);
                            rsum[1] = device_fp32_contract::add(rsum[1], v1[1]);
                            rsum[2] = device_fp32_contract::add(rsum[2], v1[2]);
                            rsum[3] = device_fp32_contract::add(rsum[3], v1[3]);
                        }
                    }
                    if (k < top_k && smem.fold.owned[k] != 0u)
                    {
                        const f32x4 v0 = __builtin_nontemporal_load(&rp4[(slot_base + static_cast<std::size_t>(k)) * vh_sz + static_cast<std::size_t>(i)]);
                        rsum[0] = device_fp32_contract::add(rsum[0], v0[0]);
                        rsum[1] = device_fp32_contract::add(rsum[1], v0[1]);
                        rsum[2] = device_fp32_contract::add(rsum[2], v0[2]);
                        rsum[3] = device_fp32_contract::add(rsum[3], v0[3]);
                    }
                }
                if (rt4) __builtin_nontemporal_store(rsum, &rt4[i]);
                const f32x4 sv = sh4[i];
                const f32x4 gated{
                    device_fp32_contract::multiply(gate, sv[0]),
                    device_fp32_contract::multiply(gate, sv[1]),
                    device_fp32_contract::multiply(gate, sv[2]),
                    device_fp32_contract::multiply(gate, sv[3])};
                if (rt4) __builtin_nontemporal_store(gated, &sh4[i]);
                rsum[0] = device_fp32_contract::add(rsum[0], gated[0]);
                rsum[1] = device_fp32_contract::add(rsum[1], gated[1]);
                rsum[2] = device_fp32_contract::add(rsum[2], gated[2]);
                rsum[3] = device_fp32_contract::add(rsum[3], gated[3]);
                __builtin_nontemporal_store(rsum, &cb4[i]);
            }
            __syncthreads();
        }
    }

    /** @brief Resolve the active placement bank from DeviceMoELayerRuntime (static or overlay epoch ticket). */
    __device__ __forceinline__ const DeviceMoEPlacementBank *resolveRuntimePlacementBank(
        const DeviceMoELayerRuntime *runtime) noexcept
    {
        if (!runtime) return nullptr;
        if (!runtime->overlay_epoch_ticket)
        {
            const std::uint32_t b = runtime->active_bank;
            return (b <= 1u) ? &runtime->banks[b] : nullptr;
        }
        const std::uint64_t selector = runtime->overlay_epoch_ticket->selector;
        const std::uint32_t bank = static_cast<std::uint32_t>(selector & 1u);
        if (runtime->current_batch_llep_transient_bank_active != 0u)
        {
            const std::uint32_t tb = runtime->active_bank;
            return (tb <= 1u) ? &runtime->banks[tb] : nullptr;
        }
        const DeviceMoEPlacementBank *durable = runtime->overlay_placement_banks
            ? runtime->overlay_placement_banks : runtime->banks;
        return &durable[bank];
    }

    /** @brief Publish device runtime route assignment/weights for mapped continuation reducers. */
    __device__ __forceinline__ void phase4bPublishMappedRuntimeRoutes(
        const PrefillHCFFNInvocation &inv,
        int live_rows) noexcept
    {
        DeviceMoELayerRuntime *rt = inv.runtime_layer;
        if (!rt)
            return;
        const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(rt);
        const unsigned total_slots = static_cast<unsigned>(inv.row_capacity * inv.top_k);
        const unsigned live_slots = static_cast<unsigned>(live_rows * inv.top_k);
        const unsigned global_tid =
            static_cast<unsigned>(blockIdx.x) * static_cast<unsigned>(kThreads) +
            static_cast<unsigned>(freshTid());
        const unsigned global_stride =
            static_cast<unsigned>(gridDim.x) * static_cast<unsigned>(kThreads);

        for (unsigned slot = global_tid; slot < total_slots; slot += global_stride)
        {
            if (slot >= live_slots || !bank)
            {
                if (rt->route_expert_ids) rt->route_expert_ids[slot] = -1;
                if (rt->route_weights) rt->route_weights[slot] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[slot] = -1;
                continue;
            }
            const int eid = static_cast<int>(inv.routing_indices_out[slot]);
            const float w = inv.routing_weights_out[slot];
            int participant_id = -1;
            bool local_ok = false;
            if (eid >= 0 && eid < inv.num_experts)
            {
                if (inv.mapped_intermediate_shard_runtime)
                {
                    const auto sel = selectMoEIntermediateShardRow(
                        rt->intermediate_shard, *bank, eid, static_cast<int>(rt->participant_id));
                    participant_id = sel.participant;
                    local_ok = (sel.disposition == MoEIntermediateShardRowDisposition::Local);
                }
                else
                {
                    participant_id = bank->experts[eid].owner_participant;
                    local_ok = (participant_id == static_cast<int>(rt->participant_id)) &&
                               (bank->local_compute_mask[eid] != 0u);
                }
            }
            if (rt->route_expert_ids) rt->route_expert_ids[slot] = eid;
            if (rt->route_weights) rt->route_weights[slot] = local_ok ? w : 0.0f;
            if (rt->route_participant_ids) rt->route_participant_ids[slot] = participant_id;
        }
    }

    /** @brief Zero unowned/remote route_partials slots and inactive padded rows in mapped mode. */
    __device__ __forceinline__ void phase9MappedFinalize(
        const PrefillHCFFNInvocation &inv,
        int live_rows,
        const uint8_t *__restrict__ local_mask) noexcept
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const int tid = freshTid();
        const int vh = inv.hidden >> 2;
        auto *rp4 = reinterpret_cast<f32x4 *>(inv.route_partials);
        auto *sh4 = reinterpret_cast<f32x4 *>(inv.shared_output);
        const int total_slots = inv.row_capacity * inv.top_k;
        const int live_slots = live_rows * inv.top_k;

        for (int slot = static_cast<int>(blockIdx.x); slot < total_slots; slot += static_cast<int>(gridDim.x))
        {
            bool zero_slot = (slot >= live_slots);
            if (!zero_slot && local_mask)
            {
                const int eid = static_cast<int>(inv.routing_indices_out[slot]);
                zero_slot = (eid < 0 || eid >= inv.num_experts || local_mask[eid] == 0u);
            }
            if (!zero_slot)
                continue;
            f32x4 *dst = rp4 + static_cast<unsigned>(slot * vh);
            for (int i = tid; i < vh; i += kThreads)
                __builtin_nontemporal_store(f32x4{0.0f, 0.0f, 0.0f, 0.0f}, &dst[i]);
        }

        for (int row = live_rows + static_cast<int>(blockIdx.x);
             row < inv.row_capacity;
             row += static_cast<int>(gridDim.x))
        {
            f32x4 *dst = sh4 + static_cast<unsigned>(row * vh);
            for (int i = tid; i < vh; i += kThreads)
                __builtin_nontemporal_store(f32x4{0.0f, 0.0f, 0.0f, 0.0f}, &dst[i]);
        }
    }

    /**
     * @brief 256-thread block-parallel + LDS-coalesced CSR metadata packer for stages >= 1.
     *
     * Stage 0 runs the canonical Stage-0 begin + grant acquisition path via DispatchPackBatch;
     * stages 1..N-1 run this block-parallel inline path right after Phase 4b Top-K inside the
     * full 56-CU prefill megakernel, waking remote CPU peers before GPU Shared Down + 469 GPU
     * Routed Experts with 0 CUs stolen, 0 extra LDS bytes, coalesced 256-thread PCIe writes,
     * and 0B register spills across all 15 shards.
     */
    __device__ __forceinline__ void packDispatchMetadataPrefillInline(
        const MoEOverlayActivationDispatchPackLaunch &pack,
        PrefillHCFFNShared &smem) noexcept
    {
        auto &s = smem.disp;
        const int tid = static_cast<int>(threadIdx.x);
        auto *grant = pack.grant;
        auto *control = pack.control;
        if (!grant || !control)
            return;

        const auto failInline = [&](MoEOverlayActivationStatusCode code) noexcept {
            grant->code = static_cast<std::uint32_t>(code);
            grant->state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted);
            auto &st = control->continuation_status;
            st.code = static_cast<std::uint32_t>(code);
            st.operation = static_cast<std::uint32_t>(MoEOverlayActivationOperation::PublishDispatch);
            st.last_model_layer = pack.model_layer_index;
            __threadfence_system();
            st.state = static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Aborted);
        };

        if (tid == 0)
        {
            s.meta[0] = 0u; // ok
            s.meta[3] = 0u; // error flag
            s.meta[4] = 0u; // total_rows
            s.meta[5] = 0u; // total_entries
            s.meta[6] = static_cast<std::uint32_t>(-1); // first_row_id
            s.meta[7] = 0u; // live_rows
            if (grant->state == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active))
            {
                const std::int32_t raw_rows =
                    pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                if (__builtin_expect(raw_rows < 0 || raw_rows > pack.physical_rows, 0))
                {
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                }
                else
                {
                    s.meta[0] = 1u;
                    s.meta[7] = static_cast<std::uint32_t>(raw_rows);
                    pack.packet.entry_offsets[0] = 0;
                }
            }
        }
        __syncthreads();
        if (s.meta[0] == 0u)
            return;

        const std::uint32_t bank_index =
            static_cast<std::uint32_t>(pack.placement.ticket->selector & 1u);
        const auto *route_participants = pack.placement.banks[bank_index].route_participants;
        const int num_experts = pack.placement.expert_count;
        const bool rp_cached = (num_experts <= 512);
        if (rp_cached)
        {
            #pragma unroll 1
            for (int e = tid; e < num_experts; e += kThreads)
                s.rp[e] = route_participants[e];
        }
        __syncthreads();

        const int live_rows = static_cast<int>(s.meta[7]);
        const int top_k = pack.packet.top_k;
        const int chunk_cap = (top_k > 0 && top_k <= 16) ? 64 : ((top_k > 0) ? (1024 / top_k) : 64);

        #pragma unroll 1
        for (int row_base = 0; row_base < live_rows; row_base += chunk_cap)
        {
            const int rows_in_chunk = (row_base + chunk_cap <= live_rows) ? chunk_cap : (live_rows - row_base);
            // Pass 1: 64 threads scan 64 rows in parallel.
            if (tid < rows_in_chunk)
            {
                const int row = row_base + tid;
                std::uint16_t cnt = 0u;
                #pragma unroll 1
                for (int k = 0; k < top_k; ++k)
                {
                    const int slot = row * top_k + k;
                    const float expert_fp32 = pack.route_expert_ids_fp32[slot];
                    const float route_weight = pack.route_weights[slot];
                    if (__builtin_expect(
                            !isfinite(expert_fp32) || expert_fp32 < 0.0f ||
                                expert_fp32 >= static_cast<float>(num_experts) ||
                                truncf(expert_fp32) != expert_fp32 || !isfinite(route_weight),
                            0))
                    {
                        atomicOr(&s.meta[3], 1u);
                        break;
                    }
                    const std::int32_t expert_id = static_cast<std::int32_t>(expert_fp32);
                    const std::int32_t raw_part = rp_cached ? s.rp[expert_id] : route_participants[expert_id];
                    std::int32_t resolved_part = -1;
                    if (MoEOverlayRouteTarget::fromWord(raw_part).isCohort() &&
                        moeOverlayJointRouteWeightIsZero(route_weight))
                    {
                        resolved_part = -1;
                    }
                    else if (__builtin_expect(!pack.joint_route_target.resolve(expert_id, raw_part, &resolved_part), 0))
                    {
                        atomicOr(&s.meta[3], 1u);
                        break;
                    }
                    if (resolved_part == pack.target_participant_id)
                        ++cnt;
                }
                s.row_cnt[tid] = cnt;
            }
            __syncthreads();
            if (s.meta[3] != 0u)
            {
                if (tid == 0)
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                return;
            }

            // Prefix sum over <= 64 rows in LDS (thread 0, ~80 ns).
            if (tid == 0)
            {
                std::uint32_t r_acc = 0u;
                std::uint32_t e_acc = 0u;
                #pragma unroll 1
                for (int i = 0; i < rows_in_chunk; ++i)
                {
                    s.row_off[i] = r_acc;
                    s.ent_off[i] = e_acc;
                    const std::uint32_t c = s.row_cnt[i];
                    if (c > 0u)
                    {
                        if (s.meta[4] == 0u && r_acc == 0u)
                            s.meta[6] = static_cast<std::uint32_t>(row_base + i);
                        ++r_acc;
                        e_acc += c;
                    }
                }
                s.meta[1] = r_acc;
                s.meta[2] = e_acc;
                if (s.meta[4] + r_acc > pack.packet.row_capacity ||
                    s.meta[5] + e_acc > pack.packet.entry_capacity)
                {
                    s.meta[3] = 1u;
                }
            }
            __syncthreads();
            if (s.meta[3] != 0u)
            {
                if (tid == 0)
                    failInline(MoEOverlayActivationStatusCode::PayloadMismatch);
                return;
            }

            const std::uint32_t chunk_rows = s.meta[1];
            const std::uint32_t chunk_entries = s.meta[2];
            const std::uint32_t total_rows = s.meta[4];
            const std::uint32_t total_entries = s.meta[5];

            // Pass 2: 64 threads stage matched entries into LDS in parallel.
            if (tid < rows_in_chunk && s.row_cnt[tid] > 0u)
            {
                const int row = row_base + tid;
                const std::uint32_t r_off = s.row_off[tid];
                const std::uint32_t e_off = s.ent_off[tid];
                s.row_ids[r_off] = row;
                s.entry_offsets[r_off] = static_cast<std::int32_t>(total_entries + e_off);
                std::uint32_t m = 0u;
                #pragma unroll 1
                for (int k = 0; k < top_k; ++k)
                {
                    const int slot = row * top_k + k;
                    const std::int32_t expert_id = static_cast<std::int32_t>(pack.route_expert_ids_fp32[slot]);
                    const float route_weight = pack.route_weights[slot];
                    const std::int32_t raw_part = rp_cached ? s.rp[expert_id] : route_participants[expert_id];
                    std::int32_t resolved_part = -1;
                    if (MoEOverlayRouteTarget::fromWord(raw_part).isCohort() &&
                        moeOverlayJointRouteWeightIsZero(route_weight))
                    {
                        resolved_part = -1;
                    }
                    else
                    {
                        pack.joint_route_target.resolve(expert_id, raw_part, &resolved_part);
                    }
                    if (resolved_part == pack.target_participant_id)
                    {
                        const std::uint32_t dst = e_off + m;
                        s.expert_ids[dst] = expert_id;
                        s.route_weights[dst] = route_weight;
                        s.orig_slots[dst] = slot;
                        s.compact_slots[dst] = static_cast<std::int32_t>(
                            (total_rows + r_off) * static_cast<std::uint32_t>(top_k) + m);
                        ++m;
                    }
                }
            }
            __syncthreads();

            // Pass 3: ALL 256 threads flush LDS -> mapped PCIe in coalesced bursts!
            if (static_cast<std::uint32_t>(tid) < chunk_rows)
            {
                pack.packet.row_ids[total_rows + tid] = s.row_ids[tid];
                pack.packet.entry_offsets[total_rows + tid] = s.entry_offsets[tid];
            }
            #pragma unroll 1
            for (std::uint32_t idx = static_cast<std::uint32_t>(tid); idx < chunk_entries; idx += kThreads)
            {
                const std::uint32_t dst = total_entries + idx;
                pack.packet.expert_ids[dst] = s.expert_ids[idx];
                pack.packet.route_weights[dst] = s.route_weights[idx];
                pack.packet.original_route_slots[dst] = s.orig_slots[idx];
                pack.packet.compact_route_slots[dst] = s.compact_slots[idx];
            }
            if (tid == 0)
            {
                s.meta[4] = total_rows + chunk_rows;
                s.meta[5] = total_entries + chunk_entries;
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            const std::uint32_t compact_rows = s.meta[4];
            const std::uint32_t compact_entries = s.meta[5];
            pack.packet.entry_offsets[compact_rows] = static_cast<std::int32_t>(compact_entries);
            const std::uint64_t timeline =
                moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(pack.stage_ordinal));
            const std::uint32_t bidx = moeOverlayActivationBufferIndex(pack.stage_ordinal);
            if (__builtin_expect(timeline == 0u, 0))
            {
                failInline(MoEOverlayActivationStatusCode::StaleGeneration);
                return;
            }
            const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
                compact_rows, compact_entries, static_cast<std::uint32_t>(pack.packet.d_model));
            grant->live_rows = compact_rows;
            grant->live_entries = compact_entries;
            grant->single_row_id = (compact_rows == 1u) ? static_cast<std::int32_t>(s.meta[6]) : -1;
            control->buffers[bidx].dispatch_descriptor = {
                .digest = grant->digest,
                .timeline = timeline,
                .placement_epoch = grant->placement_epoch,
                .live_rows = compact_rows,
                .live_entries = compact_entries,
                .payload_bytes = payload_bytes,
                .stage_ordinal = pack.stage_ordinal,
                .model_layer_index = pack.model_layer_index,
            };
            grant->code = static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success);
            grant->last_published_stage = static_cast<std::int32_t>(pack.stage_ordinal);
            grant->published_payload_bytes += payload_bytes;
            grant->published_live_rows += compact_rows;
            grant->published_live_entries += compact_entries;
            ++grant->published_stage_count;
            __threadfence_system();
        }
        __syncthreads();
    }

    /** @brief Inline zero-node cooperative FP32/ExactQ8 dispatch pack + hidden copy + timeline release (stages >= 1). */
    __device__ __forceinline__ void inlinePublishPrefillDispatchBatch(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const std::int8_t *mixed_q8,
        const float *mixed_scales,
        bool skip_phase_a = false) noexcept
    {
        const auto *lanes = inv.dispatch_batch_lanes;
        const std::uint32_t lane_count = inv.dispatch_batch_lane_count;
        if (lanes == nullptr || lane_count == 0u)
            return;

        if (!skip_phase_a)
        {
            // Phase A: 256-thread block-parallel CSR metadata compaction per lane (Stage 0 grant already Active).
            #pragma unroll 1
            for (std::uint32_t li = blockIdx.x; li < lane_count; li += gridDim.x)
            {
                packDispatchMetadataPrefillInline(lanes[li].pack, smem);
            }
            prefillGridSync<14u>(inv.scratch);
        }

        // Phase B: All CTAs cooperatively copy compact (or shared-union) FP32 or 0-ULP ExactQ8 hidden rows.
        auto *s_meta = reinterpret_cast<std::uint32_t *>(&smem);
        #pragma unroll 1
        for (std::uint32_t li = 0u; li < lane_count; ++li)
        {
            const auto &pack = lanes[li].pack;
            const bool compact =
                (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows);
            if (!compact && !pack.shared_row_writer)
                continue;
            const std::uint32_t width = static_cast<std::uint32_t>(pack.packet.d_model);
            std::uint64_t lane_placement_epoch = 0u;
            const std::int32_t *lane_routes = nullptr;
            if (threadIdx.x == 0u)
            {
                if (pack.grant->state ==
                    static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active))
                {
                    s_meta[0] = 1u;
                    s_meta[1] = static_cast<std::uint32_t>(pack.grant->live_rows);
                    s_meta[2] = static_cast<std::uint32_t>(pack.grant->single_row_id);
                    const std::int32_t act_r =
                        pack.active_row_count_device ? *pack.active_row_count_device : pack.physical_rows;
                    s_meta[3] = static_cast<std::uint32_t>(act_r > 0 ? act_r : 0);
                    const bool use_q8 =
                        (mixed_q8 != nullptr && mixed_scales != nullptr && (width & 31u) == 0u &&
                         moeOverlayUsesExactQ8DispatchWire(
                             pack.prefill_wire_policy, pack.grant->graph_role, pack.physical_rows));
                    s_meta[7] = use_q8 ? 1u : 0u;
                    if (!compact)
                    {
                        lane_placement_epoch = pack.grant->placement_epoch;
                        const std::uint32_t b = static_cast<std::uint32_t>(pack.placement.ticket->selector & 1u);
                        lane_routes = pack.placement.banks[b].route_participants;
                    }
                }
                else
                {
                    s_meta[0] = 0u;
                    s_meta[1] = 0u;
                    s_meta[2] = 0u;
                    s_meta[3] = 0u;
                    s_meta[7] = 0u;
                }
            }
            __syncthreads();
            if (s_meta[0] == 0u)
                continue;
            const std::uint32_t row_limit = compact ? s_meta[1] : s_meta[3];
            const bool use_q8 = (s_meta[7] != 0u);
            const std::uint32_t vecs = width >> 2u;
            const std::uint32_t qs_u4 = width >> 4u;
            const std::uint32_t num_scales = width >> 5u;
            std::uint64_t cta_shared_hidden_bytes = 0u;

            #pragma unroll 1
            for (std::uint32_t r = blockIdx.x; r < row_limit; r += gridDim.x)
            {
                if (threadIdx.x == 0u)
                {
                    s_meta[4] = 0u;
                    s_meta[5] = 0u;
                    s_meta[6] = 0u;
                    if (compact)
                    {
                        const std::int32_t src_r = (s_meta[1] == 1u)
                            ? static_cast<std::int32_t>(s_meta[2])
                            : __hip_atomic_load(
                                  pack.packet.row_ids + r, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        s_meta[4] = 1u;
                        s_meta[5] = static_cast<std::uint32_t>(src_r);
                    }
                    else
                    {
                        if (selectMoEOverlaySharedRow(pack, lane_routes, lane_placement_epoch, static_cast<std::int32_t>(r)) ==
                            MoEOverlaySharedRowDecision::Needed)
                        {
                            s_meta[4] = 1u;
                            s_meta[5] = r;
                            s_meta[6] = 1u;
                        }
                    }
                }
                __syncthreads();
                if (s_meta[4] != 0u)
                {
                    const std::int32_t src_r = static_cast<std::int32_t>(s_meta[5]);
                    float *__restrict__ dst_row =
                        pack.packet.hidden_rows_fp32 + static_cast<std::size_t>(r) * width;
                    if (use_q8)
                    {
                        auto *__restrict__ dst_bytes = reinterpret_cast<std::uint8_t *>(dst_row);
                        const auto *__restrict__ src_qs4 = reinterpret_cast<const uint4 *>(
                            mixed_q8 + static_cast<std::size_t>(src_r) * width);
                        auto *__restrict__ dst_qs4 = reinterpret_cast<uint4 *>(dst_bytes);
#pragma unroll 1
                        for (std::uint32_t v = threadIdx.x; v < qs_u4; v += blockDim.x)
                            dst_qs4[v] = src_qs4[v];
                        const float *__restrict__ src_sc =
                            mixed_scales + static_cast<std::size_t>(src_r) * num_scales;
                        auto *__restrict__ dst_sc = reinterpret_cast<float *>(dst_bytes + width);
#pragma unroll 1
                        for (std::uint32_t s = threadIdx.x; s < num_scales; s += blockDim.x)
                            dst_sc[s] = src_sc[s];
                    }
                    else
                    {
                        const float *__restrict__ src_row =
                            pack.hidden_rows_fp32 + static_cast<std::size_t>(src_r) * width;
                        if (((width & 3u) == 0u) &&
                            (((reinterpret_cast<std::uintptr_t>(src_row) |
                               reinterpret_cast<std::uintptr_t>(dst_row)) &
                              (sizeof(float4) - 1u)) == 0u))
                        {
                            const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(src_row);
                            auto *__restrict__ d4 = reinterpret_cast<float4 *>(dst_row);
#pragma unroll 1
                            for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x)
                                d4[v] = s4[v];
                        }
                        else
                        {
#pragma unroll 1
                            for (std::uint32_t c = threadIdx.x; c < width; c += blockDim.x)
                                dst_row[c] = src_row[c];
                        }
                    }
                    if (threadIdx.x == 0u && s_meta[6] != 0u)
                    {
                        const std::size_t wire_bytes = use_q8
                            ? (static_cast<std::size_t>(width) +
                               static_cast<std::size_t>(num_scales) * sizeof(float))
                            : (static_cast<std::size_t>(width) * sizeof(float));
                        cta_shared_hidden_bytes += static_cast<std::uint64_t>(wire_bytes);
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0u && cta_shared_hidden_bytes != 0u)
            {
                atomicAdd(
                    reinterpret_cast<unsigned long long *>(&pack.grant->published_shared_hidden_bytes),
                    static_cast<unsigned long long>(cta_shared_hidden_bytes));
            }
        }

        __threadfence_system();
        prefillGridSync<15u>(inv.scratch);

        // Phase C: System-release every lane's dispatch timeline once.
        if (blockIdx.x == 0u)
        {
            __threadfence_system();
            #pragma unroll 1
            for (std::uint32_t li = threadIdx.x; li < lane_count; li += blockDim.x)
            {
                const auto &pub = lanes[li].publish;
                if (pub.signal != nullptr)
                {
                    __hip_atomic_store(
                        pub.signal, pub.value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
    }

    // =========================================================================
    // Main Persistent Cooperative Megakernel Entry Point
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk, int GateUpCB, int DownCB, int SkipHCMode = 0>
#if defined(__GFX9__)
    __global__ __launch_bounds__(
        kThreads,
        (GeneralCodebooks || (!ShortChunk && GateUpCB == 5 && DownCB == 8 && SkipHCMode == 1)) ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, GeneralCodebooks ? 1 : 2)
#endif
    void rocmRetainedPrefillHCFFNKernel(PrefillHCFFNInvocation inv)
    {
        __shared__ PrefillHCFFNShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0 && !inv.mapped_route_slots_mode)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };
        constexpr bool kAllowIQ4NLHC =
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
            (!GeneralCodebooks && GateUpCB == 4 && DownCB == 4);
#else
            false;
#endif

        if (live_rows > 0)
        {

        // Phase 1..3: HC Write + BranchRMSNorm + Down + Up + ResidualRead (or SP-HC fast skip!)
        bool p3_fused = false;
        auto runSkipHC = [&]() __attribute__((always_inline)) {
            auto *sb = static_cast<std::uint8_t *>(inv.scratch);
            auto *skip_sh_sc = reinterpret_cast<float *>(sb + inv.scratch_off[kOffSharedGateSc]);
            auto *skip_gdot = skip_sh_sc + static_cast<std::size_t>(inv.row_capacity);
            p3_fused = phaseSkipHCPrefixQuantizeMixedSumGate<GeneralCodebooks, ShortChunk, kAllowIQ4NLHC>(
                inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[kOffMixedQ8]),
                reinterpret_cast<float *>(sb + inv.scratch_off[kOffMixedScales]),
                reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffMixedSums]),
                skip_sh_sc, skip_gdot,
                reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffExpertCounts]),
                reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffCtrl]));
            prefillGridSync<3u>(inv.scratch);
        };
        auto runFullHC = [&]() __attribute__((always_inline)) {
        auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
        auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
        const bool use_fused_p3 = (!GeneralCodebooks || inv.hc_up.quantised.codebook_id == 19) && ((inv.hidden & 63) == 0);
        // Phase 1b reads FP32 hc_normalized_out for FP16/BF16 injection weights on every shard
        // (specialized and universal alike), so never suppress normalized-row publication for them.
        const bool need_norm_fp32 = !use_fused_p3 ||
            (inv.hc_injection_out != nullptr &&
             (inv.hc_injection.encoding == WeightEncoding::FP16 ||
              inv.hc_injection.encoding == WeightEncoding::BF16 ||
              (GeneralCodebooks && inv.hc_injection.encoding != WeightEncoding::Absent &&
               inv.hc_injection.encoding != WeightEncoding::FP32)));
        const int hcd_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_down.quantised.codebook_id));
        const bool pad_norm_q8 = (!GeneralCodebooks && !ShortChunk &&
            (hcd_cb == 19
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
             || hcd_cb == 4
#endif
             ) &&
            (inv.hc_injection.encoding == WeightEncoding::Absent ||
             inv.hc_injection.encoding == WeightEncoding::FP32 ||
             inv.hc_injection.encoding == WeightEncoding::NativeQuantised));
        const unsigned norm_pad_blocks = pad_norm_q8 ? 2u : 0u;
        phase1HCWriteNormQ8Inj<ShortChunk, (!GeneralCodebooks)>(
            inv, smem, live_rows,
            reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
            reinterpret_cast<float *>(sp(kOffNormScales)),
            inj_partials, inv_rms_buf, !need_norm_fp32, norm_pad_blocks * 32u);
        prefillGridSync<0u>(inv.scratch);

        // Phase 1b (zero extra barrier) + Phase 2: HC Down Split-K GEMM
        const int down_sk = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
        {
            PrefillDecoder decoder(inv.iq_tables);
            auto *norm_q8 = reinterpret_cast<int8_t *>(sp(kOffNormQ8));
            auto *norm_scales = reinterpret_cast<float *>(sp(kOffNormScales));
            const int norm_bpr_stride = ((inv.hidden * 4) >> 5) + static_cast<int>(norm_pad_blocks);
            constexpr bool kEnableQuantInj = (!GeneralCodebooks) && (GateUpCB == 19 || GateUpCB == 4);
            phase1bInjectExport<GeneralCodebooks, kEnableQuantInj>(
                inv, decoder, inj_partials, norm_q8, norm_scales, live_rows, norm_bpr_stride);
            phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                smem, decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                reinterpret_cast<float *>(sp(kOffDownPartials)),
                live_rows, inv.low_rank, inv.hidden * 4, down_sk, live_rows, 0, norm_bpr_stride);
        }
        prefillGridSync<1u>(inv.scratch);

        // Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
        phase2bDownReducePublish(
            inv,
            reinterpret_cast<const float *>(sp(kOffDownPartials)),
            live_rows, down_sk,
            reinterpret_cast<int8_t *>(sp(kOffDownP)),
            reinterpret_cast<float *>(sp(kOffDownPs)),
            reinterpret_cast<int8_t *>(sp(kOffDownR)),
            reinterpret_cast<float *>(sp(kOffDownRs)));
        prefillGridSync<2u>(inv.scratch);

        // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8 + A_sum + SharedGateDot partials
        {
            PrefillDecoder decoder(inv.iq_tables);
            p3_fused = phase3FusedHCUpReadQ8Sum<GeneralCodebooks, ShortChunk, kAllowIQ4NLHC>(inv, smem, decoder, live_rows);
        }
        prefillGridSync<3u>(inv.scratch);

        if (!p3_fused)
        {
            phase3bResidualReadQ8SumSharedGate(
                inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                reinterpret_cast<float *>(sp(kOffMixedScales)),
                reinterpret_cast<std::int32_t *>(sp(kOffMixedSums)),
                reinterpret_cast<float *>(sp(kOffSharedGateSc)),
                reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
            prefillGridSync<4u>(inv.scratch);
        }
        else if (blockIdx.x == 0u)
        {
            // Zero Overlay-B expert_counts & ctrl[0..3] after Overlay-A Phase 3 finishes (before Phase 4b sync!)
            const int ztid = freshTid();
            auto *ec = reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts));
            auto *ct = reinterpret_cast<std::int32_t *>(sp(kOffCtrl));
            for (int e = ztid; e < inv.num_experts; e += kThreads)
                ec[e] = 0;
            if (ztid < 6)
                ct[ztid] = 0;
        }
        };
        if constexpr (SkipHCMode == 2)
            runSkipHC();
        else if constexpr (SkipHCMode == 1)
            runFullHC();
        else if (__builtin_amdgcn_readfirstlane(inv.skip_hc_prefix ? 1 : 0) != 0)
            runSkipHC();
        else
            runFullHC();

        // Phase 4a: Barrier-Free Packed Router + Shared Gate + Shared Up GEMMs
        //   On C1 (M=512): 192 Router + 160 Shared(G+U) = 352 tiles -> 98% packed 2 waves (eliminates 3rd wave!)
        //   On C2 (M=83):  112 Router +  48 Shared(G+U) = 160 tiles -> 1 SINGLE WAVE!
        {
            const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
            const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                ? (inv.hidden / 32) : (inv.hidden / 16);
            const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
            const int compact_plane_stride = splitKCompactPlaneStrideRows(live_rows);
            int router_tiles = 0;
            if (rt_is_q8)
            {
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
                if constexpr (GeneralCodebooks)
                {
                    if (inv.router_weights.quantised.codebook_id != 19)
                    {
                        router_tiles = __builtin_amdgcn_readfirstlane(
                            prefill_universal::universalDenseTileCount(live_rows, inv.num_experts, router_sk));
                        PrefillDecoder decoder(inv.iq_tables);
                        phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                            smem, decoder,
                            reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                            reinterpret_cast<const float *>(sp(kOffMixedScales)),
                            inv.router_weights.quantised,
                            reinterpret_cast<float *>(sp(kOffRouterPartials)),
                            live_rows, inv.num_experts, inv.hidden, router_sk, compact_plane_stride, 0);
                    }
                    else
                    {
                        const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                        const int nTiles = __builtin_amdgcn_readfirstlane(q8NTiles<ShortChunk>(inv.num_experts));
                        router_tiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * router_sk);
                        phaseQ8GemmDispatch<ShortChunk>(
                            smem,
                            reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                            reinterpret_cast<const float *>(sp(kOffMixedScales)),
                            inv.router_weights.quantised,
                            reinterpret_cast<float *>(sp(kOffRouterPartials)),
                            live_rows, inv.num_experts, inv.hidden, router_sk, 0, router_tiles, compact_plane_stride);
                    }
                }
                else
#endif
                {
                    const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                    const int nTiles = __builtin_amdgcn_readfirstlane(q8NTiles<ShortChunk>(inv.num_experts));
                    router_tiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * router_sk);
                    phaseQ8GemmDispatch<ShortChunk>(
                        smem,
                        reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                        reinterpret_cast<const float *>(sp(kOffMixedScales)),
                        inv.router_weights.quantised,
                        reinterpret_cast<float *>(sp(kOffRouterPartials)),
                        live_rows, inv.num_experts, inv.hidden, router_sk, 0, router_tiles, compact_plane_stride);
                }
            }
            else
            {
                router_tiles = __builtin_amdgcn_readfirstlane(
                    ((live_rows + 63) >> 6) * ((inv.num_experts + 63) >> 6) * router_sk);
                phase4aRouterGemm(
                    inv, smem, live_rows, router_sk,
                    reinterpret_cast<float *>(sp(kOffRouterPartials)));
            }

            bool sh_q6k_short = false;
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K
            if constexpr (!GeneralCodebooks && ShortChunk)
            {
                static_assert((offsetof(DeviceNativeQuantisedMatrixDesc, codebook_id) % 4u) == 0u);
                std::uint32_t g_word = 0u, u_word = 0u;
                std::memcpy(&g_word, &inv.shared_gate.quantised.codebook_id, sizeof(g_word));
                std::memcpy(&u_word, &inv.shared_up.quantised.codebook_id, sizeof(u_word));
                const std::uint32_t g_cb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(g_word))) & 0xFFu;
                const std::uint32_t u_cb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u_word))) & 0xFFu;
                sh_q6k_short = (g_cb == 8u && u_cb == 8u);
            }
#endif
            const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5, inv.shared_intermediate, sh_q6k_short);
            if constexpr (!GeneralCodebooks)
            {
                const int m_tiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                // CU-balanced ShGU mapping for LongChunk FP16 router overflow:
                // When router_tiles leaves ov = router_tiles % gdim CUs running 4 Router tiles
                // instead of 3 (at 3 CTAs/CU), exempt all 3 CTAs on those ov CUs from ShGU so
                // every CU runs either (4 Router + 0 ShGU) or (3 Router + 3 ShGU) with 0 stragglers!
                int sh_custom_bid = -1;
                int sh_custom_gdim = -1;
                int tile_cursor = router_tiles;
                bool use_packed_shgu = false;
                if constexpr (!ShortChunk)
                {
                    const int gdim = __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x));
                    const int sg_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_gate.quantised.codebook_id));
                    const int su_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.shared_up.quantised.codebook_id));
                    const int n_tail = __builtin_amdgcn_readfirstlane(inv.shared_intermediate & 63);
                    use_packed_shgu = (sg_cb == 19 && su_cb == 19 && n_tail > 0 && n_tail <= 32);
                    const bool sh_bal_cb = ((sg_cb == 19 || sg_cb == 8) && (su_cb == 19 || su_cb == 8));
                    const int sh_nt_tot = use_packed_shgu
                        ? __builtin_amdgcn_readfirstlane(2 * (inv.shared_intermediate >> 6) + 1)
                        : __builtin_amdgcn_readfirstlane(2 * ((inv.shared_intermediate + 63) >> 6));
                    const int sh_tot = __builtin_amdgcn_readfirstlane(m_tiles * sh_nt_tot * sh_sk);
                    const int ov = __builtin_amdgcn_readfirstlane(router_tiles % gdim);
                    const int c_cu = __builtin_amdgcn_readfirstlane(gdim / 3);
                    if (!rt_is_q8 && sh_bal_cb && (gdim % 3) == 0 && ov > 0 && ov < c_cu)
                    {
                        const int light = c_cu - ov;
                        const int bid = static_cast<int>(blockIdx.x);
                        const int cu_idx = bid % c_cu;
                        const int slot_idx = bid / c_cu;
                        if (sh_tot > 2 * light + ov && sh_tot <= 3 * light + ov)
                        {
                            // Balanced 60-CU schedule: heavy CUs (4 Router) absorb 1 ShGU tile on idle slot 2
                            // so light CUs drop from 3 ShGU tiles to 2..2.25 tiles (bijection onto [0, sh_tot)).
                            const int light_tiles = sh_tot - ov;
                            if (cu_idx < ov)
                                sh_custom_bid = (slot_idx == 2) ? (light_tiles + cu_idx) : sh_tot;
                            else
                            {
                                const int lidx = slot_idx * light + (cu_idx - ov);
                                sh_custom_bid = (lidx < light_tiles) ? lidx : sh_tot;
                            }
                            sh_custom_gdim = sh_tot;
                            tile_cursor = 0;
                        }
                        else if (sh_tot <= 3 * light)
                        {
                            sh_custom_gdim = 3 * light;
                            sh_custom_bid = (cu_idx < ov) ? sh_tot : (slot_idx * light + (cu_idx - ov));
                            tile_cursor = 0;
                        }
                    }
                }
                if constexpr (!ShortChunk)
                {
                    if (use_packed_shgu)
                    {
                        auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                        auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                        const int v_nt = __builtin_amdgcn_readfirstlane(2 * (inv.shared_intermediate >> 6) + 1);
                        const int sh_tot = __builtin_amdgcn_readfirstlane(m_tiles * v_nt * sh_sk);
                        phaseQ8Gemm64x64PackedGateUp(
                            smem, mixed_q8, mixed_scales,
                            inv.shared_gate.quantised, reinterpret_cast<float *>(sp(kOffSharedGatePartials)),
                            inv.shared_up.quantised, reinterpret_cast<float *>(sp(kOffSharedUpPartials)),
                            live_rows, inv.shared_intermediate, inv.hidden, sh_sk,
                            tile_cursor, tile_cursor + sh_tot, compact_plane_stride,
                            sh_custom_bid, sh_custom_gdim);
                    }
                }
                if (!use_packed_shgu)
                {
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass)
                {
                    auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                    auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                    const auto &w = (pass == 0) ? inv.shared_gate.quantised : inv.shared_up.quantised;
                    float *out_p = reinterpret_cast<float *>(sp(pass == 0 ? kOffSharedGatePartials : kOffSharedUpPartials));
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K
                    static_assert((offsetof(DeviceNativeQuantisedMatrixDesc, codebook_id) % 4u) == 0u);
                    std::uint32_t cb_word = 0u;
                    std::memcpy(&cb_word, &w.codebook_id, sizeof(cb_word));
                    const std::uint32_t w_cb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(cb_word))) & 0xFFu;
                    if (w_cb == 8u)
                    {
                        const int n_tiles = __builtin_amdgcn_readfirstlane((inv.shared_intermediate + 63) >> 6);
                        const int proj_tiles = __builtin_amdgcn_readfirstlane(m_tiles * n_tiles * sh_sk);
                        const int tb = tile_cursor;
                        const int te = tb + proj_tiles;
                        tile_cursor = te;
                        if constexpr (ShortChunk)
                            prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        else
                            prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride,
                                sh_custom_bid, sh_custom_gdim);
                    }
                    else
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K
                    if (w_cb == 7u || w_cb == 5u)
                    {
                        const int n_tiles = __builtin_amdgcn_readfirstlane((inv.shared_intermediate + 63) >> 6);
                        const int proj_tiles = __builtin_amdgcn_readfirstlane(m_tiles * n_tiles * sh_sk);
                        const int tb = tile_cursor;
                        const int te = tb + proj_tiles;
                        tile_cursor = te;
                        if (w_cb == 7u)
                        {
                            if constexpr (ShortChunk)
                                prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                                    &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                            else
                                prefill_fast_dense::phaseFastDenseGemm64x64<7, false>(
                                    &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        }
                        else
                        {
                            if constexpr (ShortChunk)
                                prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                                    &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                            else
                                prefill_fast_dense::phaseFastDenseGemm64x64<5, false>(
                                    &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        }
                    }
                    else
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
                    if (kAllowIQ4NLHC && w_cb == 4u)
                    {
                        const int n_tiles = __builtin_amdgcn_readfirstlane((inv.shared_intermediate + 63) >> 6);
                        const int proj_tiles = __builtin_amdgcn_readfirstlane(m_tiles * n_tiles * sh_sk);
                        const int tb = tile_cursor;
                        const int te = tb + proj_tiles;
                        tile_cursor = te;
                        if constexpr (ShortChunk)
                            prefill_fast_dense::phaseFastDenseGemm32x64K2<4, false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                        else
                            prefill_fast_dense::phaseFastDenseGemm64x64<4, false>(
                                &smem, mixed_q8, mixed_scales, w, out_p, nullptr,
                                live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride);
                    }
                    else
#endif
                    {
                        const int n_tiles = __builtin_amdgcn_readfirstlane(q8NTiles<ShortChunk>(inv.shared_intermediate));
                        const int proj_tiles = __builtin_amdgcn_readfirstlane(m_tiles * n_tiles * sh_sk);
                        const int tb = tile_cursor;
                        const int te = tb + proj_tiles;
                        tile_cursor = te;
                        phaseQ8GemmDispatch<ShortChunk>(smem, mixed_q8, mixed_scales, w, out_p,
                            live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, compact_plane_stride,
                            0, sh_custom_bid, sh_custom_gdim);
                    }
                }
                }
            }
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
            else
            {
                PrefillDecoder decoder(inv.iq_tables);
                auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                const int gate_tiles = __builtin_amdgcn_readfirstlane(
                    (inv.shared_gate.quantised.codebook_id == 19)
                        ? (q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.shared_intermediate) * sh_sk)
                        : prefill_universal::universalDenseTileCount(live_rows, inv.shared_intermediate, sh_sk));
                phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                    smem, decoder, mixed_q8, mixed_scales, inv.shared_gate.quantised,
                    reinterpret_cast<float *>(sp(kOffSharedGatePartials)),
                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, compact_plane_stride, router_tiles);
                phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                    smem, decoder, mixed_q8, mixed_scales, inv.shared_up.quantised,
                    reinterpret_cast<float *>(sp(kOffSharedUpPartials)),
                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, compact_plane_stride,
                    router_tiles + gate_tiles);
            }
#endif
        }
        prefillGridSync<5u>(inv.scratch);

        // Phase 4b: Fused Router Top-K + SharedGateDot Reduce + Shared SwiGLU-Q8 (zero extra barrier!)
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
            const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                ? (inv.hidden / 32) : (inv.hidden / 16);
            const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
            const bool iq4nl_p3b_gdot = kAllowIQ4NLHC && p3_fused &&
                (__builtin_amdgcn_readfirstlane(inv.hc_up.quantised.codebook_id) == 4);
            auto *shared_gate_sc = reinterpret_cast<float *>(sp(kOffSharedGateSc));
            auto *gdot_partials = shared_gate_sc + static_cast<std::size_t>(inv.row_capacity);
            phase4bRouterTopKCount<ShortChunk, kAllowIQ4NLHC>(
                inv, smem, live_rows, router_sk,
                reinterpret_cast<const float *>(sp(kOffRouterPartials)),
                local_mask,
                reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                shared_gate_sc, gdot_partials, p3_fused, iq4nl_p3b_gdot);

            bool sh_q6k_short = false;
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K
            if constexpr (!GeneralCodebooks && ShortChunk)
            {
                std::uint32_t g_word = 0u, u_word = 0u;
                std::memcpy(&g_word, &inv.shared_gate.quantised.codebook_id, sizeof(g_word));
                std::memcpy(&u_word, &inv.shared_up.quantised.codebook_id, sizeof(u_word));
                const std::uint32_t g_cb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(g_word))) & 0xFFu;
                const std::uint32_t u_cb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u_word))) & 0xFFu;
                sh_q6k_short = (g_cb == 8u && u_cb == 8u);
            }
#endif
            const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5, inv.shared_intermediate, sh_q6k_short);
            phase6aSharedSwiGLUQ8(
                inv,
                reinterpret_cast<const float *>(sp(kOffSharedGatePartials)),
                reinterpret_cast<const float *>(sp(kOffSharedUpPartials)),
                live_rows, sh_sk,
                reinterpret_cast<int8_t *>(sp(kOffSharedActQ8)),
                reinterpret_cast<float *>(sp(kOffSharedActScales)));
        }
        prefillGridSync<6u>(inv.scratch);
        }

        if (inv.mapped_route_slots_mode)
        {
            phase4bPublishMappedRuntimeRoutes(inv, live_rows);
            const auto *mixed_q8_wire = reinterpret_cast<const std::int8_t *>(sp(kOffMixedQ8));
            const auto *mixed_scales_wire = reinterpret_cast<const float *>(sp(kOffMixedScales));
            const DeviceMoEPlacementBank *disp_bank =
                !GeneralCodebooks ? resolveRuntimePlacementBank(inv.runtime_layer) : nullptr;
            const std::uint8_t *disp_local_mask = disp_bank ? disp_bank->local_compute_mask : nullptr;
            const bool has_ticket = inv.mapped_ticket_publish.valid();
            const bool has_batch =
                (inv.dispatch_batch_lanes != nullptr && inv.dispatch_batch_lane_count > 0u);
            const bool overlap_meta_and_ticket =
                !GeneralCodebooks && has_ticket && has_batch && (inv.dispatch_batch_lane_count < gridDim.x);
            if constexpr (!GeneralCodebooks)
            {
                if (overlap_meta_and_ticket && blockIdx.x < inv.dispatch_batch_lane_count)
                {
                    packDispatchMetadataPrefillInline(
                        inv.dispatch_batch_lanes[blockIdx.x].pack, smem);
                }
            }
            if (has_ticket)
            {
                // When overlap_meta_and_ticket is true, CTAs lane_count..gridDim.x-1 publish
                // CPU:0's external-row ExactQ8 ticket concurrently with CTAs 0..lane_count-1
                // compacting CPU:1's CSR metadata, sharing one grid sync and waking CPU:0 early!
                rocm::mapped_overlay_device::cooperativePublishMappedDispatchTicket<true, !GeneralCodebooks>(
                    inv.mapped_ticket_publish, live_rows,
                    [&]() { prefillGridSync<12u>(inv.scratch); },
                    mixed_q8_wire, mixed_scales_wire,
                    inv.mapped_ticket_wire_encoding_dst,
                    GeneralCodebooks ? nullptr : disp_local_mask,
                    overlap_meta_and_ticket ? inv.dispatch_batch_lane_count : 0u,
                    overlap_meta_and_ticket ? (gridDim.x - inv.dispatch_batch_lane_count) : gridDim.x);
            }
            if (has_batch)
            {
                inlinePublishPrefillDispatchBatch(
                    inv, smem, mixed_q8_wire, mixed_scales_wire, overlap_meta_and_ticket);
            }
            if (inv.routes_ready_flag != nullptr)
            {
                prefillGridSync<13u>(inv.scratch);
                if (blockIdx.x == 0u && threadIdx.x == 0u)
                {
                    __threadfence();
                    __hip_atomic_store(
                        inv.routes_ready_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
        }

        if (live_rows > 0)
        {
        // Phase 4c + Shared Down in parallel: CTA 0 builds compact directory while CTAs 1..179 compute Shared Down!
        //   Shifting Shared Down tile_begin=1 gives CTA 0 one fewer tile so phase4c is 100% hidden behind Shared Down!
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            phase4cBuildCompactDirectory<ShortChunk>(
                inv, smem, local_mask,
                reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                reinterpret_cast<std::int32_t *>(sp(kOffExpertOffsets)),
                reinterpret_cast<std::int32_t *>(sp(kOffWriteHeads)),
                reinterpret_cast<std::uint32_t *>(sp(kOffCompactTiles)),
                reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
        }
        {
            if constexpr (!GeneralCodebooks)
            {
                auto *sh_act_q8 = reinterpret_cast<const int8_t *>(sp(kOffSharedActQ8));
                auto *sh_act_sc = reinterpret_cast<const float *>(sp(kOffSharedActScales));
#if (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K) || \
    (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) || \
    (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC)
                std::uint32_t sd_word = 0u;
                std::memcpy(&sd_word, &inv.shared_down.quantised.codebook_id, sizeof(sd_word));
                const std::uint32_t sd_cb = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(sd_word))) & 0xFFu;
                const int sd_m_tiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                const int sd_n64_tiles = __builtin_amdgcn_readfirstlane((inv.hidden + 63) >> 6);
                const int sd_64_tiles = __builtin_amdgcn_readfirstlane(sd_m_tiles * sd_n64_tiles);
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_SHARED_DN_Q6K
                if (sd_cb == 8u)
                {
                    if constexpr (ShortChunk)
                        prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    else
                        prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                }
                else
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K
                if (sd_cb == 7u || sd_cb == 5u)
                {
                    if (sd_cb == 7u)
                    {
                        if constexpr (ShortChunk)
                            prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                                &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                                inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                                1, 1, 1 + sd_64_tiles, inv.row_capacity);
                        else
                            prefill_fast_dense::phaseFastDenseGemm64x64<7, false>(
                                &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                                inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                                1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    }
                    else
                    {
                        if constexpr (ShortChunk)
                            prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                                &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                                inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                                1, 1, 1 + sd_64_tiles, inv.row_capacity);
                        else
                            prefill_fast_dense::phaseFastDenseGemm64x64<5, false>(
                                &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                                inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                                1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    }
                }
                else
#endif
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC
                if (kAllowIQ4NLHC && sd_cb == 4u)
                {
                    if constexpr (ShortChunk)
                        prefill_fast_dense::phaseFastDenseGemm32x64K2<4, false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                    else
                        prefill_fast_dense::phaseFastDenseGemm64x64<4, false>(
                            &smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                            inv.shared_output, nullptr, live_rows, inv.hidden, inv.shared_intermediate,
                            1, 1, 1 + sd_64_tiles, inv.row_capacity);
                }
                else
#endif
                {
                    const int sh_dn_tiles = __builtin_amdgcn_readfirstlane(
                        q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.hidden));
                    phaseQ8GemmDispatch<ShortChunk, true>(
                        smem, sh_act_q8, sh_act_sc, inv.shared_down.quantised,
                        inv.shared_output, live_rows, inv.hidden, inv.shared_intermediate,
                        1, 1, 1 + sh_dn_tiles, inv.row_capacity);
                }
            }
            else
            {
                PrefillDecoder decoder(inv.iq_tables);
                phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                    smem, decoder,
                    reinterpret_cast<const int8_t *>(sp(kOffSharedActQ8)),
                    reinterpret_cast<const float *>(sp(kOffSharedActScales)),
                    inv.shared_down.quantised,
                    inv.shared_output, live_rows, inv.hidden, inv.shared_intermediate, 1, inv.row_capacity, 1);
            }
        }
        prefillGridSync<7u>(inv.scratch);

        // Phase 5: Lightweight Slot-Index Scatter (only 20 KB!)
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            phase5aScatterSlotIds(inv, live_rows, local_mask);
        }
        prefillGridSync<8u>(inv.scratch);

        // Phase 6: Dynamic-Claimed Wave-Contiguous Routed Gate+Up (fused SwiGLU+Q8 on GFX9!)
        bool p6_fused_act = false;
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
            const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
            PrefillDecoder decoder(inv.iq_tables);
            p6_fused_act = phase6bRoutedGateUpGen<ShortChunk>(
                inv, smem, decoder, bank_experts, ctrl[2]);
#elif defined(LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE) && LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE
            if constexpr (GateUpCB == -1)
                p6_fused_act = phase6bRoutedGateUpMixed13_15<ShortChunk>(inv, smem, bank_experts, ctrl[2]);
            else if constexpr (GateUpCB == 10 || GateUpCB == 17)
                p6_fused_act = phase6bRoutedGateUpSpecial<ShortChunk, GateUpCB>(inv, smem, bank_experts, ctrl[2]);
            else
                p6_fused_act = phase6bRoutedGateUpFast<ShortChunk, GateUpCB, DownCB>(inv, smem, bank_experts, ctrl[2]);
#else
            p6_fused_act = phase6bRoutedGateUpFast<ShortChunk, GateUpCB, DownCB>(
                inv, smem, bank_experts, ctrl[2]);
#endif
        }
        prefillGridSync<9u>(inv.scratch);

        // Phase 7a: Unfused Routed SwiGLU+Q8 (only when p6_fused_act == false; skipped on GFX9 fast path!)
        if (!p6_fused_act)
        {
            const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
            const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
            const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, inv.routed_intermediate);
            const std::size_t q8_bytes = align64(max_slots * inv.routed_intermediate);
            const std::size_t sc_bytes = align64(max_slots * (inv.routed_intermediate >> 5) * sizeof(float));
            auto *b2 = sp(kOffRoutedGateOut);
            phase7aRoutedSwiGLUQ8Sum(
                inv, ctrl[3],
                reinterpret_cast<const float *>(b2),
                reinterpret_cast<const float *>(b2 + gu_bytes),
                reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes),
                reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes),
                reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes));
            prefillGridSync<10u>(inv.scratch);
        }

        // Phase 8: Dynamic-Claimed Wave-Contiguous Routed Down -> route_partials
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
            const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
            PrefillDecoder decoder(inv.iq_tables);
            phase8RoutedDownGen<ShortChunk>(
                inv, smem, decoder, bank_experts, ctrl[2], ctrl[4]);
#elif defined(LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE) && LLAMINAR_PREFILL_HCFFN_ENABLE_EXTRA_MOE
            if constexpr (DownCB == 10 || DownCB == 17)
                phase8RoutedDownSpecial<ShortChunk, DownCB>(inv, smem, bank_experts, ctrl[2], ctrl[4]);
            else
                phase8RoutedDownFast<ShortChunk, DownCB>(inv, smem, bank_experts, ctrl[2], ctrl[4]);
#else
            phase8RoutedDownFast<ShortChunk, DownCB>(
                inv, smem, bank_experts, ctrl[2], ctrl[4]);
#endif
        }
        prefillGridSync<11u>(inv.scratch);
        }

        // Phase 9: Deterministic RouteFold (0..top_k-1) + SharedGateAdd (or Mapped Finalize)
        {
            const DeviceMoEPlacementBank *bank =
                live_rows > 0 ? resolveRuntimePlacementBank(inv.runtime_layer) : nullptr;
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            if (inv.mapped_route_slots_mode)
            {
                phase9MappedFinalize(inv, live_rows, local_mask);
            }
            else
            {
                phase9FoldAndSharedGateAdd(
                    inv, smem, live_rows, local_mask,
                    reinterpret_cast<const float *>(sp(kOffSharedGateSc)));
            }
        }
    }


} // namespace
