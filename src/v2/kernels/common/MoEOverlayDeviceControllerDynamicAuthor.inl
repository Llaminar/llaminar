/**
 * @file MoEOverlayDeviceControllerDynamicAuthor.inl
 * @brief Three-kernel layer-parallel device implementation of `AuthorDynamicPolicy`.
 *
 * Included inside `namespace llaminar2::moe_overlay_controller_device` by
 * `MoEOverlayDeviceControllerDevice.inl`.
 *
 * Architecture (backend-symmetric across CUDA and ROCm):
 *   1. `authorDynamicPolicyPrepareHeaderKernel<<<1, kControllerThreads>>>`
 *      validates transaction/layout/economy identity and resolves logical-target
 *      membership once per wave into `MoEOverlayDynamicPolicyWorkspace::shared_header`,
 *      eliminating redundant 49x serialized PCIe header storms across layer blocks.
 *   2. `authorDynamicPolicyPrepareLayersKernel<<<layers, kControllerThreads>>>`
 *      runs every model layer concurrently on its disjoint slice:
 *      - Reads the pre-validated header from GPU L2 VRAM (~50 ns) with zero
 *        repeated PCIe header reads and zero per-access workspace extent divisions.
 *      - Single-pass coalesced `loadAcquiredPeerBulk` sweep of participant
 *        ownership and 3-phase demand deltas (reusing the demand-publisher's
 *        already-loaded phase-0 word to cut 1/9th of Pass 1 PCIe reads).
 *      - Coalesced power-of-two-exact Q8 EWMA `demand_history` update skipping
 *        unchanged/zero-to-zero PCIe stores, plus 32-bit vectorized
 *        `admission_filter` update skipping unchanged words.
 *      - Parallel economy table loads + SMEM exact rank sort.
 *      - Pure-SMEM Pass 4 greedy assignment, `working_score`, precomputed
 *        phase critical paths and same-priority imbalance mask, and SMEM-only
 *        1-pass cycle eligibility probe (`command_count == 0`), flushing the
 *        layer's VRAM slice in parallel only when Kernel 2 may inspect it.
 *   3. `authorDynamicPolicy` (invoked by `controllerActionKernel<AuthorDynamicPolicy><<<1, kControllerThreads>>>`)
 *      consumes the pre-validated header and folds layers in exact
 *      `(layer_scan_start + layer_offset) % layer_count` order, preserving 100%
 *      bit-exact equivalence with CPU `MoEOverlayDevicePlacementPolicy`.
 */

    inline constexpr std::uint32_t kDynamicAuthorMaxCachedTargets =
        kMoEOverlayDynamicAuthorMaxCachedTargets;
    inline constexpr std::uint32_t kDynamicAuthorMaxCachedMembers =
        kMoEOverlayDynamicAuthorMaxCachedMembers;
    inline constexpr std::uint32_t kDynamicAuthorMaxCompressedTargets = 32u;
    inline constexpr std::uint32_t kDynamicAuthorMaxSmemMatrixTargets = 16u;
    inline constexpr std::uint16_t kDynamicAuthorCompressedEdgeNone = 0xffffu;

    /**
     * @brief Validate transaction/layout/economy header and populate `s_hdr`.
     * @param emit_failure True in authoritative finalize kernel; false in prep.
     */
    __device__ __forceinline__ void loadDynamicAuthorHeader(
        const MoEOverlayDeviceControllerActionLaunch &launch,
        DynamicPolicyScratch &scratch,
        MoEOverlayDynamicAuthorPreparedHeader &s_hdr,
        bool emit_failure) noexcept
    {
        const auto &binding = launch.binding;
        s_hdr = MoEOverlayDynamicAuthorPreparedHeader{};
        const std::uint64_t transaction =
            loadSystemAcquire(&binding.controller->transaction_id);
        if (!binding.authorityLeader() || !launch.policy_result ||
            transaction == 0u ||
            !waitForState(
                binding,
                MoEOverlayDeviceControllerState::CollectingSnapshots) ||
            !waitForAllGroups(
                binding,
                GroupWordField::SnapshotTransaction,
                transaction) ||
            loadSystemAcquire(&binding.controller->transaction_kind) !=
                raw(MoEOverlayDeviceControllerTransactionKind::DynamicPlacement) ||
            loadPeerPublished(&binding.controller->transaction_demand_phase) !=
                raw(launch.demand_phase))
        {
            if (emit_failure && binding.authorityLeader())
            {
                failLeader(
                    binding,
                    MoEOverlayDeviceControllerError::InvalidState);
            }
            return;
        }

        const std::uint32_t participant_count =
            loadPeerPublished(&binding.layout->participant_count);
        const std::uint32_t target_count =
            loadPeerPublished(&binding.layout->logical_target_count);
        const std::uint32_t tier_count =
            loadPeerPublished(&binding.layout->tier_count);
        const std::uint32_t layer_count =
            loadPeerPublished(&binding.layout->num_layers);
        const std::uint32_t expert_count =
            loadPeerPublished(&binding.layout->num_experts);
        const std::uint32_t command_capacity =
            loadPeerPublished(&binding.layout->command_capacity);
        const std::uint32_t maximum_cycles =
            loadPeerPublished(&binding.layout->maximum_cycles_per_wave);
        const std::uint32_t imbalance_threshold_per_mille =
            loadPeerPublished(
                &binding.layout->dynamic_imbalance_threshold_per_mille);
        const std::uint32_t minimum_improvement_per_mille =
            loadPeerPublished(
                &binding.layout->dynamic_minimum_improvement_per_mille);
        const std::uint32_t maximum_cycles_per_layer =
            loadPeerPublished(
                &binding.layout->dynamic_maximum_cycles_per_layer);
        const std::uint32_t configured_maximum_commands =
            loadPeerPublished(
                &binding.layout->dynamic_maximum_commands_per_wave);
        const std::uint64_t minimum_observations =
            loadPeerPublished(&binding.layout->minimum_window_activations);
        const std::uint32_t economy_state = loadSystemAcquire(
            &binding.economy->state);
        const bool economy_ready =
            economy_state == raw(
                MoEOverlayDeviceControllerEconomyState::Ready);
        const std::uint32_t active_sources = economy_ready
            ? loadPeerPublished(&binding.economy->active_source_bits)
            : (1u << kMoEOverlayDeviceControllerDemandPhaseCount) - 1u;
        const std::uint64_t expected_history_words =
            static_cast<std::uint64_t>(
                kMoEOverlayDeviceControllerDemandPhaseCount) *
            layer_count * expert_count;
        const std::uint64_t expected_filter_bytes =
            static_cast<std::uint64_t>(layer_count) *
            moe_rebalance_policy::moeOverlayAdmissionFilterLayerBytes(
                expert_count);
        std::uint32_t priority_count = 0u;
        const std::uint32_t layer_scan_start = loadSystemAcquire(
            &binding.controller->placement_layer_cursor);
        if (target_count == 0u ||
            layer_count == 0u ||
            layer_count > kMoEOverlayDeviceControllerFabricMaxLayers ||
            expert_count == 0u ||
            expert_count > kMoEOverlayDeviceControllerFabricMaxExperts ||
            tier_count == 0u ||
            tier_count > target_count ||
            !scratch.validFor({participant_count, target_count,
                               tier_count, expert_count, layer_count}) ||
            command_capacity == 0u || maximum_cycles == 0u ||
            minimum_observations == 0u || !binding.demand_history ||
            !binding.admission_filter ||
            !binding.admission_wave_counters ||
            (launch.demand_phase != MoEOverlayDeviceDemandPhase::Prefill &&
             launch.demand_phase != MoEOverlayDeviceDemandPhase::Decode) ||
            loadPeerPublished(&binding.layout->demand_history_words) !=
                expected_history_words ||
            loadPeerPublished(&binding.layout->admission_filter_bytes) !=
                expected_filter_bytes ||
            (economy_state != raw(
                 MoEOverlayDeviceControllerEconomyState::Empty) &&
             !economy_ready) ||
            (economy_ready &&
             (loadPeerPublished(&binding.economy->magic) !=
                  kMoEOverlayDeviceControllerFabricMagic ||
              loadPeerPublished(&binding.economy->version) !=
                  kMoEOverlayDeviceControllerFabricVersion ||
              loadPeerPublished(&binding.economy->tier_count) !=
                  tier_count ||
              loadPeerPublished(&binding.economy->logical_target_count) !=
                  target_count ||
              loadPeerPublished(&binding.economy->layer_count) !=
                  layer_count ||
              loadPeerPublished(&binding.economy->service_phase_count) !=
                  kMoEOverlayDeviceControllerEconomyServicePhaseCount ||
              loadPeerPublished(
                  &binding.economy->topology_fingerprint) !=
                  binding.topology_fingerprint ||
              loadPeerPublished(
                  &binding.economy->service_identity_fingerprint) == 0u ||
              loadPeerPublished(
                  &binding.economy->migration_identity_fingerprint) == 0u ||
              loadPeerPublished(
                  &binding.economy->publication_generation) == 0u ||
              active_sources == 0u ||
              (active_sources &
               ~((1u << kMoEOverlayDeviceControllerDemandPhaseCount) - 1u)) != 0u ||
              loadPeerPublished(
                  &binding.economy->current_window_weight) == 0u ||
              loadPeerPublished(
                  &binding.economy->payoff_horizon_tokens) == 0u ||
              loadPeerPublished(
                  &binding.economy->admission_min_seen) > 3u ||
              loadPeerPublished(
                  &binding.economy->policy_flags) != 0u)) ||
            !prepareLogicalPolicyScratch(binding, scratch, priority_count))
        {
            if (emit_failure)
            {
                failLeader(
                    binding,
                    MoEOverlayDeviceControllerError::InvalidTopology);
            }
            return;
        }
        if (layer_scan_start >= layer_count)
        {
            if (emit_failure)
            {
                failLeader(
                    binding,
                    MoEOverlayDeviceControllerError::InvalidState);
            }
            return;
        }

        const std::uint32_t demand_pub_pid =
            loadPeerPublished(&binding.layout->demand_publisher_participant_id);
        s_hdr.transaction = transaction;
        s_hdr.base_epoch =
            loadSystemAcquire(&binding.controller->base_epoch);
        s_hdr.candidate_epoch =
            loadSystemAcquire(&binding.controller->candidate_epoch);
        s_hdr.minimum_observations = minimum_observations;
        s_hdr.minimum_residency_generations = economy_ready
            ? loadPeerPublished(&binding.economy->minimum_residency_generations)
            : 0u;
        s_hdr.payoff_horizon_tokens = economy_ready
            ? loadPeerPublished(&binding.economy->payoff_horizon_tokens)
            : 0u;
        s_hdr.minimum_net_benefit_ns = economy_ready
            ? loadPeerPublished(&binding.economy->minimum_net_benefit_ns)
            : 0u;
        s_hdr.token_period_ns = economy_ready
            ? loadPeerPublished(&binding.economy->token_period_ns)
            : 0u;
        s_hdr.extra_async_delay_ns = economy_ready
            ? loadPeerPublished(&binding.economy->extra_async_delay_ns)
            : 0u;
        s_hdr.publish_fence_ns = economy_ready
            ? loadPeerPublished(&binding.economy->publish_fence_ns)
            : 0u;
        s_hdr.demand_pub_base =
            scratch.fastArray<const std::uint64_t *>(
                MoEOverlayDynamicPolicyField::participant_state_base)[demand_pub_pid];
        s_hdr.demand_publisher_participant_id = demand_pub_pid;
        s_hdr.participant_count = participant_count;
        s_hdr.target_count = target_count;
        s_hdr.layer_count = layer_count;
        s_hdr.expert_count = expert_count;
        s_hdr.routed_experts_per_token = loadPeerPublished(
            &binding.layout->routed_experts_per_token);
        s_hdr.command_capacity = command_capacity;
        s_hdr.maximum_cycles = maximum_cycles;
        s_hdr.imbalance_threshold_per_mille =
            imbalance_threshold_per_mille;
        s_hdr.minimum_improvement_per_mille =
            minimum_improvement_per_mille;
        const std::uint32_t prefill_prime_cap = economy_ready
            ? loadPeerPublished(
                  &binding.economy->prefill_prime_max_cycles_per_layer)
            : 0u;
        std::uint32_t effective_cycles_per_layer =
            maximum_cycles_per_layer;
        if (launch.demand_phase ==
                MoEOverlayDeviceDemandPhase::Prefill &&
            maximum_cycles_per_layer > 0u &&
            prefill_prime_cap > 0u)
        {
            const std::uint32_t boosted =
                prefill_prime_cap > maximum_cycles_per_layer
                    ? prefill_prime_cap
                    : maximum_cycles_per_layer;
            effective_cycles_per_layer =
                boosted > maximum_cycles ? maximum_cycles : boosted;
        }
        s_hdr.maximum_cycles_per_layer = effective_cycles_per_layer;
        s_hdr.maximum_commands =
            configured_maximum_commands == 0u ||
                    configured_maximum_commands > command_capacity
                ? command_capacity
                : configured_maximum_commands;
        s_hdr.active_sources = active_sources;
        s_hdr.priority_count = priority_count;
        s_hdr.layer_scan_start = layer_scan_start;
        s_hdr.economy_ready = economy_ready ? 1u : 0u;
        s_hdr.targets_cached = 0u;
        s_hdr.historical_window_weight = economy_ready
            ? loadPeerPublished(
                  &binding.economy->historical_window_weight)
            : 0u;
        s_hdr.current_window_weight = economy_ready
            ? loadPeerPublished(
                  &binding.economy->current_window_weight)
            : 1u;
        s_hdr.admission_min_hits = economy_ready
            ? loadPeerPublished(&binding.economy->admission_min_hits)
            : 0u;
        s_hdr.admission_min_seen = economy_ready
            ? loadPeerPublished(&binding.economy->admission_min_seen)
            : 0u;
        s_hdr.admission_decay_wave_period = economy_ready
            ? loadPeerPublished(
                  &binding.economy->admission_decay_wave_period)
            : 0u;
        s_hdr.score_margin_permille = economy_ready
            ? loadPeerPublished(
                  &binding.economy->score_margin_permille)
            : 0u;

        const std::int32_t *const target_priority_ptr =
            scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::target_priority);
        const std::int32_t *const target_tier_ptr =
            scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::target_tier);
        const std::int32_t *const priorities_ptr =
            scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::priorities);

        std::uint32_t multi_participant_tier = 0u;
        for (std::uint32_t lhs = 0u;
             lhs < target_count && multi_participant_tier == 0u;
             ++lhs)
        {
            const std::int32_t lhs_prio = target_priority_ptr[lhs];
            for (std::uint32_t rhs = lhs + 1u;
                 rhs < target_count;
                 ++rhs)
            {
                if (lhs_prio == target_priority_ptr[rhs])
                {
                    multi_participant_tier = 1u;
                    break;
                }
            }
        }
        s_hdr.has_multi_participant_tier = multi_participant_tier;

        if (target_count <= kDynamicAuthorMaxCachedTargets)
        {
            for (std::uint32_t r = 0u; r < priority_count; ++r)
                s_hdr.priorities[r] = priorities_ptr[r];
            bool cached_ok = true;
            std::uint32_t member_cursor = 0u;
            for (std::uint32_t vertex = 0u;
                 vertex < target_count;
                 ++vertex)
            {
                const std::int32_t tprio = target_priority_ptr[vertex];
                s_hdr.target_priority[vertex] = tprio;
                s_hdr.target_tier[vertex] = target_tier_ptr[vertex];
                s_hdr.target_priority_rank[vertex] =
                    dynamicPriorityRankFromArray(
                        priorities_ptr, priority_count, tprio);
                if (cached_ok)
                {
                    const auto metadata = snapshotPeerRecord(
                        binding.logical_targets + vertex);
                    const auto *group = groupLayout(
                        binding, metadata.group_id);
                    const auto *ids = group
                        ? moeOverlayGroupMemberIds(
                              binding.mapped_base,
                              binding.mapped_bytes,
                              *group)
                        : nullptr;
                    if (!ids ||
                        metadata.member_count >
                            kDynamicAuthorMaxCachedMembers - member_cursor)
                    {
                        cached_ok = false;
                    }
                    else
                    {
                        s_hdr.targets[vertex] = {
                            .first_member = member_cursor,
                            .member_count = metadata.member_count,
                            .is_cohort = metadata.target.isCohort()
                                             ? std::uint8_t{1u}
                                             : std::uint8_t{0u},
                        };
                        for (std::uint32_t m = 0u;
                             m < metadata.member_count;
                             ++m)
                        {
                            s_hdr.member_pids[member_cursor++] =
                                ids[metadata.first_group_member + m];
                        }
                    }
                }
            }
            s_hdr.targets_cached = cached_ok ? 1u : 0u;
        }
        s_hdr.ok = 1u;
    }

    /**
     * @brief Find the next canonical cycle using compressed SMEM minimum-edge DFS.
     */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __device__ __noinline__ std::uint32_t findCompressedDynamicCycle(
#else
    __device__ __forceinline__ std::uint32_t findCompressedDynamicCycle(
#endif
        std::uint32_t target_count,
        std::uint32_t expert_count,
        std::uint32_t search_first,
        const std::int16_t *s_cur_owner,
        const std::int16_t *s_des_owner,
        const std::uint8_t *s_enum,
        std::uint16_t *s_pair_head,
        const std::uint16_t *s_pair_next,
        std::uint8_t *s_dead_pair,
        std::uint8_t *s_dfs_visited,
        std::uint8_t *s_dfs_sources,
        std::uint16_t *s_dfs_min_edge,
        std::uint32_t *cycle_out) noexcept
    {
        for (std::uint32_t first = search_first;
             first < expert_count;
             ++first)
        {
            if (s_enum[first] != 0u)
                continue;
            const auto start = static_cast<std::uint32_t>(s_cur_owner[first]);
            const auto next = static_cast<std::uint32_t>(s_des_owner[first]);
            if (start == next ||
                s_dead_pair[start * target_count + next] != 0u)
            {
                continue;
            }
            cycle_out[0] = first;
            for (std::uint32_t p = 0u; p < target_count; ++p)
                s_dfs_visited[p] = 0u;
            s_dfs_visited[start] = 1u;
            s_dfs_visited[next] = 1u;
            std::uint32_t depth = 1u;
            s_dfs_sources[1] = static_cast<std::uint8_t>(next);
            s_dfs_min_edge[1] = 0u;
            while (true)
            {
                const std::uint32_t u = s_dfs_sources[depth];
                const std::uint16_t min_e = s_dfs_min_edge[depth];
                std::uint16_t best_e = kDynamicAuthorCompressedEdgeNone;
                std::uint32_t best_v = target_count;
                const std::uint32_t row_base = u * target_count;
                for (std::uint32_t v = 0u; v < target_count; ++v)
                {
                    if (v == u)
                        continue;
                    std::uint16_t h = s_pair_head[row_base + v];
                    while (h != kDynamicAuthorCompressedEdgeNone &&
                           s_enum[h] != 0u)
                    {
                        h = s_pair_next[h];
                    }
                    s_pair_head[row_base + v] = h;
                    if (h != kDynamicAuthorCompressedEdgeNone &&
                        h >= min_e && h < best_e)
                    {
                        best_e = h;
                        best_v = v;
                    }
                }
                if (best_e == kDynamicAuthorCompressedEdgeNone)
                {
                    if (depth == 1u)
                        break;
                    --depth;
                    continue;
                }
                s_dfs_min_edge[depth] = static_cast<std::uint16_t>(best_e + 1u);
                if (best_v == start)
                {
                    cycle_out[depth] = best_e;
                    return depth + 1u;
                }
                if (s_dfs_visited[best_v] == 0u && depth + 1u < target_count)
                {
                    s_dfs_visited[best_v] = 1u;
                    cycle_out[depth] = best_e;
                    ++depth;
                    s_dfs_sources[depth] = static_cast<std::uint8_t>(best_v);
                    s_dfs_min_edge[depth] = 0u;
                }
            }
            s_dead_pair[start * target_count + next] = 1u;
        }
        return 0u;
    }

    /**
     * @brief Compute candidate layer score incrementally from SMEM state.
     *
     * Operates purely on SMEM arrays (`cycle_ptr`, `s_cur_owner`, `s_des_owner`,
     * `s_working_load`, `s_candidate_load`, `s_target_priority_rank`,
     * `s_expert_counts`) when `!working_load_saturated`, falling back to exact
     * full rescan via `scoreDynamicLayer` only on 64-bit load saturation.
     */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __device__ __noinline__ DynamicPlacementScore computeCandidateLayerScoreSmem(
#else
    __device__ __forceinline__ DynamicPlacementScore computeCandidateLayerScoreSmem(
#endif
        DynamicPolicyScratch &scratch,
        const DynamicPlacementScore &working_score,
        bool working_load_saturated,
        const std::uint32_t *cycle_ptr,
        std::uint32_t cycle_length,
        std::uint32_t target_count,
        std::uint32_t expert_count,
        std::uint32_t priority_count,
        const std::int16_t *s_cur_owner,
        const std::int16_t *s_des_owner,
        const std::uint64_t *s_working_load,
        std::uint64_t *s_candidate_load,
        const std::uint32_t *s_target_priority_rank,
        const std::uint64_t *s_expert_counts) noexcept
    {
        DynamicPlacementScore candidate_score{};
        bool used_incremental = false;
        if (!working_load_saturated)
        {
            for (std::uint32_t p = 0u; p < target_count; ++p)
                s_candidate_load[p] = s_working_load[p];
            std::uint64_t cand_priority_cost = working_score.priority_cost;
            bool overflowed = false;
            for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
            {
                const std::uint32_t expert = cycle_ptr[edge];
                const auto src = static_cast<std::uint32_t>(s_cur_owner[expert]);
                const auto dst = static_cast<std::uint32_t>(s_des_owner[expert]);
                const std::uint64_t cnt = s_expert_counts[expert];
                if (cnt > s_candidate_load[src])
                {
                    overflowed = true;
                    break;
                }
                s_candidate_load[src] -= cnt;
                if (cnt > ~0ull - s_candidate_load[dst])
                {
                    overflowed = true;
                    break;
                }
                s_candidate_load[dst] += cnt;
                const std::uint32_t src_rank = s_target_priority_rank[src];
                const std::uint32_t dst_rank = s_target_priority_rank[dst];
                if (dst_rank > src_rank)
                {
                    const std::uint64_t add =
                        saturatingMultiply(cnt, dst_rank - src_rank);
                    if (add > ~0ull - cand_priority_cost)
                    {
                        overflowed = true;
                        break;
                    }
                    cand_priority_cost += add;
                }
                else if (src_rank > dst_rank)
                {
                    const std::uint64_t sub =
                        saturatingMultiply(cnt, src_rank - dst_rank);
                    if (sub > cand_priority_cost)
                    {
                        overflowed = true;
                        break;
                    }
                    cand_priority_cost -= sub;
                }
            }
            if (!overflowed && cand_priority_cost != ~0ull)
            {
                std::uint64_t makespan = 0u;
                for (std::uint32_t priority = 0u;
                     priority < priority_count;
                     ++priority)
                {
                    std::uint64_t maximum = 0u;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                    {
                        if (s_target_priority_rank[p] == priority &&
                            s_candidate_load[p] > maximum)
                        {
                            maximum = s_candidate_load[p];
                        }
                    }
                    makespan = saturatingAdd(makespan, maximum);
                }
                candidate_score.priority_cost = cand_priority_cost;
                candidate_score.same_priority_makespan = makespan;
                used_incremental = true;
            }
        }
        if (!used_incremental)
        {
            if (target_count <= kDynamicAuthorMaxCachedTargets)
            {
                for (std::uint32_t p = 0u; p < target_count; ++p)
                    s_candidate_load[p] = 0u;
                DynamicPlacementScore res{};
                for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                {
                    std::int16_t owner = s_cur_owner[expert];
                    for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
                    {
                        if (cycle_ptr[edge] == expert)
                        {
                            owner = s_des_owner[expert];
                            break;
                        }
                    }
                    const auto o = static_cast<std::uint32_t>(owner);
                    const std::uint64_t cnt = s_expert_counts[expert];
                    s_candidate_load[o] = saturatingAdd(s_candidate_load[o], cnt);
                    res.priority_cost = saturatingAdd(
                        res.priority_cost,
                        saturatingMultiply(cnt, s_target_priority_rank[o]));
                }
                for (std::uint32_t priority = 0u;
                     priority < priority_count;
                     ++priority)
                {
                    std::uint64_t maximum = 0u;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                    {
                        if (s_target_priority_rank[p] == priority &&
                            s_candidate_load[p] > maximum)
                        {
                            maximum = s_candidate_load[p];
                        }
                    }
                    res.same_priority_makespan = saturatingAdd(
                        res.same_priority_makespan, maximum);
                }
                return res;
            }
            std::int32_t *const cand_owner = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::candidate_owner);
            for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                cand_owner[expert] = static_cast<std::int32_t>(s_cur_owner[expert]);
            for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
            {
                const std::uint32_t expert = cycle_ptr[edge];
                cand_owner[expert] = static_cast<std::int32_t>(s_des_owner[expert]);
            }
            candidate_score = scoreDynamicLayer(
                scratch,
                cand_owner,
                target_count,
                expert_count,
                priority_count);
        }
        return candidate_score;
    }

    /**
     * @brief Pure-SMEM exact economy scorer for Pass 4 (`target_count <= 16`).
     *
     * Uses precomputed `before_critical_path[3]` and SMEM-resident per-layer
     * tables with zero global VRAM traffic and zero software 64-bit divisions
     * in the critical-path / migration-cost / residency loops. Arithmetic order
     * is bit-identical to `scoreDynamicCycleEconomy` and the CPU oracle.
     */
    __device__ __forceinline__ DynamicCycleEconomyScore
    scoreDynamicCycleEconomySmem(
        const MoEOverlayDynamicAuthorPreparedHeader &s_hdr,
        const std::uint32_t *cycle_ptr,
        std::uint32_t cycle_length,
        std::uint32_t target_count,
        std::uint64_t layer_observed_activations,
        const std::uint64_t before_critical_path[kMoEOverlayDeviceControllerDemandPhaseCount],
        const std::int16_t *s_cur_owner,
        const std::int16_t *s_des_owner,
        const std::uint64_t *s_expert_counts,
        const std::uint64_t s_phase_expert[][kMoEOverlayDeviceControllerFabricMaxExperts],
        const std::uint64_t s_phase_target[][kDynamicAuthorMaxSmemMatrixTargets],
        const std::uint64_t s_service[][kMoEOverlayDeviceControllerDemandPhaseCount],
        const std::uint64_t s_transfer[][kDynamicAuthorMaxSmemMatrixTargets],
        const std::uint64_t s_interference[][kDynamicAuthorMaxSmemMatrixTargets],
        const std::uint64_t *s_last_moved,
        std::uint64_t *s_scratch_load) noexcept
    {
        DynamicCycleEconomyScore score{};
        if (cycle_length == 0u)
            return score;

        bool same_tier_only = true;
        std::int32_t common_tier = -1;
        for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
        {
            const std::uint32_t expert = cycle_ptr[edge];
            const std::int32_t st = s_hdr.target_tier[s_cur_owner[expert]];
            const std::int32_t dt = s_hdr.target_tier[s_des_owner[expert]];
            if (st != dt || (common_tier >= 0 && st != common_tier))
            {
                same_tier_only = false;
                break;
            }
            common_tier = st;
        }

        constexpr std::uint32_t kMeasuredDemandPhases =
            kMoEOverlayDeviceControllerDemandPhaseCount;
#pragma unroll
        for (std::uint32_t phase = 0u; phase < kMeasuredDemandPhases; ++phase)
        {
            std::uint64_t tier_before_cp = 0u;
            for (std::uint32_t p = 0u; p < target_count; ++p)
            {
                s_scratch_load[p] = s_phase_target[phase][p];
                if (same_tier_only && s_hdr.target_tier[p] == common_tier)
                {
                    const std::uint64_t b_svc = saturatingMultiply(
                        s_phase_target[phase][p], s_service[p][phase]);
                    if (b_svc > tier_before_cp)
                        tier_before_cp = b_svc;
                }
            }
            for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
            {
                const std::uint32_t expert = cycle_ptr[edge];
                const auto src = static_cast<std::uint32_t>(s_cur_owner[expert]);
                const auto dst = static_cast<std::uint32_t>(s_des_owner[expert]);
                const std::uint64_t demand = s_phase_expert[phase][expert];
                s_scratch_load[src] -= demand;
                s_scratch_load[dst] = saturatingAdd(s_scratch_load[dst], demand);
            }
            std::uint64_t before_cp = before_critical_path[phase];
            std::uint64_t after_critical_path = 0u;
            std::uint64_t tier_after_cp = 0u;
            for (std::uint32_t p = 0u; p < target_count; ++p)
            {
                const std::uint64_t participant_service =
                    saturatingMultiply(s_scratch_load[p], s_service[p][phase]);
                after_critical_path =
                    participant_service > after_critical_path
                        ? participant_service
                        : after_critical_path;
                if (same_tier_only && s_hdr.target_tier[p] == common_tier &&
                    participant_service > tier_after_cp)
                {
                    tier_after_cp = participant_service;
                }
            }
            if (same_tier_only && after_critical_path == before_cp && tier_before_cp > 0u)
            {
                if (tier_after_cp < tier_before_cp)
                {
                    before_cp = tier_before_cp;
                    after_critical_path = tier_after_cp;
                }
                else if (tier_after_cp == tier_before_cp)
                {
                    std::uint32_t peak_before = 0u;
                    std::uint32_t peak_after = 0u;
                    std::uint64_t relief_sum = 0u;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                    {
                        if (s_hdr.target_tier[p] != common_tier)
                            continue;
                        const std::uint64_t svc = s_service[p][phase];
                        const std::uint64_t b_svc = saturatingMultiply(s_phase_target[phase][p], svc);
                        const std::uint64_t a_svc = saturatingMultiply(s_scratch_load[p], svc);
                        if (b_svc == tier_before_cp)
                        {
                            ++peak_before;
                            if (a_svc < tier_before_cp)
                                relief_sum = saturatingAdd(relief_sum, tier_before_cp - a_svc);
                        }
                        if (a_svc == tier_before_cp)
                            ++peak_after;
                    }
                    if (peak_before >= 2u && peak_after < peak_before)
                    {
                        const std::uint64_t eff_drop = relief_sum / peak_before;
                        if (eff_drop > 0u)
                        {
                            before_cp = tier_before_cp;
                            after_critical_path = tier_before_cp - eff_drop;
                        }
                    }
                }
            }
            score.service_before_by_phase_ns[phase] = before_cp;
            score.service_after_by_phase_ns[phase] = after_critical_path;
        }

        const bool reciprocal_pair = cycle_length == 2u &&
            s_cur_owner[cycle_ptr[0]] == s_des_owner[cycle_ptr[1]] &&
            s_cur_owner[cycle_ptr[1]] == s_des_owner[cycle_ptr[0]];
        const std::uint64_t minimum_residency =
            s_hdr.minimum_residency_generations;
        const std::uint64_t transaction = s_hdr.transaction;
        for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
        {
            const std::uint32_t expert = cycle_ptr[edge];
            const auto src = static_cast<std::uint32_t>(s_cur_owner[expert]);
            const auto dst = static_cast<std::uint32_t>(s_des_owner[expert]);
            const std::uint64_t move_tr = s_transfer[src][dst];
            const std::uint64_t move_inf = s_interference[src][dst];
            if (reciprocal_pair)
            {
                if (move_tr > score.transfer_and_repack_ns)
                    score.transfer_and_repack_ns = move_tr;
                if (move_inf > score.inference_interference_ns)
                    score.inference_interference_ns = move_inf;
            }
            else
            {
                score.transfer_and_repack_ns =
                    saturatingAdd(score.transfer_and_repack_ns, move_tr);
                score.inference_interference_ns =
                    saturatingAdd(score.inference_interference_ns, move_inf);
            }

            const std::uint64_t last_moved = s_last_moved[expert];
            if (last_moved !=
                    kMoEOverlayDeviceControllerNeverMovedGeneration &&
                (transaction < last_moved ||
                 transaction - last_moved < minimum_residency))
            {
                score.residency_eligible = false;
            }
        }

        score.phase_non_regressing =
            moe_rebalance_policy::phaseObjectivesDoNotRegress(
                score.service_before_by_phase_ns,
                score.service_after_by_phase_ns,
                kMeasuredDemandPhases);
#pragma unroll
        for (std::uint32_t phase = 0u; phase < kMeasuredDemandPhases; ++phase)
        {
            score.service_before_ns = saturatingAdd(
                score.service_before_ns,
                score.service_before_by_phase_ns[phase]);
            score.service_after_ns = saturatingAdd(
                score.service_after_ns,
                score.service_after_by_phase_ns[phase]);
        }
        if (!moe_rebalance_policy::relativeReductionAtLeastPerMille(
                score.service_before_ns,
                score.service_after_ns,
                s_hdr.minimum_improvement_per_mille))
        {
            return score;
        }
        if (s_hdr.score_margin_permille > 1000u && s_hdr.priority_count > 1u)
        {
            std::uint64_t promoted_mass = 0u;
            std::uint64_t demoted_mass = 0u;
            for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
            {
                const std::uint32_t expert = cycle_ptr[edge];
                const std::uint32_t src_rank =
                    s_hdr.target_priority_rank[s_cur_owner[expert]];
                const std::uint32_t dst_rank =
                    s_hdr.target_priority_rank[s_des_owner[expert]];
                if (dst_rank < src_rank)
                {
                    promoted_mass = saturatingAdd(
                        promoted_mass,
                        saturatingMultiply(
                            s_expert_counts[expert], src_rank - dst_rank));
                }
                else if (dst_rank > src_rank)
                {
                    demoted_mass = saturatingAdd(
                        demoted_mass,
                        saturatingMultiply(
                            s_expert_counts[expert], dst_rank - src_rank));
                }
            }
            if ((promoted_mass > 0u || demoted_mass > 0u) &&
                !moe_rebalance_policy::crossTierScoreMarginMetPerMille(
                    promoted_mass, demoted_mass, s_hdr.score_margin_permille))
            {
                return score;
            }
        }
        score.improvement_floor_met = true;
        const std::uint64_t gain =
            score.service_before_ns - score.service_after_ns;
        const auto quote =
            moe_rebalance_policy::evaluateAsyncPayoffWithContentionFloor(
            gain,
            s_hdr.payoff_horizon_tokens,
            s_hdr.routed_experts_per_token,
            layer_observed_activations,
            score.transfer_and_repack_ns,
            score.inference_interference_ns,
            s_hdr.token_period_ns,
            s_hdr.extra_async_delay_ns,
            s_hdr.publish_fence_ns);
        score.projected_service_gain_ns = quote.projected_service_gain_ns;
        if (s_hdr.token_period_ns > 0u)
            score.inference_interference_ns = quote.exposed_cost_ns;
        score.projected_net_benefit_ns = quote.projected_net_benefit_ns;
        score.payoff_eligible = score.projected_net_benefit_ns >
            s_hdr.minimum_net_benefit_ns;
        return score;
    }

    /**
     * @brief Phase 0 of `AuthorDynamicPolicy`: validate and publish shared wave
     *        header once on a single block before launching all `L` layer blocks.
     */
    static __global__ __launch_bounds__(kControllerThreads) void
    authorDynamicPolicyPrepareHeaderKernel(
        MoEOverlayDeviceControllerActionLaunch incoming)
    {
        auto launch = incoming;
        launch.action = MoEOverlayDeviceControllerAction::AuthorDynamicPolicy;
        const std::uint32_t tid = threadIdx.x;

        __shared__ MoEOverlayDynamicAuthorPreparedHeader s_hdr;
        __shared__ std::uint32_t s_workspace_ok;

        DynamicPolicyScratch scratch0(launch.policy_workspace);
        if (tid == 0u)
        {
            s_hdr = MoEOverlayDynamicAuthorPreparedHeader{};
            s_workspace_ok = 0u;
            if (launch.policy_workspace.valid() &&
                scratch0.validFor(launch.policy_workspace.shape))
            {
                s_workspace_ok = 1u;
                if (incoming.action ==
                        MoEOverlayDeviceControllerAction::AuthorDynamicPolicy &&
                    launch.valid() && validIdentity(launch.binding))
                {
                    loadDynamicAuthorHeader(
                        launch, scratch0, s_hdr, /*emit_failure=*/false);
                }
            }
        }
        __syncthreads();
        if (s_workspace_ok == 0u)
            return;

        auto *const dst_words = reinterpret_cast<std::uint64_t *>(
            scratch0.fastArray<MoEOverlayDynamicAuthorPreparedHeader>(
                MoEOverlayDynamicPolicyField::shared_header));
        const auto *const src_words =
            reinterpret_cast<const std::uint64_t *>(&s_hdr);
        constexpr std::uint32_t kHeaderWords =
            sizeof(MoEOverlayDynamicAuthorPreparedHeader) / sizeof(std::uint64_t);
        for (std::uint32_t w = tid; w < kHeaderWords; w += kControllerThreads)
            dst_words[w] = src_words[w];
    }

    /**
     * @brief Phase 1 of `AuthorDynamicPolicy`: prepare all model layers in parallel.
     *
     * Launches `shape.layers` blocks (1 block per layer). Every block reads the
     * pre-validated wave header from GPU L2, sweeps its layer's snapshot/history
     * once via `loadAcquiredPeerBulk`, and runs Pass 4 purely in SMEM when
     * `FastSmemTargets` is true (`targets <= 16`), keeping kernel text inside
     * the 128 KB L1 I-cache with low register pressure; `FastSmemTargets == false`
     * covers arbitrary `> 16`-target topologies symmetrically with zero fallbacks.
     */
    template <bool FastSmemTargets>
    static __global__ __launch_bounds__(kControllerThreads) void
    authorDynamicPolicyPrepareLayersKernel(
        MoEOverlayDeviceControllerActionLaunch incoming)
    {
        auto launch = incoming;
        launch.action = MoEOverlayDeviceControllerAction::AuthorDynamicPolicy;
        const std::uint32_t tid = threadIdx.x;
        const std::uint32_t block_layer = blockIdx.x;

        __shared__ MoEOverlayDynamicAuthorPreparedHeader s_hdr;
        __shared__ const std::uint64_t *
            s_participant_state_base[kDynamicAuthorMaxCachedMembers];
        __shared__ std::uint64_t
            s_expert_counts[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint64_t s_phase_expert
            [kMoEOverlayDeviceControllerDemandPhaseCount]
            [kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t
            s_cur_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t
            s_des_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t
            s_adm_elig[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint64_t s_working_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t
            s_candidate_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_phase_target
            [kMoEOverlayDeviceControllerDemandPhaseCount]
            [kDynamicAuthorMaxSmemMatrixTargets];
        __shared__ std::uint64_t s_service[kDynamicAuthorMaxSmemMatrixTargets]
            [kMoEOverlayDeviceControllerDemandPhaseCount];
        __shared__ std::uint64_t s_transfer[kDynamicAuthorMaxSmemMatrixTargets]
            [kDynamicAuthorMaxSmemMatrixTargets];
        __shared__ std::uint64_t
            s_interference[kDynamicAuthorMaxSmemMatrixTargets]
                          [kDynamicAuthorMaxSmemMatrixTargets];
        __shared__ std::uint32_t s_quotas[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint32_t s_remaining[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint32_t
            s_priority_targets[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_target_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint32_t s_do_admission_decay;
        __shared__ std::uint32_t s_need_vram_flush;
        __shared__ alignas(8) unsigned char
            s_summary_raw[sizeof(MoEOverlayDynamicLayerPrepSummary)];
        __shared__ union
        {
            struct
            {
                std::uint32_t
                    win_delta_sat[kMoEOverlayDeviceControllerFabricMaxExperts];
                std::uint64_t obs_reduce[kControllerThreads];
                std::uint32_t invalid_reduce[kControllerThreads];
            } pass12;
            struct
            {
                std::uint64_t
                    last_moved[kMoEOverlayDeviceControllerFabricMaxExperts];
                std::uint16_t
                    ordered[kMoEOverlayDeviceControllerFabricMaxExperts];
                std::uint8_t
                    enum_flag[kMoEOverlayDeviceControllerFabricMaxExperts];
                std::uint16_t pair_head[kDynamicAuthorMaxCompressedTargets *
                                        kDynamicAuthorMaxCompressedTargets];
                std::uint16_t
                    pair_next[kMoEOverlayDeviceControllerFabricMaxExperts];
                std::uint8_t dead_pair[kDynamicAuthorMaxCompressedTargets *
                                       kDynamicAuthorMaxCompressedTargets];
                std::uint8_t dfs_visited[kDynamicAuthorMaxCompressedTargets];
                std::uint8_t dfs_sources[kDynamicAuthorMaxCompressedTargets];
                std::uint16_t dfs_min_edge[kDynamicAuthorMaxCompressedTargets];
                std::uint32_t cycle[kDynamicAuthorMaxCompressedTargets];
                std::uint32_t best_cycle[kDynamicAuthorMaxCompressedTargets];
                std::uint16_t undo_expert[64];
                std::int16_t undo_owner[64];
                std::uint64_t saved_phase_target
                    [kMoEOverlayDeviceControllerDemandPhaseCount]
                    [kDynamicAuthorMaxSmemMatrixTargets];
            } pass34;
        } s_stage;

        if (!launch.policy_workspace.data ||
            block_layer >= launch.policy_workspace.shape.layers)
        {
            return;
        }
        DynamicPolicyScratch base_scratch(launch.policy_workspace);
        const auto *const ws_hdr = base_scratch.header();
        if (ws_hdr->magic != MoEOverlayDynamicPolicyWorkspaceHeader::kMagic ||
            ws_hdr->version != MoEOverlayDynamicPolicyWorkspaceHeader::kVersion ||
            ws_hdr->generation != launch.policy_workspace.generation ||
            ws_hdr->bytes != launch.policy_workspace.bytes)
        {
            return;
        }

        // Cooperative L2-cached VRAM -> SMEM copy of pre-validated wave header.
        {
            const auto *const src_words = reinterpret_cast<const std::uint64_t *>(
                base_scratch.fastArray<MoEOverlayDynamicAuthorPreparedHeader>(
                    MoEOverlayDynamicPolicyField::shared_header));
            auto *const dst_words = reinterpret_cast<std::uint64_t *>(&s_hdr);
            constexpr std::uint32_t kHeaderWords =
                sizeof(MoEOverlayDynamicAuthorPreparedHeader) /
                sizeof(std::uint64_t);
            for (std::uint32_t w = tid; w < kHeaderWords; w += kControllerThreads)
                dst_words[w] = src_words[w];
        }
        __syncthreads();
        if (s_hdr.ok == 0u || block_layer >= s_hdr.layer_count)
            return;
        if constexpr (FastSmemTargets)
        {
            if (s_hdr.target_count > kDynamicAuthorMaxSmemMatrixTargets)
                return;
        }

        const std::uint32_t participant_count = s_hdr.participant_count;
        const std::uint32_t target_count = s_hdr.target_count;
        const std::uint32_t layer_count = s_hdr.layer_count;
        const std::uint32_t expert_count = s_hdr.expert_count;
        const std::uint32_t active_sources = s_hdr.active_sources;
        const bool targets_cached = s_hdr.targets_cached != 0u;
        const bool psb_cached =
            participant_count <= kDynamicAuthorMaxCachedMembers;
        const bool economy_ready = s_hdr.economy_ready != 0u;
        const std::uint32_t pub_pid = s_hdr.demand_publisher_participant_id;
        const auto &binding = launch.binding;
        const std::uint32_t layer = block_layer;
        DynamicPolicyScratch scratch0 = base_scratch.forLayer(0u);
        DynamicPolicyScratch scratch = base_scratch.forLayer(layer);

        if (psb_cached && tid < participant_count)
        {
            s_participant_state_base[tid] =
                scratch0.fastArray<const std::uint64_t *>(
                    MoEOverlayDynamicPolicyField::participant_state_base)[tid];
        }
        __syncthreads();

        const std::uint64_t layer_row_base =
            static_cast<std::uint64_t>(layer) * expert_count;
        const std::uint64_t plane_stride =
            static_cast<std::uint64_t>(layer_count) * expert_count;

        /* Pass 1: single-pass coalesced bulk PCIe read of participant ownership
         * and 3 demand phases into SMEM (reusing demand-publisher phase-0 word). */
        std::uint64_t local_observations = 0u;
        std::uint32_t local_invalid = 0u;
        for (std::uint32_t expert = tid;
             expert < expert_count;
             expert += kControllerThreads)
        {
            std::uint32_t owner_count = 0u;
            std::int32_t owner = -1;
            bool captured_pub_phase0 = false;
            std::uint64_t pub_phase0_word = 0u;
            const std::uint64_t row_offset = layer_row_base + expert;
            for (std::uint32_t vertex = 0u; vertex < target_count; ++vertex)
            {
                MoEOverlayLogicalTargetSnapshot snapshot{};
                if (targets_cached && psb_cached)
                {
                    const auto &t = s_hdr.targets[vertex];
                    snapshot = moeOverlayFoldLogicalTargetSnapshot(
                        t.is_cohort != 0u,
                        t.member_count,
                        [&](std::uint32_t member)
                        {
                            const std::uint32_t participant =
                                s_hdr.member_pids[t.first_member + member];
                            const std::uint64_t word = loadAcquiredPeerBulk(
                                s_participant_state_base[participant] +
                                row_offset);
                            if (participant == pub_pid)
                            {
                                pub_phase0_word = word;
                                captured_pub_phase0 = true;
                            }
                            return word;
                        });
                }
                else
                {
                    snapshot = logicalPolicySnapshot(
                        binding, scratch0, vertex, layer, expert);
                }
                if (!snapshot.valid)
                {
                    local_invalid = 1u;
                    break;
                }
                if (snapshot.authoritative)
                {
                    owner = static_cast<std::int32_t>(vertex);
                    ++owner_count;
                }
            }
            if (local_invalid != 0u || owner_count != 1u)
            {
                local_invalid = 1u;
                continue;
            }

            std::uint64_t expert_window_delta = 0u;
#pragma unroll
            for (std::uint32_t phase = 0u;
                 phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                 ++phase)
            {
                std::uint64_t raw_word = 0u;
                if (phase == 0u && captured_pub_phase0)
                {
                    raw_word = pub_phase0_word;
                }
                else
                {
                    const std::uint64_t offset =
                        static_cast<std::uint64_t>(phase) * plane_stride +
                        row_offset;
                    raw_word = loadAcquiredPeerBulk(
                        s_hdr.demand_pub_base + offset);
                }
                const std::uint64_t delta =
                    moe_rebalance_policy::collectedStateActivationCount(
                        raw_word);
                s_phase_expert[phase][expert] = delta;
                if ((active_sources & (1u << phase)) != 0u)
                {
                    expert_window_delta =
                        saturatingAdd(expert_window_delta, delta);
                }
            }
            local_observations =
                saturatingAdd(local_observations, expert_window_delta);
            s_cur_owner[expert] = static_cast<std::int16_t>(owner);
            s_des_owner[expert] = static_cast<std::int16_t>(-1);
            s_adm_elig[expert] = 1u;
            s_stage.pass12.win_delta_sat[expert] =
                expert_window_delta > 0xffffffffull
                    ? 0xffffffffu
                    : static_cast<std::uint32_t>(expert_window_delta);
        }

        s_stage.pass12.obs_reduce[tid] = local_observations;
        s_stage.pass12.invalid_reduce[tid] = local_invalid;
        __syncthreads();
        for (std::uint32_t stride = kControllerThreads / 2u;
             stride != 0u;
             stride >>= 1u)
        {
            if (tid < stride)
            {
                s_stage.pass12.obs_reduce[tid] = saturatingAdd(
                    s_stage.pass12.obs_reduce[tid],
                    s_stage.pass12.obs_reduce[tid + stride]);
                s_stage.pass12.invalid_reduce[tid] |=
                    s_stage.pass12.invalid_reduce[tid + stride];
            }
            __syncthreads();
        }

        auto *const summaries_out =
            base_scratch.fastArray<MoEOverlayDynamicLayerPrepSummary>(
                MoEOverlayDynamicPolicyField::layer_summaries);

        if (s_stage.pass12.invalid_reduce[0] != 0u)
        {
            if (tid == 0u)
            {
                MoEOverlayDynamicLayerPrepSummary summary{};
                summary.status = 3u;
                summaries_out[layer] = summary;
            }
            return;
        }

        /* Pass 2: update EWMA demand history (skipping unchanged/0->0 PCIe
         * stores) and vectorized 32-bit admission filter using SMEM deltas. */
        const std::uint64_t layer_observations = s_stage.pass12.obs_reduce[0];
        if (tid == 0u)
        {
            s_do_admission_decay = 0u;
            if (economy_ready && layer_observations > 0u)
            {
                const std::uint32_t next_wave =
                    loadAcquiredPeerBulk(
                        binding.admission_wave_counters + layer) +
                    1u;
                binding.admission_wave_counters[layer] = next_wave;
                if (s_hdr.admission_decay_wave_period > 0u &&
                    (next_wave % s_hdr.admission_decay_wave_period) == 0u)
                {
                    s_do_admission_decay = 1u;
                }
            }
        }
        __syncthreads();

        if (layer_observations > 0u)
        {
            const std::uint32_t w_hist = s_hdr.historical_window_weight;
            const std::uint32_t w_curr = s_hdr.current_window_weight;
            for (std::uint32_t expert = tid;
                 expert < expert_count;
                 expert += kControllerThreads)
            {
                const std::uint64_t row_offset = layer_row_base + expert;
                std::uint64_t combined_count = 0u;
#pragma unroll
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                     ++phase)
                {
                    const std::uint64_t offset =
                        static_cast<std::uint64_t>(phase) * plane_stride +
                        row_offset;
                    const std::uint64_t delta = s_phase_expert[phase][expert];
                    const std::uint64_t old_val =
                        loadAcquiredPeerBulk(binding.demand_history + offset);
                    if (old_val == 0u && delta == 0u)
                    {
                        s_phase_expert[phase][expert] = 0u;
                    }
                    else
                    {
                        const auto update =
                            moeOverlayUpdateDeviceDemandHistoryEwma(
                                old_val,
                                combined_count,
                                delta,
                                w_hist,
                                w_curr);
                        if (update.updated_phase_count != old_val)
                        {
                            binding.demand_history[offset] =
                                update.updated_phase_count;
                        }
                        const bool priced =
                            (active_sources & (1u << phase)) != 0u;
                        s_phase_expert[phase][expert] =
                            priced ? update.updated_phase_count : 0u;
                        if (priced)
                            combined_count = update.combined_count;
                    }
                }
                s_expert_counts[expert] = combined_count;
            }

            if (economy_ready)
            {
                const std::uint32_t layer_filter_bytes =
                    moe_rebalance_policy::moeOverlayAdmissionFilterLayerBytes(
                        expert_count);
                const std::uint64_t layer_filter_base =
                    static_cast<std::uint64_t>(layer) * layer_filter_bytes;
                const bool do_decay = s_do_admission_decay != 0u;
                const std::uint32_t min_hits = s_hdr.admission_min_hits;
                const std::uint32_t min_seen = s_hdr.admission_min_seen;
                const auto filter_addr = reinterpret_cast<std::uintptr_t>(
                    binding.admission_filter + layer_filter_base);
                if ((filter_addr & 3u) == 0u &&
                    (layer_filter_bytes & 3u) == 0u)
                {
                    const std::uint32_t word_count = layer_filter_bytes >> 2u;
                    auto *const filter_words = reinterpret_cast<std::uint32_t *>(
                        binding.admission_filter + layer_filter_base);
                    for (std::uint32_t w = tid;
                         w < word_count;
                         w += kControllerThreads)
                    {
                        const std::uint32_t old_word =
                            loadAcquiredPeerBulk(filter_words + w);
                        std::uint32_t new_word = 0u;
#pragma unroll
                        for (std::uint32_t b = 0u; b < 4u; ++b)
                        {
                            std::uint8_t packed = static_cast<std::uint8_t>(
                                (old_word >> (b * 8u)) & 0xffu);
                            const std::uint32_t e_base = (w * 4u + b) * 4u;
#pragma unroll
                            for (std::uint32_t lane = 0u; lane < 4u; ++lane)
                            {
                                const std::uint32_t e = e_base + lane;
                                if (e >= expert_count)
                                    break;
                                const std::uint64_t window_delta =
                                    s_stage.pass12.win_delta_sat[e];
                                packed = moe_rebalance_policy::
                                    moeOverlayAdmissionFilterUpdateLane(
                                        packed, lane, window_delta > 0u);
                                const std::uint32_t seen = moe_rebalance_policy::
                                    moeOverlayAdmissionFilterGetSeen(
                                        packed, lane);
                                s_adm_elig[e] = moe_rebalance_policy::
                                                    moeOverlayAdmissionEligible(
                                                        window_delta,
                                                        seen,
                                                        min_hits,
                                                        min_seen)
                                                    ? 1u
                                                    : 0u;
                            }
                            if (do_decay)
                            {
                                packed = moe_rebalance_policy::
                                    moeOverlayAdmissionFilterDecayByte(packed);
                            }
                            new_word |= static_cast<std::uint32_t>(packed)
                                        << (b * 8u);
                        }
                        if (new_word != old_word)
                            filter_words[w] = new_word;
                    }
                }
                else
                {
                    for (std::uint32_t byte_idx = tid;
                         byte_idx < layer_filter_bytes;
                         byte_idx += kControllerThreads)
                    {
                        const std::uint8_t old_byte =
                            binding.admission_filter[layer_filter_base +
                                                     byte_idx];
                        std::uint8_t packed = old_byte;
                        const std::uint32_t e_base = byte_idx * 4u;
                        for (std::uint32_t lane = 0u;
                             lane < 4u && e_base + lane < expert_count;
                             ++lane)
                        {
                            const std::uint32_t e = e_base + lane;
                            const std::uint64_t window_delta =
                                s_stage.pass12.win_delta_sat[e];
                            packed = moe_rebalance_policy::
                                moeOverlayAdmissionFilterUpdateLane(
                                    packed, lane, window_delta > 0u);
                            const std::uint32_t seen = moe_rebalance_policy::
                                moeOverlayAdmissionFilterGetSeen(packed, lane);
                            s_adm_elig[e] =
                                moe_rebalance_policy::moeOverlayAdmissionEligible(
                                    window_delta, seen, min_hits, min_seen)
                                    ? 1u
                                    : 0u;
                        }
                        if (do_decay)
                        {
                            packed = moe_rebalance_policy::
                                moeOverlayAdmissionFilterDecayByte(packed);
                        }
                        if (packed != old_byte)
                        {
                            binding.admission_filter[layer_filter_base +
                                                     byte_idx] = packed;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (!economy_ready || layer_observations < s_hdr.minimum_observations)
        {
            if (tid == 0u)
            {
                MoEOverlayDynamicLayerPrepSummary summary{};
                summary.observations = layer_observations;
                summary.status = 0u;
                summary.priority_count = s_hdr.priority_count;
                summaries_out[layer] = summary;
            }
            return;
        }

        /* Pass 3: parallel economy table loads + parallel exact rank sort in
         * SMEM (s_stage.pass12 is dead after the barrier above). */
        const std::uint64_t last_moved_layer_base =
            static_cast<std::uint64_t>(layer) * expert_count;
        for (std::uint32_t expert = tid;
             expert < expert_count;
             expert += kControllerThreads)
        {
            s_stage.pass34.last_moved[expert] = loadAcquiredPeerBulk(
                binding.economy_last_moved + last_moved_layer_base + expert);
            const std::uint64_t my_count = s_expert_counts[expert];
            std::uint32_t rank = 0u;
            for (std::uint32_t other = 0u; other < expert_count; ++other)
            {
                const std::uint64_t oc = s_expert_counts[other];
                if (oc > my_count || (oc == my_count && other < expert))
                    ++rank;
            }
            s_stage.pass34.ordered[rank] = static_cast<std::uint16_t>(expert);
        }

        const std::uint32_t service_entries =
            target_count * kMoEOverlayDeviceControllerDemandPhaseCount;
        std::uint64_t *const p_service = scratch.fastArray<std::uint64_t>(
            MoEOverlayDynamicPolicyField::service_cost);
        for (std::uint32_t idx = tid;
             idx < service_entries;
             idx += kControllerThreads)
        {
            const std::uint32_t target =
                idx / kMoEOverlayDeviceControllerDemandPhaseCount;
            const std::uint32_t phase_index =
                idx % kMoEOverlayDeviceControllerDemandPhaseCount;
            const std::uint64_t cost =
                dynamicEconomyServiceCost(binding, target, layer, phase_index);
            if constexpr (FastSmemTargets)
                s_service[target][phase_index] = cost;
            else
                p_service[idx] = cost;
        }

        const std::uint32_t pair_entries = target_count * target_count;
        std::uint64_t *const p_transfer = scratch.fastArray<std::uint64_t>(
            MoEOverlayDynamicPolicyField::migration_transfer_and_repack_ns);
        std::uint64_t *const p_interference = scratch.fastArray<std::uint64_t>(
            MoEOverlayDynamicPolicyField::migration_inference_interference_ns);
        for (std::uint32_t idx = tid;
             idx < pair_entries;
             idx += kControllerThreads)
        {
            const std::uint32_t source = idx / target_count;
            const std::uint32_t destination = idx % target_count;
            const auto movement = dynamicEconomyMigrationCost(
                binding, source, destination, layer);
            if constexpr (FastSmemTargets)
            {
                s_transfer[source][destination] =
                    movement.transfer_and_repack_ns;
                s_interference[source][destination] =
                    movement.inference_interference_ns;
            }
            else
            {
                p_transfer[idx] = movement.transfer_and_repack_ns;
                p_interference[idx] = movement.inference_interference_ns;
            }
        }

        // General >16-target topologies use VRAM scratch directly in Pass 4.
        if constexpr (!FastSmemTargets)
        {
            std::int32_t *const p_cur = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::current_owner);
            std::int32_t *const p_des = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::desired_owner);
            std::uint64_t *const p_cnt = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::expert_counts);
            std::uint64_t *const p_pe = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::phase_expert_counts);
            std::uint64_t *const p_lm = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::last_moved);
            std::uint8_t *const p_adm = scratch.fastArray<std::uint8_t>(
                MoEOverlayDynamicPolicyField::admission_eligible);
            for (std::uint32_t e = tid; e < expert_count; e += kControllerThreads)
            {
                p_cur[e] = static_cast<std::int32_t>(s_cur_owner[e]);
                p_des[e] = -1;
                p_cnt[e] = s_expert_counts[e];
                p_lm[e] = s_stage.pass34.last_moved[e];
                p_adm[e] = s_adm_elig[e];
                p_pe[e] = s_phase_expert[0][e];
                p_pe[expert_count + e] = s_phase_expert[1][e];
                p_pe[2u * expert_count + e] = s_phase_expert[2][e];
            }
            std::int32_t *const p_tprio = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::target_priority);
            std::int32_t *const p_ttier = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::target_tier);
            std::int32_t *const p_prios = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::priorities);
            const std::int32_t *const src_tprio =
                scratch0.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::target_priority);
            const std::int32_t *const src_ttier =
                scratch0.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::target_tier);
            const std::int32_t *const src_prios =
                scratch0.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::priorities);
            for (std::uint32_t t = tid; t < target_count; t += kControllerThreads)
            {
                p_tprio[t] = src_tprio[t];
                p_ttier[t] = src_ttier[t];
                if (t < s_hdr.priority_count)
                    p_prios[t] = src_prios[t];
            }
            if (tid == 0u)
            {
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::minimum_residency_generations)[0] =
                    s_hdr.minimum_residency_generations;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::payoff_horizon_tokens)[0] =
                    s_hdr.payoff_horizon_tokens;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::minimum_net_benefit_ns)[0] =
                    s_hdr.minimum_net_benefit_ns;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::token_period_ns)[0] =
                    s_hdr.token_period_ns;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::extra_async_delay_ns)[0] =
                    s_hdr.extra_async_delay_ns;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::publish_fence_ns)[0] =
                    s_hdr.publish_fence_ns;
            }
        }
        __syncthreads();

        /* Pass 4 (parallel across all layer blocks): SMEM-only greedy target
         * assignment, initial working score, and 1-pass cycle eligibility probe. */
        if (tid == 0u)
        {
            s_need_vram_flush = 0u;
            const std::uint32_t priority_count = s_hdr.priority_count;
            std::uint64_t layer_observed_activations = 0u;

            if constexpr (FastSmemTargets)
            {
                for (std::uint32_t p = 0u; p < target_count; ++p)
                {
                    s_quotas[p] = 0u;
                    s_working_load[p] = 0u;
#pragma unroll
                    for (std::uint32_t phase = 0u;
                         phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                         ++phase)
                    {
                        s_phase_target[phase][p] = 0u;
                    }
                }
                DynamicPlacementScore working_score{};
                for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                {
                    const auto owner_index =
                        static_cast<std::uint32_t>(s_cur_owner[expert]);
                    const std::uint64_t cnt = s_expert_counts[expert];
                    ++s_quotas[owner_index];
                    layer_observed_activations =
                        saturatingAdd(layer_observed_activations, cnt);
                    s_working_load[owner_index] =
                        saturatingAdd(s_working_load[owner_index], cnt);
                    working_score.priority_cost = saturatingAdd(
                        working_score.priority_cost,
                        saturatingMultiply(
                            cnt, s_hdr.target_priority_rank[owner_index]));
#pragma unroll
                    for (std::uint32_t phase = 0u;
                         phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                         ++phase)
                    {
                        s_phase_target[phase][owner_index] = saturatingAdd(
                            s_phase_target[phase][owner_index],
                            s_phase_expert[phase][expert]);
                    }
                }
                for (std::uint32_t r = 0u; r < priority_count; ++r)
                {
                    std::uint64_t maximum = 0u;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                    {
                        if (s_hdr.target_priority_rank[p] == r &&
                            s_working_load[p] > maximum)
                        {
                            maximum = s_working_load[p];
                        }
                    }
                    working_score.same_priority_makespan = saturatingAdd(
                        working_score.same_priority_makespan, maximum);
                }

                std::uint32_t assigned_total = 0u;
                bool greedy_ok = true;
                for (std::uint32_t priority_index = 0u;
                     priority_index < priority_count && greedy_ok;
                     ++priority_index)
                {
                    const std::int32_t priority_value =
                        s_hdr.priorities[priority_index];
                    std::uint32_t member_count = 0u;
                    std::uint32_t group_quota = 0u;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                    {
                        if (s_hdr.target_priority[p] == priority_value)
                        {
                            s_priority_targets[member_count] = p;
                            s_remaining[member_count] = s_quotas[p];
                            s_target_load[member_count] = 0u;
                            group_quota += s_quotas[p];
                            ++member_count;
                        }
                    }
                    std::uint32_t assigned_in_group = 0u;
                    for (std::uint32_t scan = 0u;
                         scan < expert_count &&
                         assigned_in_group < group_quota;
                         ++scan)
                    {
                        const std::uint32_t expert =
                            s_stage.pass34.ordered[scan];
                        if (s_des_owner[expert] != -1)
                            continue;
                        const std::int32_t current_priority =
                            s_hdr.target_priority[s_cur_owner[expert]];
                        if (current_priority > priority_value &&
                            s_adm_elig[expert] == 0u)
                        {
                            continue;
                        }
                        std::uint32_t selected = member_count;
                        for (std::uint32_t member = 0u;
                             member < member_count;
                             ++member)
                        {
                            if (s_remaining[member] == 0u)
                                continue;
                            if (selected == member_count ||
                                s_target_load[member] <
                                    s_target_load[selected] ||
                                (s_target_load[member] ==
                                     s_target_load[selected] &&
                                 s_priority_targets[member] <
                                     s_priority_targets[selected]))
                            {
                                selected = member;
                            }
                        }
                        if (selected == member_count)
                        {
                            greedy_ok = false;
                            break;
                        }
                        const std::int16_t assigned_target =
                            static_cast<std::int16_t>(
                                s_priority_targets[selected]);
                        s_des_owner[expert] = assigned_target;
                        --s_remaining[selected];
                        s_target_load[selected] = saturatingAdd(
                            s_target_load[selected], s_expert_counts[expert]);
                        ++assigned_in_group;
                        ++assigned_total;
                    }
                    if (assigned_in_group != group_quota)
                        greedy_ok = false;
                }

                auto &summary =
                    *reinterpret_cast<MoEOverlayDynamicLayerPrepSummary *>(
                        s_summary_raw);
                summary = MoEOverlayDynamicLayerPrepSummary{};
                summary.observations = layer_observations;
                summary.priority_count = priority_count;
                if (!greedy_ok || assigned_total != expert_count)
                {
                    summary.status = 4u;
                    summaries_out[layer] = summary;
                }
                else
                {
                    bool working_load_saturated =
                        working_score.priority_cost == ~0ull;
                    if (!working_load_saturated)
                    {
                        for (std::uint32_t p = 0u; p < target_count; ++p)
                        {
                            if (s_working_load[p] == ~0ull)
                            {
                                working_load_saturated = true;
                                break;
                            }
                        }
                    }
                    summary.priority_cost_before = working_score.priority_cost;
                    summary.same_priority_makespan_before =
                        working_score.same_priority_makespan;
                    summary.working_load_saturated =
                        working_load_saturated ? 1u : 0u;

                    if (s_hdr.maximum_cycles_per_layer == 0u)
                    {
                        summary.status = 1u;
                        summaries_out[layer] = summary;
                    }
                    else
                    {
                        const bool use_knapsack =
                            s_hdr.economy_ready != 0u &&
                            s_hdr.token_period_ns > 0u &&
                            s_hdr.layer_count > 1u &&
                            s_hdr.layer_count <= moe_rebalance_policy::kMaxKnapsackLayers &&
                            s_hdr.maximum_cycles >= 3u &&
                            s_hdr.maximum_cycles <= moe_rebalance_policy::kMaxKnapsackSlots &&
                            s_hdr.maximum_cycles_per_layer > 0u &&
                            s_hdr.maximum_cycles_per_layer <
                                moe_rebalance_policy::kMaxKnapsackMenuOptions;
                        const std::uint32_t max_menu_steps = use_knapsack
                            ? (s_hdr.maximum_cycles_per_layer <
                                       (moe_rebalance_policy::kMaxKnapsackMenuOptions - 1u)
                                   ? s_hdr.maximum_cycles_per_layer
                                   : (moe_rebalance_policy::kMaxKnapsackMenuOptions - 1u))
                            : 1u;
                        summary.knapsack_menu = moe_rebalance_policy::MultiLayerKnapsackMenu{};
                        std::uint32_t undo_count = 0u;
                        bool saved_phase_targets = false;
                        std::uint64_t cum_net_benefit = 0u;
                        std::uint32_t cum_commands = 0u;
                        bool found_eligible = false;
                        DynamicPlacementScore sim_working_score = working_score;
                        bool sim_load_saturated = working_load_saturated;

                        for (std::uint32_t step = 0u; step < max_menu_steps; ++step)
                        {
                            // Precompute phase critical paths & skew mask for current state.
                            std::uint64_t before_critical_path
                                [kMoEOverlayDeviceControllerDemandPhaseCount];
#pragma unroll
                            for (std::uint32_t phase = 0u;
                                 phase <
                                 kMoEOverlayDeviceControllerDemandPhaseCount;
                                 ++phase)
                            {
                                std::uint64_t best = 0u;
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                {
                                    const std::uint64_t svc = saturatingMultiply(
                                        s_phase_target[phase][p],
                                        s_service[p][phase]);
                                    if (svc > best)
                                        best = svc;
                                }
                                before_critical_path[phase] = best;
                            }
                            std::uint64_t imbalanced_priority_mask = 0u;
                            for (std::uint32_t r = 0u; r < priority_count; ++r)
                            {
                                if (moe_rebalance_policy::
                                        samePriorityLoadIsImbalanced(
                                            s_working_load,
                                            s_hdr.target_priority,
                                            target_count,
                                            s_hdr.priorities[r],
                                            s_hdr.imbalance_threshold_per_mille))
                                {
                                    imbalanced_priority_mask |=
                                        (std::uint64_t{1u} << r);
                                }
                            }

                            const std::uint32_t pair_slots =
                                target_count * target_count;
                            for (std::uint32_t idx = 0u; idx < pair_slots; ++idx)
                            {
                                s_stage.pass34.pair_head[idx] =
                                    kDynamicAuthorCompressedEdgeNone;
                                s_stage.pass34.dead_pair[idx] = 0u;
                            }
                            for (std::uint32_t rev = expert_count; rev != 0u; --rev)
                            {
                                const std::uint32_t expert = rev - 1u;
                                s_stage.pass34.enum_flag[expert] = 0u;
                                const auto u = static_cast<std::uint32_t>(
                                    s_cur_owner[expert]);
                                const auto v = static_cast<std::uint32_t>(
                                    s_des_owner[expert]);
                                if (u == v)
                                    continue;
                                const std::uint32_t slot = u * target_count + v;
                                s_stage.pass34.pair_next[expert] =
                                    s_stage.pass34.pair_head[slot];
                                s_stage.pass34.pair_head[slot] =
                                    static_cast<std::uint16_t>(expert);
                            }

                            std::uint32_t best_len = 0u;
                            DynamicCycleEconomyScore best_econ{};
                            DynamicPlacementScore best_score{};
                            std::uint32_t search_first = 0u;
                            while (true)
                            {
                                const std::uint32_t cycle_length =
                                    findCompressedDynamicCycle(
                                        target_count,
                                        expert_count,
                                        search_first,
                                        s_cur_owner,
                                        s_des_owner,
                                        s_stage.pass34.enum_flag,
                                        s_stage.pass34.pair_head,
                                        s_stage.pass34.pair_next,
                                        s_stage.pass34.dead_pair,
                                        s_stage.pass34.dfs_visited,
                                        s_stage.pass34.dfs_sources,
                                        s_stage.pass34.dfs_min_edge,
                                        s_stage.pass34.cycle);
                                if (cycle_length == 0u)
                                    break;
                                search_first = s_stage.pass34.cycle[0] + 1u;
                                if (step == 0u &&
                                    cycle_length > summary.max_checked_cycle_len)
                                {
                                    summary.max_checked_cycle_len = cycle_length;
                                }
                                for (std::uint32_t edge = 0u;
                                     edge < cycle_length;
                                     ++edge)
                                {
                                    s_stage.pass34.enum_flag
                                        [s_stage.pass34.cycle[edge]] = 1u;
                                }
                                if (cum_commands + cycle_length >
                                    s_hdr.maximum_commands)
                                {
                                    continue;
                                }

                                const DynamicPlacementScore candidate_score =
                                    computeCandidateLayerScoreSmem(
                                        scratch,
                                        sim_working_score,
                                        sim_load_saturated,
                                        s_stage.pass34.cycle,
                                        cycle_length,
                                        target_count,
                                        expert_count,
                                        priority_count,
                                        s_cur_owner,
                                        s_des_owner,
                                        s_working_load,
                                        s_candidate_load,
                                        s_hdr.target_priority_rank,
                                        s_expert_counts);
                                const bool improves_priority =
                                    candidate_score.priority_cost <
                                    sim_working_score.priority_cost;
                                bool targets_skew = false;
                                if (!improves_priority &&
                                    imbalanced_priority_mask != 0u)
                                {
                                    bool same_rank = true;
                                    std::uint32_t cycle_rank = 0u;
                                    for (std::uint32_t edge = 0u;
                                         edge < cycle_length;
                                         ++edge)
                                    {
                                        const std::uint32_t e =
                                            s_stage.pass34.cycle[edge];
                                        const std::uint32_t sr =
                                            s_hdr.target_priority_rank
                                                [s_cur_owner[e]];
                                        const std::uint32_t dr =
                                            s_hdr.target_priority_rank
                                                [s_des_owner[e]];
                                        if (sr != dr ||
                                            (edge > 0u && sr != cycle_rank))
                                        {
                                            same_rank = false;
                                            break;
                                        }
                                        cycle_rank = sr;
                                    }
                                    targets_skew = same_rank &&
                                        ((imbalanced_priority_mask &
                                          (std::uint64_t{1u} << cycle_rank)) != 0u);
                                }
                                if (!improves_priority && !targets_skew)
                                {
                                    if (step == 0u)
                                        ++summary.rejected_cycles;
                                    continue;
                                }

                                const DynamicCycleEconomyScore economy =
                                    scoreDynamicCycleEconomySmem(
                                        s_hdr,
                                        s_stage.pass34.cycle,
                                        cycle_length,
                                        target_count,
                                        layer_observed_activations,
                                        before_critical_path,
                                        s_cur_owner,
                                        s_des_owner,
                                        s_expert_counts,
                                        s_phase_expert,
                                        s_phase_target,
                                        s_service,
                                        s_transfer,
                                        s_interference,
                                        s_stage.pass34.last_moved,
                                        s_candidate_load);
                                if (step == 0u)
                                {
                                    summary.residency_rejected_cycles +=
                                        economy.residency_eligible ? 0u : 1u;
                                    summary.phase_tradeoff_candidates +=
                                        economy.phase_non_regressing ? 0u : 1u;
                                    summary.improvement_floor_rejected_cycles +=
                                        economy.improvement_floor_met ? 0u : 1u;
                                    summary.payoff_rejected_cycles +=
                                        (economy.improvement_floor_met &&
                                         !economy.payoff_eligible)
                                            ? 1u
                                            : 0u;
                                }
                                if (!economy.eligible())
                                {
                                    if (step == 0u)
                                        ++summary.rejected_cycles;
                                    continue;
                                }

                                found_eligible = true;
                                if (!use_knapsack)
                                    break;
                                if (best_len == 0u ||
                                    dynamicEconomyScoreBetter(economy, best_econ))
                                {
                                    best_len = cycle_length;
                                    best_econ = economy;
                                    best_score = candidate_score;
                                    for (std::uint32_t edge = 0u;
                                         edge < cycle_length;
                                         ++edge)
                                    {
                                        s_stage.pass34.best_cycle[edge] =
                                            s_stage.pass34.cycle[edge];
                                    }
                                }
                            }

                            if (!use_knapsack || best_len == 0u)
                                break;

                            cum_net_benefit = saturatingAdd(
                                cum_net_benefit,
                                best_econ.projected_net_benefit_ns);
                            cum_commands += best_len;
                            const std::uint32_t opt_idx = step + 1u;
                            summary.knapsack_menu.cycles[opt_idx] =
                                static_cast<std::uint8_t>(opt_idx);
                            summary.knapsack_menu.commands[opt_idx] =
                                static_cast<std::uint8_t>(
                                    cum_commands > 255u ? 255u : cum_commands);
                            summary.knapsack_menu.net_benefit_ns[opt_idx] =
                                cum_net_benefit;
                            summary.knapsack_menu.option_count =
                                static_cast<std::uint8_t>(opt_idx + 1u);

                            if (step + 1u >= max_menu_steps)
                                break;

                            if (!saved_phase_targets)
                            {
#pragma unroll
                                for (std::uint32_t phase = 0u;
                                     phase <
                                     kMoEOverlayDeviceControllerDemandPhaseCount;
                                     ++phase)
                                {
                                    for (std::uint32_t p = 0u; p < target_count; ++p)
                                    {
                                        s_stage.pass34.saved_phase_target[phase][p] =
                                            s_phase_target[phase][p];
                                    }
                                }
                                saved_phase_targets = true;
                            }
                            for (std::uint32_t edge = 0u; edge < best_len; ++edge)
                            {
                                const std::uint32_t e =
                                    s_stage.pass34.best_cycle[edge];
                                s_stage.pass34.undo_expert[undo_count] =
                                    static_cast<std::uint16_t>(e);
                                s_stage.pass34.undo_owner[undo_count] =
                                    s_cur_owner[e];
                                ++undo_count;
                                s_cur_owner[e] = s_des_owner[e];
                            }
#pragma unroll
                            for (std::uint32_t phase = 0u;
                                 phase <
                                 kMoEOverlayDeviceControllerDemandPhaseCount;
                                 ++phase)
                            {
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                    s_phase_target[phase][p] = 0u;
                                for (std::uint32_t e = 0u; e < expert_count; ++e)
                                {
                                    const auto ow = static_cast<std::uint32_t>(
                                        s_cur_owner[e]);
                                    s_phase_target[phase][ow] = saturatingAdd(
                                        s_phase_target[phase][ow],
                                        s_phase_expert[phase][e]);
                                }
                            }
                            for (std::uint32_t p = 0u; p < target_count; ++p)
                                s_working_load[p] = 0u;
                            for (std::uint32_t e = 0u; e < expert_count; ++e)
                            {
                                const auto ow =
                                    static_cast<std::uint32_t>(s_cur_owner[e]);
                                s_working_load[ow] = saturatingAdd(
                                    s_working_load[ow], s_expert_counts[e]);
                            }
                            sim_working_score = best_score;
                            sim_load_saturated =
                                best_score.priority_cost == ~0ull;
                            if (!sim_load_saturated)
                            {
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                {
                                    if (s_working_load[p] == ~0ull)
                                    {
                                        sim_load_saturated = true;
                                        break;
                                    }
                                }
                            }
                        }

                        if (undo_count > 0u)
                        {
                            for (std::uint32_t u = undo_count; u > 0u; --u)
                            {
                                const std::uint32_t idx = u - 1u;
                                s_cur_owner[s_stage.pass34.undo_expert[idx]] =
                                    s_stage.pass34.undo_owner[idx];
                            }
#pragma unroll
                            for (std::uint32_t phase = 0u;
                                 phase <
                                 kMoEOverlayDeviceControllerDemandPhaseCount;
                                 ++phase)
                            {
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                {
                                    s_phase_target[phase][p] =
                                        s_stage.pass34.saved_phase_target[phase][p];
                                }
                            }
                        }

                        summary.status = found_eligible ? 2u : 1u;
                        summaries_out[layer] = summary;
                        if (found_eligible ||
                            summary.max_checked_cycle_len > 0u)
                        {
                            s_need_vram_flush = 1u;
                        }
                    }
                }
            }
            else
            {
                // General exact path for topologies with >16 logical targets.
                std::uint32_t *const p_quotas = scratch.fastArray<std::uint32_t>(
                    MoEOverlayDynamicPolicyField::quotas);
                std::uint32_t *const p_rem = scratch.fastArray<std::uint32_t>(
                    MoEOverlayDynamicPolicyField::remaining);
                std::uint32_t *const p_pt = scratch.fastArray<std::uint32_t>(
                    MoEOverlayDynamicPolicyField::priority_targets);
                std::uint64_t *const p_tload = scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::target_load);
                std::uint64_t *const p_ptarget =
                    scratch.fastArray<std::uint64_t>(
                        MoEOverlayDynamicPolicyField::phase_target_load);
                std::int32_t *const p_cur = scratch.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::current_owner);
                std::int32_t *const p_des = scratch.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::desired_owner);
                const std::int32_t *const p_tprio =
                    scratch.fastArray<std::int32_t>(
                        MoEOverlayDynamicPolicyField::target_priority);
                const std::int32_t *const p_prios =
                    scratch.fastArray<std::int32_t>(
                        MoEOverlayDynamicPolicyField::priorities);

                for (std::uint32_t p = 0u; p < target_count; ++p)
                {
                    p_quotas[p] = 0u;
#pragma unroll
                    for (std::uint32_t phase = 0u;
                         phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                         ++phase)
                    {
                        p_ptarget[phase * target_count + p] = 0u;
                    }
                    if (p < kDynamicAuthorMaxCachedTargets)
                        s_working_load[p] = 0u;
                }
                for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                {
                    const auto owner_index =
                        static_cast<std::uint32_t>(p_cur[expert]);
                    const std::uint64_t cnt = s_expert_counts[expert];
                    ++p_quotas[owner_index];
                    layer_observed_activations =
                        saturatingAdd(layer_observed_activations, cnt);
                    if (owner_index < kDynamicAuthorMaxCachedTargets)
                    {
                        s_working_load[owner_index] =
                            saturatingAdd(s_working_load[owner_index], cnt);
                    }
#pragma unroll
                    for (std::uint32_t phase = 0u;
                         phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                         ++phase)
                    {
                        p_ptarget[phase * target_count + owner_index] =
                            saturatingAdd(
                                p_ptarget[phase * target_count + owner_index],
                                s_phase_expert[phase][expert]);
                    }
                }

                std::uint32_t assigned_total = 0u;
                bool greedy_ok = true;
                for (std::uint32_t priority_index = 0u;
                     priority_index < priority_count && greedy_ok;
                     ++priority_index)
                {
                    const std::int32_t priority_value = p_prios[priority_index];
                    std::uint32_t member_count = 0u;
                    std::uint32_t group_quota = 0u;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                    {
                        if (p_tprio[p] == priority_value)
                        {
                            p_pt[member_count] = p;
                            p_rem[member_count] = p_quotas[p];
                            p_tload[member_count] = 0u;
                            group_quota += p_quotas[p];
                            ++member_count;
                        }
                    }
                    std::uint32_t assigned_in_group = 0u;
                    for (std::uint32_t scan = 0u;
                         scan < expert_count &&
                         assigned_in_group < group_quota;
                         ++scan)
                    {
                        const std::uint32_t expert =
                            s_stage.pass34.ordered[scan];
                        if (p_des[expert] != -1)
                            continue;
                        const std::int32_t current_priority =
                            p_tprio[p_cur[expert]];
                        if (current_priority > priority_value &&
                            s_adm_elig[expert] == 0u)
                        {
                            continue;
                        }
                        std::uint32_t selected = member_count;
                        for (std::uint32_t member = 0u;
                             member < member_count;
                             ++member)
                        {
                            if (p_rem[member] == 0u)
                                continue;
                            if (selected == member_count ||
                                p_tload[member] < p_tload[selected] ||
                                (p_tload[member] == p_tload[selected] &&
                                 p_pt[member] < p_pt[selected]))
                            {
                                selected = member;
                            }
                        }
                        if (selected == member_count)
                        {
                            greedy_ok = false;
                            break;
                        }
                        const std::int32_t assigned_target =
                            static_cast<std::int32_t>(p_pt[selected]);
                        p_des[expert] = assigned_target;
                        s_des_owner[expert] =
                            static_cast<std::int16_t>(assigned_target);
                        --p_rem[selected];
                        p_tload[selected] = saturatingAdd(
                            p_tload[selected], s_expert_counts[expert]);
                        ++assigned_in_group;
                        ++assigned_total;
                    }
                    if (assigned_in_group != group_quota)
                        greedy_ok = false;
                }

                auto &summary =
                    *reinterpret_cast<MoEOverlayDynamicLayerPrepSummary *>(
                        s_summary_raw);
                summary = MoEOverlayDynamicLayerPrepSummary{};
                summary.observations = layer_observations;
                summary.priority_count = priority_count;
                if (!greedy_ok || assigned_total != expert_count)
                {
                    summary.status = 4u;
                    summaries_out[layer] = summary;
                }
                else
                {
                    const DynamicPlacementScore working_score =
                        scoreDynamicLayer(
                            scratch,
                            p_cur,
                            target_count,
                            expert_count,
                            priority_count);
                    bool working_load_saturated =
                        target_count > kDynamicAuthorMaxCachedTargets ||
                        working_score.priority_cost == ~0ull;
                    if (!working_load_saturated)
                    {
                        for (std::uint32_t p = 0u; p < target_count; ++p)
                        {
                            if (s_working_load[p] == ~0ull)
                            {
                                working_load_saturated = true;
                                break;
                            }
                        }
                    }
                    summary.priority_cost_before = working_score.priority_cost;
                    summary.same_priority_makespan_before =
                        working_score.same_priority_makespan;
                    summary.working_load_saturated =
                        working_load_saturated ? 1u : 0u;

                    if (s_hdr.maximum_cycles_per_layer == 0u)
                    {
                        summary.status = 1u;
                        summaries_out[layer] = summary;
                    }
                    else
                    {
                        const bool use_compressed_search =
                            target_count <= kDynamicAuthorMaxCompressedTargets;
                        const bool use_knapsack =
                            s_hdr.economy_ready != 0u &&
                            s_hdr.token_period_ns > 0u &&
                            s_hdr.layer_count > 1u &&
                            s_hdr.layer_count <= moe_rebalance_policy::kMaxKnapsackLayers &&
                            s_hdr.maximum_cycles >= 3u &&
                            s_hdr.maximum_cycles <= moe_rebalance_policy::kMaxKnapsackSlots &&
                            s_hdr.maximum_cycles_per_layer > 0u &&
                            s_hdr.maximum_cycles_per_layer <
                                moe_rebalance_policy::kMaxKnapsackMenuOptions;
                        const std::uint32_t max_menu_steps = use_knapsack
                            ? (s_hdr.maximum_cycles_per_layer <
                                       (moe_rebalance_policy::kMaxKnapsackMenuOptions - 1u)
                                   ? s_hdr.maximum_cycles_per_layer
                                   : (moe_rebalance_policy::kMaxKnapsackMenuOptions - 1u))
                            : 1u;
                        summary.knapsack_menu = moe_rebalance_policy::MultiLayerKnapsackMenu{};
                        std::uint32_t *const cycle_out =
                            scratch.fastArray<std::uint32_t>(
                                MoEOverlayDynamicPolicyField::cycle);
                        std::uint32_t *const best_cycle_out =
                            scratch.fastArray<std::uint32_t>(
                                MoEOverlayDynamicPolicyField::best_cycle);
                        std::int32_t *const saved_cur =
                            scratch.fastArray<std::int32_t>(
                                MoEOverlayDynamicPolicyField::candidate_owner);
                        std::uint8_t *const enum_out =
                            scratch.fastArray<std::uint8_t>(
                                MoEOverlayDynamicPolicyField::enumerated);
                        const std::uint64_t *const p_pe =
                            scratch.fastArray<std::uint64_t>(
                                MoEOverlayDynamicPolicyField::phase_expert_counts);
                        bool saved_initial_owners = false;
                        std::uint64_t cum_net_benefit = 0u;
                        std::uint32_t cum_commands = 0u;
                        bool found_eligible = false;
                        DynamicPlacementScore sim_working_score = working_score;
                        bool sim_load_saturated = working_load_saturated;

                        for (std::uint32_t step = 0u; step < max_menu_steps; ++step)
                        {
                            if (use_compressed_search)
                            {
                                const std::uint32_t pair_slots =
                                    target_count * target_count;
                                for (std::uint32_t idx = 0u;
                                     idx < pair_slots;
                                     ++idx)
                                {
                                    s_stage.pass34.pair_head[idx] =
                                        kDynamicAuthorCompressedEdgeNone;
                                    s_stage.pass34.dead_pair[idx] = 0u;
                                }
                                for (std::uint32_t rev = expert_count;
                                     rev != 0u;
                                     --rev)
                                {
                                    const std::uint32_t expert = rev - 1u;
                                    s_stage.pass34.enum_flag[expert] = 0u;
                                    const auto u = static_cast<std::uint32_t>(
                                        s_cur_owner[expert]);
                                    const auto v = static_cast<std::uint32_t>(
                                        s_des_owner[expert]);
                                    if (u == v)
                                        continue;
                                    const std::uint32_t slot = u * target_count + v;
                                    s_stage.pass34.pair_next[expert] =
                                        s_stage.pass34.pair_head[slot];
                                    s_stage.pass34.pair_head[slot] =
                                        static_cast<std::uint16_t>(expert);
                                }
                            }
                            else
                            {
                                for (std::uint32_t e = 0u; e < expert_count; ++e)
                                    enum_out[e] = 0u;
                            }

                            std::uint32_t best_len = 0u;
                            DynamicCycleEconomyScore best_econ{};
                            DynamicPlacementScore best_score{};
                            std::uint32_t search_first = 0u;
                            while (true)
                            {
                                const std::uint32_t cycle_length =
                                    use_compressed_search
                                        ? findCompressedDynamicCycle(
                                              target_count,
                                              expert_count,
                                              search_first,
                                              s_cur_owner,
                                              s_des_owner,
                                              s_stage.pass34.enum_flag,
                                              s_stage.pass34.pair_head,
                                              s_stage.pass34.pair_next,
                                              s_stage.pass34.dead_pair,
                                              s_stage.pass34.dfs_visited,
                                              s_stage.pass34.dfs_sources,
                                              s_stage.pass34.dfs_min_edge,
                                              cycle_out)
                                        : findDynamicCycle(
                                              scratch,
                                              enum_out,
                                              target_count,
                                              expert_count,
                                              search_first);
                                if (cycle_length == 0u)
                                    break;
                                search_first = cycle_out[0] + 1u;
                                if (step == 0u &&
                                    cycle_length > summary.max_checked_cycle_len)
                                {
                                    summary.max_checked_cycle_len = cycle_length;
                                }
                                for (std::uint32_t edge = 0u;
                                     edge < cycle_length;
                                     ++edge)
                                {
                                    const std::uint32_t e = cycle_out[edge];
                                    if (use_compressed_search)
                                        s_stage.pass34.enum_flag[e] = 1u;
                                    else
                                        enum_out[e] = 1u;
                                }
                                if (cum_commands + cycle_length >
                                    s_hdr.maximum_commands)
                                {
                                    continue;
                                }

                                const DynamicPlacementScore candidate_score =
                                    computeCandidateLayerScoreSmem(
                                        scratch,
                                        sim_working_score,
                                        sim_load_saturated,
                                        cycle_out,
                                        cycle_length,
                                        target_count,
                                        expert_count,
                                        priority_count,
                                        s_cur_owner,
                                        s_des_owner,
                                        s_working_load,
                                        s_candidate_load,
                                        s_hdr.target_priority_rank,
                                        s_expert_counts);
                                const bool improves_priority =
                                    candidate_score.priority_cost <
                                    sim_working_score.priority_cost;
                                const bool targets_skew =
                                    !improves_priority &&
                                    samePriorityDynamicCycleIsEligible(
                                        scratch,
                                        cycle_length,
                                        target_count,
                                        expert_count,
                                        s_hdr.imbalance_threshold_per_mille,
                                        sim_load_saturated ? nullptr
                                                           : s_working_load);
                                if (!improves_priority && !targets_skew)
                                {
                                    if (step == 0u)
                                        ++summary.rejected_cycles;
                                    continue;
                                }

                                const DynamicCycleEconomyScore economy =
                                    scoreDynamicCycleEconomy(
                                        binding,
                                        scratch,
                                        cycle_length,
                                        layer,
                                        target_count,
                                        expert_count,
                                        s_hdr.transaction,
                                        s_hdr.minimum_improvement_per_mille,
                                        &layer_observed_activations,
                                        s_hdr.routed_experts_per_token,
                                        priority_count,
                                        s_hdr.score_margin_permille);
                                if (step == 0u)
                                {
                                    summary.residency_rejected_cycles +=
                                        economy.residency_eligible ? 0u : 1u;
                                    summary.phase_tradeoff_candidates +=
                                        economy.phase_non_regressing ? 0u : 1u;
                                    summary.improvement_floor_rejected_cycles +=
                                        economy.improvement_floor_met ? 0u : 1u;
                                    summary.payoff_rejected_cycles +=
                                        (economy.improvement_floor_met &&
                                         !economy.payoff_eligible)
                                            ? 1u
                                            : 0u;
                                }
                                if (!economy.eligible())
                                {
                                    if (step == 0u)
                                        ++summary.rejected_cycles;
                                    continue;
                                }

                                found_eligible = true;
                                if (!use_knapsack)
                                    break;
                                if (best_len == 0u ||
                                    dynamicEconomyScoreBetter(economy, best_econ))
                                {
                                    best_len = cycle_length;
                                    best_econ = economy;
                                    best_score = candidate_score;
                                    for (std::uint32_t edge = 0u;
                                         edge < cycle_length;
                                         ++edge)
                                    {
                                        best_cycle_out[edge] = cycle_out[edge];
                                    }
                                }
                            }

                            if (!use_knapsack || best_len == 0u)
                                break;

                            cum_net_benefit = saturatingAdd(
                                cum_net_benefit,
                                best_econ.projected_net_benefit_ns);
                            cum_commands += best_len;
                            const std::uint32_t opt_idx = step + 1u;
                            summary.knapsack_menu.cycles[opt_idx] =
                                static_cast<std::uint8_t>(opt_idx);
                            summary.knapsack_menu.commands[opt_idx] =
                                static_cast<std::uint8_t>(
                                    cum_commands > 255u ? 255u : cum_commands);
                            summary.knapsack_menu.net_benefit_ns[opt_idx] =
                                cum_net_benefit;
                            summary.knapsack_menu.option_count =
                                static_cast<std::uint8_t>(opt_idx + 1u);

                            if (step + 1u >= max_menu_steps)
                                break;

                            if (!saved_initial_owners)
                            {
                                for (std::uint32_t e = 0u; e < expert_count; ++e)
                                    saved_cur[e] = p_cur[e];
                                saved_initial_owners = true;
                            }
                            for (std::uint32_t edge = 0u; edge < best_len; ++edge)
                            {
                                const std::uint32_t e = best_cycle_out[edge];
                                const std::int32_t dst = p_des[e];
                                p_cur[e] = dst;
                                s_cur_owner[e] = static_cast<std::int16_t>(dst);
                            }
#pragma unroll
                            for (std::uint32_t phase = 0u;
                                 phase <
                                 kMoEOverlayDeviceControllerDemandPhaseCount;
                                 ++phase)
                            {
                                std::uint64_t *const pt_row =
                                    p_ptarget + phase * target_count;
                                const std::uint64_t *const pe_row =
                                    p_pe + phase * expert_count;
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                    pt_row[p] = 0u;
                                for (std::uint32_t e = 0u; e < expert_count; ++e)
                                {
                                    const auto ow = static_cast<std::uint32_t>(
                                        p_cur[e]);
                                    pt_row[ow] = saturatingAdd(
                                        pt_row[ow], pe_row[e]);
                                }
                            }
                            if (target_count <= kDynamicAuthorMaxCachedTargets)
                            {
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                    s_working_load[p] = 0u;
                                for (std::uint32_t e = 0u; e < expert_count; ++e)
                                {
                                    const auto ow = static_cast<std::uint32_t>(
                                        p_cur[e]);
                                    s_working_load[ow] = saturatingAdd(
                                        s_working_load[ow], s_expert_counts[e]);
                                }
                            }
                            sim_working_score = best_score;
                            sim_load_saturated =
                                target_count > kDynamicAuthorMaxCachedTargets ||
                                best_score.priority_cost == ~0ull;
                            if (!sim_load_saturated)
                            {
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                {
                                    if (s_working_load[p] == ~0ull)
                                    {
                                        sim_load_saturated = true;
                                        break;
                                    }
                                }
                            }
                        }

                        if (saved_initial_owners)
                        {
                            for (std::uint32_t e = 0u; e < expert_count; ++e)
                            {
                                p_cur[e] = saved_cur[e];
                                s_cur_owner[e] =
                                    static_cast<std::int16_t>(saved_cur[e]);
                            }
#pragma unroll
                            for (std::uint32_t phase = 0u;
                                 phase <
                                 kMoEOverlayDeviceControllerDemandPhaseCount;
                                 ++phase)
                            {
                                std::uint64_t *const pt_row =
                                    p_ptarget + phase * target_count;
                                const std::uint64_t *const pe_row =
                                    p_pe + phase * expert_count;
                                for (std::uint32_t p = 0u; p < target_count; ++p)
                                    pt_row[p] = 0u;
                                for (std::uint32_t e = 0u; e < expert_count; ++e)
                                {
                                    const auto ow = static_cast<std::uint32_t>(
                                        p_cur[e]);
                                    pt_row[ow] = saturatingAdd(
                                        pt_row[ow], pe_row[e]);
                                }
                            }
                        }

                        summary.status = found_eligible ? 2u : 1u;
                        summaries_out[layer] = summary;
                    }
                }
            }
        }
        __syncthreads();

        // Parallel 256-thread flush of SMEM tables into VRAM for Kernel 2 slow path.
        if constexpr (FastSmemTargets)
        if (s_need_vram_flush != 0u)
        {
            std::int32_t *const p_cur = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::current_owner);
            std::int32_t *const p_des = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::desired_owner);
            std::uint64_t *const p_cnt = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::expert_counts);
            std::uint64_t *const p_pe = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::phase_expert_counts);
            std::uint64_t *const p_lm = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::last_moved);
            for (std::uint32_t e = tid; e < expert_count; e += kControllerThreads)
            {
                p_cur[e] = static_cast<std::int32_t>(s_cur_owner[e]);
                p_des[e] = static_cast<std::int32_t>(s_des_owner[e]);
                p_cnt[e] = s_expert_counts[e];
                p_lm[e] = s_stage.pass34.last_moved[e];
                p_pe[e] = s_phase_expert[0][e];
                p_pe[expert_count + e] = s_phase_expert[1][e];
                p_pe[2u * expert_count + e] = s_phase_expert[2][e];
            }
            std::uint64_t *const p_ptarget = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::phase_target_load);
            for (std::uint32_t idx = tid;
                 idx < service_entries;
                 idx += kControllerThreads)
            {
                const std::uint32_t target =
                    idx / kMoEOverlayDeviceControllerDemandPhaseCount;
                const std::uint32_t phase_index =
                    idx % kMoEOverlayDeviceControllerDemandPhaseCount;
                p_service[idx] = s_service[target][phase_index];
                p_ptarget[phase_index * target_count + target] =
                    s_phase_target[phase_index][target];
            }
            for (std::uint32_t idx = tid;
                 idx < pair_entries;
                 idx += kControllerThreads)
            {
                const std::uint32_t source = idx / target_count;
                const std::uint32_t destination = idx % target_count;
                p_transfer[idx] = s_transfer[source][destination];
                p_interference[idx] = s_interference[source][destination];
            }
            if (tid < target_count)
            {
                scratch.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::target_priority)[tid] =
                    s_hdr.target_priority[tid];
                scratch.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::target_tier)[tid] =
                    s_hdr.target_tier[tid];
                if (tid < s_hdr.priority_count)
                {
                    scratch.fastArray<std::int32_t>(
                        MoEOverlayDynamicPolicyField::priorities)[tid] =
                        s_hdr.priorities[tid];
                }
            }
            if (tid == 0u)
            {
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::minimum_residency_generations)[0] =
                    s_hdr.minimum_residency_generations;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::payoff_horizon_tokens)[0] =
                    s_hdr.payoff_horizon_tokens;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::minimum_net_benefit_ns)[0] =
                    s_hdr.minimum_net_benefit_ns;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::token_period_ns)[0] =
                    s_hdr.token_period_ns;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::extra_async_delay_ns)[0] =
                    s_hdr.extra_async_delay_ns;
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::publish_fence_ns)[0] =
                    s_hdr.publish_fence_ns;
            }
        }
    }

    /**
     * @brief Phase 2 of `AuthorDynamicPolicy`: authoritative sequential wave fold.
     *
     * Consumes the pre-validated shared header and per-layer VRAM summaries and
     * slices prepared by Phases 0–1 in exact canonical scan order, preserving
     * 100% bit-exact equivalence with CPU `MoEOverlayDevicePlacementPolicy`.
     */
    __device__ __forceinline__ void authorDynamicPolicy(
        const MoEOverlayDeviceControllerActionLaunch &launch,
        DynamicPolicyScratch &base_scratch) noexcept
    {
        const auto &binding = launch.binding;
        const std::uint32_t tid = threadIdx.x;

        __shared__ MoEOverlayDynamicAuthorPreparedHeader s_hdr;
        __shared__ std::uint64_t s_working_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t
            s_candidate_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t
            s_expert_counts[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t
            s_cur_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t
            s_des_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t
            s_excl[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t
            s_enum[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint16_t s_pair_head[kDynamicAuthorMaxCompressedTargets *
                                             kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint16_t
            s_pair_next[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_dead_pair[kDynamicAuthorMaxCompressedTargets *
                                            kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint8_t
            s_dfs_visited[kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint8_t
            s_dfs_sources[kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint16_t
            s_dfs_min_edge[kDynamicAuthorMaxCompressedTargets];
        __shared__ alignas(8) unsigned char s_ks_menus_raw
            [sizeof(moe_rebalance_policy::MultiLayerKnapsackMenu) *
             moe_rebalance_policy::kMaxKnapsackLayers];
        __shared__ alignas(8) unsigned char s_ks_scratch_raw
            [sizeof(moe_rebalance_policy::MultiLayerKnapsackScratch)];
        __shared__ std::uint8_t
            s_ks_picked[moe_rebalance_policy::kMaxKnapsackLayers];
        __shared__ std::uint8_t
            s_ks_budget[moe_rebalance_policy::kMaxKnapsackLayers];
        auto *const s_ks_menus =
            reinterpret_cast<moe_rebalance_policy::MultiLayerKnapsackMenu *>(
                s_ks_menus_raw);
        auto &s_ks_scratch =
            *reinterpret_cast<moe_rebalance_policy::MultiLayerKnapsackScratch *>(
                s_ks_scratch_raw);

        const bool ws_valid =
            launch.policy_workspace.data != nullptr &&
            base_scratch.header()->magic ==
                MoEOverlayDynamicPolicyWorkspaceHeader::kMagic &&
            base_scratch.header()->version ==
                MoEOverlayDynamicPolicyWorkspaceHeader::kVersion &&
            base_scratch.header()->generation ==
                launch.policy_workspace.generation &&
            base_scratch.header()->bytes == launch.policy_workspace.bytes;
        if (ws_valid)
        {
            const auto *const src_words =
                reinterpret_cast<const std::uint64_t *>(
                    base_scratch.fastArray<MoEOverlayDynamicAuthorPreparedHeader>(
                        MoEOverlayDynamicPolicyField::shared_header));
            auto *const dst_words = reinterpret_cast<std::uint64_t *>(&s_hdr);
            constexpr std::uint32_t kHeaderWords =
                sizeof(MoEOverlayDynamicAuthorPreparedHeader) /
                sizeof(std::uint64_t);
            for (std::uint32_t w = tid; w < kHeaderWords; w += kControllerThreads)
                dst_words[w] = src_words[w];
        }
        else if (tid == 0u)
        {
            s_hdr = MoEOverlayDynamicAuthorPreparedHeader{};
        }
        __syncthreads();

        if (s_hdr.ok == 0u)
        {
            if (tid == 0u)
            {
                DynamicPolicyScratch scratch0 = base_scratch.forLayer(0u);
                loadDynamicAuthorHeader(
                    launch, scratch0, s_hdr, /*emit_failure=*/true);
            }
            return;
        }

        if (tid != 0u)
            return;

        MoEOverlayDeviceControllerPolicyResult result{};
        result.kind = raw(MoEOverlayDeviceControllerTransactionKind::DynamicPlacement);
        result.layer_scan_next = (s_hdr.layer_scan_start + 1u) % s_hdr.layer_count;
        result.economy_flags = (s_hdr.economy_ready != 0u && s_hdr.token_period_ns > 0u)
            ? moe_rebalance_policy::kEconomyFlagAsyncWallPricing
            : 0u;
        moe_rebalance_policy::DynamicPlacementAxisProgress axis_progress;

        const std::uint32_t target_count = s_hdr.target_count;
        const std::uint32_t layer_count = s_hdr.layer_count;
        const std::uint32_t expert_count = s_hdr.expert_count;
        const std::uint32_t priority_count = s_hdr.priority_count;
        const bool use_compressed_search =
            target_count <= kDynamicAuthorMaxCompressedTargets &&
            expert_count <= kMoEOverlayDeviceControllerFabricMaxExperts;
        const auto *const summaries =
            base_scratch.fastArray<MoEOverlayDynamicLayerPrepSummary>(
                MoEOverlayDynamicPolicyField::layer_summaries);

        const bool use_knapsack =
            s_hdr.economy_ready != 0u &&
            s_hdr.token_period_ns > 0u &&
            layer_count > 1u &&
            layer_count <= moe_rebalance_policy::kMaxKnapsackLayers &&
            s_hdr.maximum_cycles >= 3u &&
            s_hdr.maximum_cycles <= moe_rebalance_policy::kMaxKnapsackSlots &&
            s_hdr.maximum_cycles_per_layer > 0u &&
            s_hdr.maximum_cycles_per_layer <
                moe_rebalance_policy::kMaxKnapsackMenuOptions;
        bool use_knapsack_budget = false;
        if (use_knapsack)
        {
            for (std::uint32_t layer_offset = 0u;
                 layer_offset < layer_count;
                 ++layer_offset)
            {
                const std::uint32_t layer =
                    (s_hdr.layer_scan_start + layer_offset) % layer_count;
                s_ks_menus[layer_offset] = summaries[layer].knapsack_menu;
                s_ks_budget[layer] = 0u;
            }
            moe_rebalance_policy::solveMultiLayerKnapsack1D(
                s_ks_menus,
                layer_count,
                s_hdr.maximum_cycles,
                s_ks_picked,
                s_ks_scratch);
            std::uint32_t total_picked_cycles = 0u;
            for (std::uint32_t layer_offset = 0u;
                 layer_offset < layer_count;
                 ++layer_offset)
            {
                const std::uint32_t layer =
                    (s_hdr.layer_scan_start + layer_offset) % layer_count;
                const std::uint8_t opt = s_ks_picked[layer_offset];
                const std::uint8_t cap = s_ks_menus[layer_offset].cycles[opt];
                s_ks_budget[layer] = cap;
                total_picked_cycles += cap;
            }
            use_knapsack_budget = total_picked_cycles > 0u;
        }

        for (std::uint32_t layer_offset = 0u;
             layer_offset < layer_count;
             ++layer_offset)
        {
            const std::uint32_t layer =
                (s_hdr.layer_scan_start + layer_offset) % layer_count;
            const MoEOverlayDynamicLayerPrepSummary &summary = summaries[layer];

            if (summary.status == 3u || summary.status == 4u)
            {
                failLeader(
                    binding,
                    MoEOverlayDeviceControllerError::InvalidSnapshot);
                return;
            }

            result.snapshot_observations =
                saturatingAdd(result.snapshot_observations, summary.observations);

            if (summary.status == 0u)
                continue;

            if (result.accepted_cycles >= s_hdr.maximum_cycles ||
                (use_knapsack_budget && s_ks_budget[layer] == 0u))
            {
                result.priority_cost_before = saturatingAdd(
                    result.priority_cost_before, summary.priority_cost_before);
                result.same_priority_makespan_before = saturatingAdd(
                    result.same_priority_makespan_before,
                    summary.same_priority_makespan_before);
                result.priority_cost_after = saturatingAdd(
                    result.priority_cost_after, summary.priority_cost_before);
                result.same_priority_makespan_after = saturatingAdd(
                    result.same_priority_makespan_after,
                    summary.same_priority_makespan_before);
                continue;
            }

            if (summary.status == 1u &&
                static_cast<std::uint64_t>(result.command_count) +
                        summary.max_checked_cycle_len <=
                    s_hdr.maximum_commands)
            {
                result.priority_cost_before = saturatingAdd(
                    result.priority_cost_before, summary.priority_cost_before);
                result.same_priority_makespan_before = saturatingAdd(
                    result.same_priority_makespan_before,
                    summary.same_priority_makespan_before);
                result.priority_cost_after = saturatingAdd(
                    result.priority_cost_after, summary.priority_cost_before);
                result.same_priority_makespan_after = saturatingAdd(
                    result.same_priority_makespan_after,
                    summary.same_priority_makespan_before);
                result.rejected_cycles += summary.rejected_cycles;
                result.residency_rejected_cycles +=
                    summary.residency_rejected_cycles;
                result.phase_tradeoff_candidates +=
                    summary.phase_tradeoff_candidates;
                result.improvement_floor_rejected_cycles +=
                    summary.improvement_floor_rejected_cycles;
                result.payoff_rejected_cycles += summary.payoff_rejected_cycles;
                continue;
            }

            /* Slow path (only layers with at least one eligible cycle or
             * command-budget truncation): execute exact wave-budgeted selection
             * directly from this layer's pre-populated VRAM slice. */
            DynamicPolicyScratch scratch = base_scratch.forLayer(layer);
            const std::uint64_t *const p_cnt =
                scratch.fastArray<std::uint64_t>(
                    MoEOverlayDynamicPolicyField::expert_counts);
            std::int32_t *const p_cur = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::current_owner);
            const std::int32_t *const p_des = scratch.fastArray<std::int32_t>(
                MoEOverlayDynamicPolicyField::desired_owner);
            std::uint8_t *const p_excl = scratch.fastArray<std::uint8_t>(
                MoEOverlayDynamicPolicyField::excluded);
            std::uint8_t *const p_enum = scratch.fastArray<std::uint8_t>(
                MoEOverlayDynamicPolicyField::enumerated);
            std::uint32_t *const cycle_out = scratch.fastArray<std::uint32_t>(
                MoEOverlayDynamicPolicyField::cycle);
            std::uint32_t *const best_cycle_out =
                scratch.fastArray<std::uint32_t>(
                    MoEOverlayDynamicPolicyField::best_cycle);
            std::uint32_t *const fallback_cycle_out =
                scratch.fastArray<std::uint32_t>(
                    MoEOverlayDynamicPolicyField::fallback_cycle);
            const std::int32_t *const p_tprio =
                scratch.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::target_priority);
            const std::int32_t *const p_ttier =
                scratch.fastArray<std::int32_t>(
                    MoEOverlayDynamicPolicyField::target_tier);
            std::uint64_t *const p_ptarget = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::phase_target_load);
            const std::uint64_t *const p_pe = scratch.fastArray<std::uint64_t>(
                MoEOverlayDynamicPolicyField::phase_expert_counts);

            std::uint64_t layer_observed_activations = 0u;
            if (target_count <= kDynamicAuthorMaxCachedTargets)
            {
                for (std::uint32_t p = 0u; p < target_count; ++p)
                    s_working_load[p] = 0u;
            }
            for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
            {
                const std::uint64_t cnt = p_cnt[expert];
                const std::int32_t cur = p_cur[expert];
                const std::int32_t des = p_des[expert];
                s_expert_counts[expert] = cnt;
                s_cur_owner[expert] = static_cast<std::int16_t>(cur);
                s_des_owner[expert] = static_cast<std::int16_t>(des);
                p_excl[expert] = 0u;
                s_excl[expert] = 0u;
                layer_observed_activations =
                    saturatingAdd(layer_observed_activations, cnt);
                if (static_cast<std::uint32_t>(cur) <
                    kDynamicAuthorMaxCachedTargets)
                {
                    s_working_load[static_cast<std::uint32_t>(cur)] =
                        saturatingAdd(
                            s_working_load[static_cast<std::uint32_t>(cur)],
                            cnt);
                }
            }

            DynamicPlacementScore working_score{
                .priority_cost = summary.priority_cost_before,
                .same_priority_makespan = summary.same_priority_makespan_before,
            };
            bool working_load_saturated = summary.working_load_saturated != 0u;
            result.priority_cost_before = saturatingAdd(
                result.priority_cost_before, working_score.priority_cost);
            result.same_priority_makespan_before = saturatingAdd(
                result.same_priority_makespan_before,
                working_score.same_priority_makespan);

            bool changed_layer = false;
            std::uint32_t layer_cycles = 0u;
            const std::uint32_t layer_cycle_cap = use_knapsack_budget
                ? static_cast<std::uint32_t>(s_ks_budget[layer])
                : s_hdr.maximum_cycles_per_layer;
            while (result.accepted_cycles < s_hdr.maximum_cycles &&
                   layer_cycles < layer_cycle_cap)
            {
                const auto preferred_objective = axis_progress.nextObjective(
                    s_hdr.maximum_cycles, result.accepted_cycles);
                if (use_compressed_search)
                {
                    const std::uint32_t pair_slots = target_count * target_count;
                    for (std::uint32_t idx = 0u; idx < pair_slots; ++idx)
                    {
                        s_pair_head[idx] = kDynamicAuthorCompressedEdgeNone;
                        s_dead_pair[idx] = 0u;
                    }
                    for (std::uint32_t rev = expert_count; rev != 0u; --rev)
                    {
                        const std::uint32_t expert = rev - 1u;
                        const std::uint8_t ex = s_excl[expert];
                        s_enum[expert] = ex;
                        if (ex != 0u)
                            continue;
                        const auto u =
                            static_cast<std::uint32_t>(s_cur_owner[expert]);
                        const auto v =
                            static_cast<std::uint32_t>(s_des_owner[expert]);
                        if (u == v)
                            continue;
                        const std::uint32_t slot = u * target_count + v;
                        s_pair_next[expert] = s_pair_head[slot];
                        s_pair_head[slot] = static_cast<std::uint16_t>(expert);
                    }
                }
                else
                {
                    for (std::uint32_t expert = 0u;
                         expert < expert_count;
                         ++expert)
                    {
                        p_enum[expert] = p_excl[expert];
                    }
                }

                std::uint32_t best_cycle_length = 0u;
                DynamicCycleEconomyScore best_economy{};
                DynamicPlacementScore best_score{};
                std::uint32_t fallback_cycle_length = 0u;
                DynamicCycleEconomyScore fallback_economy{};
                DynamicPlacementScore fallback_score{};
                std::uint32_t search_first = 0u;
                while (true)
                {
                    const std::uint32_t cycle_length = use_compressed_search
                        ? findCompressedDynamicCycle(
                              target_count,
                              expert_count,
                              search_first,
                              s_cur_owner,
                              s_des_owner,
                              s_enum,
                              s_pair_head,
                              s_pair_next,
                              s_dead_pair,
                              s_dfs_visited,
                              s_dfs_sources,
                              s_dfs_min_edge,
                              cycle_out)
                        : findDynamicCycle(
                              scratch,
                              p_enum,
                              target_count,
                              expert_count,
                              search_first);
                    if (cycle_length == 0u)
                        break;
                    search_first = cycle_out[0] + 1u;
                    for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
                    {
                        const std::uint32_t e = cycle_out[edge];
                        if (use_compressed_search)
                            s_enum[e] = 1u;
                        else
                            p_enum[e] = 1u;
                    }
                    if (result.command_count + cycle_length >
                        s_hdr.maximum_commands)
                    {
                        continue;
                    }

                    const DynamicPlacementScore candidate_score =
                        computeCandidateLayerScoreSmem(
                            scratch,
                            working_score,
                            working_load_saturated,
                            cycle_out,
                            cycle_length,
                            target_count,
                            expert_count,
                            priority_count,
                            s_cur_owner,
                            s_des_owner,
                            s_working_load,
                            s_candidate_load,
                            s_hdr.target_priority_rank,
                            s_expert_counts);
                    const bool improves_priority =
                        candidate_score.priority_cost <
                        working_score.priority_cost;
                    const bool targets_skew =
                        !improves_priority &&
                        samePriorityDynamicCycleIsEligible(
                            scratch,
                            cycle_length,
                            target_count,
                            expert_count,
                            s_hdr.imbalance_threshold_per_mille,
                            working_load_saturated ? nullptr : s_working_load);
                    if (!improves_priority && !targets_skew)
                    {
                        ++result.rejected_cycles;
                        for (std::uint32_t edge = 0u;
                             edge < cycle_length;
                             ++edge)
                        {
                            const std::uint32_t e = cycle_out[edge];
                            p_excl[e] = 1u;
                            if (use_compressed_search)
                                s_excl[e] = 1u;
                        }
                        continue;
                    }

                    const DynamicCycleEconomyScore economy =
                        scoreDynamicCycleEconomy(
                            binding,
                            scratch,
                            cycle_length,
                            layer,
                            target_count,
                            expert_count,
                            s_hdr.transaction,
                            s_hdr.minimum_improvement_per_mille,
                            &layer_observed_activations,
                            s_hdr.routed_experts_per_token,
                            priority_count,
                            s_hdr.score_margin_permille);
                    result.residency_rejected_cycles +=
                        economy.residency_eligible ? 0u : 1u;
                    result.phase_tradeoff_candidates +=
                        economy.phase_non_regressing ? 0u : 1u;
                    result.improvement_floor_rejected_cycles +=
                        economy.improvement_floor_met ? 0u : 1u;
                    result.payoff_rejected_cycles +=
                        economy.improvement_floor_met && !economy.payoff_eligible
                            ? 1u
                            : 0u;
                    if (!economy.eligible())
                    {
                        ++result.rejected_cycles;
                        for (std::uint32_t edge = 0u;
                             edge < cycle_length;
                             ++edge)
                        {
                            const std::uint32_t e = cycle_out[edge];
                            p_excl[e] = 1u;
                            if (use_compressed_search)
                                s_excl[e] = 1u;
                        }
                        continue;
                    }
                    if (fallback_cycle_length == 0u ||
                        dynamicEconomyScoreBetter(economy, fallback_economy))
                    {
                        fallback_cycle_length = cycle_length;
                        fallback_economy = economy;
                        fallback_score = candidate_score;
                        for (std::uint32_t edge = 0u;
                             edge < cycle_length;
                             ++edge)
                        {
                            fallback_cycle_out[edge] = cycle_out[edge];
                        }
                    }
                    const bool advances_participant =
                        candidate_score.same_priority_makespan <
                        working_score.same_priority_makespan;
                    if (moe_rebalance_policy::DynamicPlacementAxisProgress::
                            matches(
                                preferred_objective,
                                improves_priority,
                                advances_participant) &&
                        (best_cycle_length == 0u ||
                         dynamicEconomyScoreBetter(economy, best_economy)))
                    {
                        best_cycle_length = cycle_length;
                        best_economy = economy;
                        best_score = candidate_score;
                        for (std::uint32_t edge = 0u;
                             edge < cycle_length;
                             ++edge)
                        {
                            best_cycle_out[edge] = cycle_out[edge];
                        }
                    }
                }

                const std::uint32_t remaining_cycles =
                    s_hdr.maximum_cycles > result.accepted_cycles
                        ? s_hdr.maximum_cycles - result.accepted_cycles
                        : 0u;
                if (!use_knapsack_budget &&
                    moe_rebalance_policy::DynamicPlacementAxisProgress::
                        searchesLaterLayerBeforeFallback(
                            preferred_objective,
                            best_cycle_length != 0u,
                            layer_offset,
                            layer_count,
                            remaining_cycles,
                            s_hdr.has_multi_participant_tier != 0u))
                {
                    break;
                }

                if (best_cycle_length == 0u)
                {
                    best_cycle_length = fallback_cycle_length;
                    best_economy = fallback_economy;
                    best_score = fallback_score;
                    for (std::uint32_t edge = 0u;
                         edge < fallback_cycle_length;
                         ++edge)
                    {
                        best_cycle_out[edge] = fallback_cycle_out[edge];
                    }
                }
                if (best_cycle_length == 0u)
                    break;

                for (std::uint32_t edge = 0u; edge < best_cycle_length; ++edge)
                    cycle_out[edge] = best_cycle_out[edge];
                const DynamicPlacementScore candidate_score = best_score;
                const bool advances_priority =
                    candidate_score.priority_cost < working_score.priority_cost;
                const bool advances_participant =
                    candidate_score.same_priority_makespan <
                    working_score.same_priority_makespan;
                axis_progress.observe(advances_priority, advances_participant);
                bool crosses_tier = false, stays_in_tier = false;
                for (std::uint32_t edge = 0u; edge < best_cycle_length; ++edge)
                {
                    const auto expert = cycle_out[edge];
                    const bool same =
                        p_ttier[p_cur[expert]] == p_ttier[p_des[expert]];
                    crosses_tier = crosses_tier || !same;
                    stays_in_tier = stays_in_tier || same;
                }
                const auto movement_axis = crosses_tier
                    ? (stays_in_tier
                           ? MoEOverlayDeviceMovementAxis::Combined
                           : MoEOverlayDeviceMovementAxis::TierResidency)
                    : MoEOverlayDeviceMovementAxis::ParticipantPlacement;

                const std::uint64_t payload_bytes = loadPeerPublished(
                    binding.payload_bytes_per_layer + layer);
                if (payload_bytes == 0u)
                {
                    failLeader(
                        binding,
                        MoEOverlayDeviceControllerError::InvalidControl);
                    return;
                }

                for (std::uint32_t edge = 0u; edge < best_cycle_length; ++edge)
                {
                    const std::uint32_t expert = cycle_out[edge];
                    const auto source = static_cast<std::uint32_t>(p_cur[expert]);
                    const auto destination =
                        static_cast<std::uint32_t>(p_des[expert]);
                    MoEOverlayDeviceMovementCommand command{};
                    command.op = raw(MoEOverlayDeviceMovementOp::DurableMove);
                    command.layer = layer;
                    command.expert = expert;
                    command.source_target =
                        logicalPolicyTarget(binding, source);
                    command.destination_target =
                        logicalPolicyTarget(binding, destination);
                    command.flags = moeOverlayMovementFlags(
                        movement_axis, result.accepted_cycles + 1u);
                    command.payload_bytes = payload_bytes;
                    command.source_epoch = s_hdr.base_epoch;
                    command.candidate_epoch = s_hdr.candidate_epoch;
                    binding.command_entries[result.command_count++] = command;

                    const std::int32_t source_priority = p_tprio[source];
                    const std::int32_t destination_priority =
                        p_tprio[destination];
                    if (destination_priority < source_priority)
                        ++result.promotions;
                    else if (destination_priority > source_priority)
                        ++result.demotions;
                    else
                        ++result.same_priority_moves;

                    p_cur[expert] = static_cast<std::int32_t>(destination);
                    s_cur_owner[expert] =
                        static_cast<std::int16_t>(destination);
                }
                for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                {
                    p_excl[expert] = 0u;
                    if (use_compressed_search)
                        s_excl[expert] = 0u;
                }
#pragma unroll
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                     ++phase)
                {
                    std::uint64_t *const pt_row =
                        p_ptarget + phase * target_count;
                    const std::uint64_t *const pe_row =
                        p_pe + phase * expert_count;
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                        pt_row[p] = 0u;
                    for (std::uint32_t expert = 0u;
                         expert < expert_count;
                         ++expert)
                    {
                        const auto owner =
                            static_cast<std::uint32_t>(s_cur_owner[expert]);
                        pt_row[owner] = saturatingAdd(
                            pt_row[owner], pe_row[expert]);
                    }
                }
                if (target_count <= kDynamicAuthorMaxCachedTargets)
                {
                    for (std::uint32_t p = 0u; p < target_count; ++p)
                        s_working_load[p] = 0u;
                    for (std::uint32_t expert = 0u;
                         expert < expert_count;
                         ++expert)
                    {
                        const auto owner =
                            static_cast<std::uint32_t>(s_cur_owner[expert]);
                        s_working_load[owner] = saturatingAdd(
                            s_working_load[owner], s_expert_counts[expert]);
                    }
                    working_load_saturated =
                        candidate_score.priority_cost == ~0ull;
                    if (!working_load_saturated)
                    {
                        for (std::uint32_t p = 0u; p < target_count; ++p)
                        {
                            if (s_working_load[p] == ~0ull)
                            {
                                working_load_saturated = true;
                                break;
                            }
                        }
                    }
                }
                working_score = candidate_score;
                result.projected_service_gain_ns = saturatingAdd(
                    result.projected_service_gain_ns,
                    best_economy.projected_service_gain_ns);
                result.projected_transfer_and_repack_ns = saturatingAdd(
                    result.projected_transfer_and_repack_ns,
                    best_economy.transfer_and_repack_ns);
                result.projected_inference_interference_ns = saturatingAdd(
                    result.projected_inference_interference_ns,
                    best_economy.inference_interference_ns);
                result.projected_net_benefit_ns = saturatingAdd(
                    result.projected_net_benefit_ns,
                    best_economy.projected_net_benefit_ns);
                ++result.accepted_cycles;
                ++layer_cycles;
                changed_layer = true;
            }

            if (changed_layer)
            {
                ++result.changed_layers;
                result.layer_scan_next = (layer + 1u) % layer_count;
            }
            result.priority_cost_after = saturatingAdd(
                result.priority_cost_after, working_score.priority_cost);
            result.same_priority_makespan_after = saturatingAdd(
                result.same_priority_makespan_after,
                working_score.same_priority_makespan);
        }

        finalizeDurablePolicyResult(launch, result);
    }
