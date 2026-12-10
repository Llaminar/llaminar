/**
 * @file MoEOverlayDeviceControllerDynamicAuthor.inl
 * @brief Two-kernel layer-parallel device implementation of `AuthorDynamicPolicy`.
 *
 * Included inside `namespace llaminar2::moe_overlay_controller_device` by
 * `MoEOverlayDeviceControllerDevice.inl`.
 *
 * Architecture (backend-symmetric across CUDA and ROCm):
 *   1. `authorDynamicPolicyPrepareLayersKernel<<<layers, kControllerThreads>>>`
 *      runs every model layer concurrently on its own disjoint slice of
 *      `MoEOverlayDynamicPolicyWorkspace` (`scratch.forLayer(layer)`):
 *      - Single-pass coalesced PCIe read of participant ownership snapshots and
 *        3-phase demand deltas (`3x -> 1x` mapped reads of `demand_pub_base`).
 *      - Coalesced Q8 EWMA `demand_history` update reusing VRAM-staged deltas
 *        and 128 B/layer 2-bit `admission_filter` update reading window deltas
 *        from SMEM (eliminating 4x-strided mapped PCIe reads).
 *      - Parallel 256-thread loads of `economy_last_moved`, `economy_service_costs`,
 *        and `economy_migration_costs` + parallel exact rank sort.
 *      - Parallel per-layer greedy assignment, `working_score`, and 1-pass cycle
 *        eligibility probe (`command_count == 0`) producing an exact
 *        `MoEOverlayDynamicLayerPrepSummary` in VRAM.
 *   2. `authorDynamicPolicy` (invoked by `controllerActionKernel<AuthorDynamicPolicy><<<1, kControllerThreads>>>`)
 *      performs authoritative header validation and folds layers in exact
 *      `(layer_scan_start + layer_offset) % layer_count` order:
 *      - Layers with `status == 0`, `accepted_cycles >= maximum_cycles`, or
 *        (`status == 1 && command_count + max_checked_cycle_len <= maximum_commands`)
 *        fold in O(1) directly from `layer_summaries[layer]` with zero PCIe reads.
 *      - Layers with `status == 2` (at least one eligible cycle) or command-budget
 *        boundary interactions run the exact sequential cycle-accept loop from
 *        their pre-populated VRAM `forLayer(layer)` slice, preserving 100%
 *        bit-exact equivalence with CPU `MoEOverlayDevicePlacementPolicy`.
 */

    struct DynamicAuthorSharedHeader
    {
        std::uint64_t transaction;
        std::uint64_t base_epoch;
        std::uint64_t candidate_epoch;
        std::uint64_t minimum_observations;
        const std::uint64_t *demand_pub_base;
        std::uint32_t target_count;
        std::uint32_t layer_count;
        std::uint32_t expert_count;
        std::uint32_t routed_experts_per_token;
        std::uint32_t command_capacity;
        std::uint32_t maximum_cycles;
        std::uint32_t imbalance_threshold_per_mille;
        std::uint32_t minimum_improvement_per_mille;
        std::uint32_t maximum_cycles_per_layer;
        std::uint32_t maximum_commands;
        std::uint32_t active_sources;
        std::uint32_t priority_count;
        std::uint32_t layer_scan_start;
        std::uint32_t economy_ready;
        std::uint32_t targets_cached;
        std::uint32_t historical_window_weight;
        std::uint32_t current_window_weight;
        std::uint32_t admission_min_hits;
        std::uint32_t admission_min_seen;
        std::uint32_t admission_decay_wave_period;
        std::uint32_t score_margin_permille;
        std::uint32_t has_multi_participant_tier;
        std::uint32_t do_admission_decay;
        std::uint32_t ok;
    };

    struct DynamicAuthorCachedLogicalTarget
    {
        std::uint32_t first_member;
        std::uint32_t member_count;
        std::uint8_t is_cohort;
    };

    inline constexpr std::uint32_t kDynamicAuthorMaxCachedTargets = 64u;
    inline constexpr std::uint32_t kDynamicAuthorMaxCachedMembers = 64u;
    inline constexpr std::uint32_t kDynamicAuthorMaxCompressedTargets = 32u;
    inline constexpr std::uint16_t kDynamicAuthorCompressedEdgeNone = 0xffffu;

    /**
     * @brief Validate transaction/layout/economy header and populate `s_hdr`.
     * @param emit_failure True in authoritative finalize kernel; false in parallel prep blocks.
     */
    __device__ __forceinline__ void loadDynamicAuthorHeader(
        const MoEOverlayDeviceControllerActionLaunch &launch,
        DynamicPolicyScratch &scratch,
        DynamicAuthorSharedHeader &s_hdr,
        DynamicAuthorCachedLogicalTarget *s_targets,
        std::uint32_t *s_member_pids,
        std::uint32_t *s_target_priority_rank,
        bool emit_failure) noexcept
    {
        const auto &binding = launch.binding;
        s_hdr = DynamicAuthorSharedHeader{};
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

        const std::uint32_t target_count =
            loadPeerPublished(&binding.layout->logical_target_count);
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
            binding.layout->tier_count == 0u ||
            binding.layout->tier_count > target_count ||
            !scratch.validFor({binding.layout->participant_count, target_count,
                               binding.layout->tier_count, expert_count,
                               layer_count}) ||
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
                  binding.layout->tier_count ||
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

        s_hdr.transaction = transaction;
        s_hdr.base_epoch =
            loadSystemAcquire(&binding.controller->base_epoch);
        s_hdr.candidate_epoch =
            loadSystemAcquire(&binding.controller->candidate_epoch);
        s_hdr.minimum_observations = minimum_observations;
        s_hdr.demand_pub_base =
            scratch.participant_state_base()[
                binding.layout->demand_publisher_participant_id];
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
        std::uint32_t multi_participant_tier = 0u;
        for (std::uint32_t lhs = 0u;
             lhs < target_count && multi_participant_tier == 0u;
             ++lhs)
        {
            for (std::uint32_t rhs = lhs + 1u;
                 rhs < target_count;
                 ++rhs)
            {
                if (scratch.target_priority()[lhs] ==
                    scratch.target_priority()[rhs])
                {
                    multi_participant_tier = 1u;
                    break;
                }
            }
        }
        s_hdr.has_multi_participant_tier = multi_participant_tier;
        s_hdr.do_admission_decay = 0u;

        if (target_count <= kDynamicAuthorMaxCachedTargets)
        {
            bool cached_ok = true;
            std::uint32_t member_cursor = 0u;
            for (std::uint32_t vertex = 0u;
                 vertex < target_count;
                 ++vertex)
            {
                if (s_target_priority_rank)
                {
                    s_target_priority_rank[vertex] = dynamicPriorityRank(
                        scratch,
                        priority_count,
                        scratch.target_priority()[vertex]);
                }
                if (s_targets && s_member_pids)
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
                        break;
                    }
                    s_targets[vertex] = {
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
                        s_member_pids[member_cursor++] =
                            ids[metadata.first_group_member + m];
                    }
                }
            }
            s_hdr.targets_cached =
                (s_targets && s_member_pids && cached_ok) ? 1u : 0u;
        }
        s_hdr.ok = 1u;
    }

    /**
     * @brief Find the next canonical cycle using compressed SMEM minimum-edge DFS.
     */
    __device__ __forceinline__ std::uint32_t findCompressedDynamicCycle(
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
     * @brief Compute candidate layer score in O(cycle_length + target_count) when
     *        working loads are cached and unsaturated, or exact full rescan otherwise.
     */
    __device__ __forceinline__ DynamicPlacementScore computeCandidateLayerScore(
        DynamicPolicyScratch &scratch,
        const DynamicPlacementScore &working_score,
        bool working_load_saturated,
        std::uint32_t cycle_length,
        std::uint32_t target_count,
        std::uint32_t expert_count,
        std::uint32_t priority_count,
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
                const std::uint32_t expert = scratch.cycle()[edge];
                const auto src = static_cast<std::uint32_t>(
                    scratch.current_owner()[expert]);
                const auto dst = static_cast<std::uint32_t>(
                    scratch.desired_owner()[expert]);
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
            for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                scratch.candidate_owner()[expert] = scratch.current_owner()[expert];
            for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
            {
                const std::uint32_t expert = scratch.cycle()[edge];
                scratch.candidate_owner()[expert] = scratch.desired_owner()[expert];
            }
            candidate_score = scoreDynamicLayer(
                scratch,
                scratch.candidate_owner(),
                target_count,
                expert_count,
                priority_count);
        }
        return candidate_score;
    }

    /**
     * @brief Phase 1 of `AuthorDynamicPolicy`: prepare all model layers in parallel.
     *
     * Launches `shape.layers` blocks (1 block per layer). Every block operates
     * solely on its disjoint `scratch.forLayer(layer)` slice in VRAM and its
     * own layer slice of leader-owned `demand_history` / `admission_filter` /
     * `admission_wave_counters`, producing an exact `MoEOverlayDynamicLayerPrepSummary`.
     */
    static __global__ __launch_bounds__(kControllerThreads) void
    authorDynamicPolicyPrepareLayersKernel(
        MoEOverlayDeviceControllerActionLaunch incoming)
    {
        auto launch = incoming;
        launch.action = MoEOverlayDeviceControllerAction::AuthorDynamicPolicy;
        const std::uint32_t tid = threadIdx.x;

        __shared__ DynamicAuthorSharedHeader s_hdr;
        __shared__ DynamicAuthorCachedLogicalTarget s_targets[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint32_t s_member_pids[kDynamicAuthorMaxCachedMembers];
        __shared__ std::uint32_t s_target_priority_rank[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_working_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_candidate_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_expert_counts[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint32_t s_win_delta_sat[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint64_t s_obs_reduce[kControllerThreads];
        __shared__ std::uint32_t s_invalid_reduce[kControllerThreads];
        __shared__ std::int16_t s_cur_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t s_des_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_excl[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_enum[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint16_t s_pair_head[kDynamicAuthorMaxCompressedTargets * kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint16_t s_pair_next[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_dead_pair[kDynamicAuthorMaxCompressedTargets * kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint8_t s_dfs_visited[kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint8_t s_dfs_sources[kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint16_t s_dfs_min_edge[kDynamicAuthorMaxCompressedTargets];

        const std::uint32_t block_layer = blockIdx.x;
        DynamicPolicyScratch base_scratch(launch.policy_workspace);
        if (tid == 0u)
        {
            s_hdr = DynamicAuthorSharedHeader{};
            if (incoming.action == MoEOverlayDeviceControllerAction::AuthorDynamicPolicy &&
                launch.valid() && validIdentity(launch.binding) &&
                block_layer < launch.policy_workspace.shape.layers)
            {
                DynamicPolicyScratch layer_scratch = base_scratch.forLayer(block_layer);
                loadDynamicAuthorHeader(
                    launch,
                    layer_scratch,
                    s_hdr,
                    s_targets,
                    s_member_pids,
                    s_target_priority_rank,
                    /*emit_failure=*/false);
            }
        }
        __syncthreads();
        if (s_hdr.ok == 0u || block_layer >= s_hdr.layer_count)
            return;

        const auto &binding = launch.binding;
        const std::uint32_t layer = block_layer;
        DynamicPolicyScratch scratch = base_scratch.forLayer(layer);
        const std::uint32_t target_count = s_hdr.target_count;
        const std::uint32_t layer_count = s_hdr.layer_count;
        const std::uint32_t expert_count = s_hdr.expert_count;
        const std::uint32_t active_sources = s_hdr.active_sources;
        const bool targets_cached = s_hdr.targets_cached != 0u;
        const bool economy_ready = s_hdr.economy_ready != 0u;
        const std::uint64_t layer_row_base =
            static_cast<std::uint64_t>(layer) * expert_count;
        const std::uint64_t plane_stride =
            static_cast<std::uint64_t>(layer_count) * expert_count;

        /* Pass 1: single-pass coalesced PCIe load of participant ownership and
         * all 3 demand phases (raw deltas staged into VRAM phaseExpertRows so
         * Pass 2 never re-reads demand_pub_base across PCIe). */
        std::uint64_t local_observations = 0u;
        std::uint32_t local_invalid = 0u;
        for (std::uint32_t expert = tid;
             expert < expert_count;
             expert += kControllerThreads)
        {
            std::uint32_t owner_count = 0u;
            std::int32_t owner = -1;
            const std::uint64_t row_offset = layer_row_base + expert;
            for (std::uint32_t vertex = 0u; vertex < target_count; ++vertex)
            {
                MoEOverlayLogicalTargetSnapshot snapshot{};
                if (targets_cached)
                {
                    const auto &t = s_targets[vertex];
                    snapshot = moeOverlayFoldLogicalTargetSnapshot(
                        t.is_cohort != 0u,
                        t.member_count,
                        [&](std::uint32_t member)
                        {
                            const std::uint32_t participant =
                                s_member_pids[t.first_member + member];
                            return loadPeerPublished(
                                scratch.participant_state_base()[participant] +
                                row_offset);
                        });
                }
                else
                {
                    snapshot = logicalPolicySnapshot(
                        binding, scratch, vertex, layer, expert);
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
                const std::uint64_t offset =
                    static_cast<std::uint64_t>(phase) * plane_stride +
                    row_offset;
                const std::uint64_t delta =
                    moe_rebalance_policy::collectedStateActivationCount(
                        loadPeerPublished(s_hdr.demand_pub_base + offset));
                scratch.phaseExpertRows()[phase][expert] = delta;
                if ((active_sources & (1u << phase)) != 0u)
                {
                    expert_window_delta =
                        saturatingAdd(expert_window_delta, delta);
                }
            }
            local_observations =
                saturatingAdd(local_observations, expert_window_delta);
            scratch.current_owner()[expert] = owner;
            s_cur_owner[expert] = static_cast<std::int16_t>(owner);
            scratch.desired_owner()[expert] = -1;
            scratch.excluded()[expert] = 0u;
            s_excl[expert] = 0u;
            scratch.admission_eligible()[expert] = 1u;
            s_win_delta_sat[expert] = expert_window_delta > 0xffffffffull
                ? 0xffffffffu
                : static_cast<std::uint32_t>(expert_window_delta);
        }

        s_obs_reduce[tid] = local_observations;
        s_invalid_reduce[tid] = local_invalid;
        __syncthreads();
        for (std::uint32_t stride = kControllerThreads / 2u;
             stride != 0u;
             stride >>= 1u)
        {
            if (tid < stride)
            {
                s_obs_reduce[tid] = saturatingAdd(
                    s_obs_reduce[tid], s_obs_reduce[tid + stride]);
                s_invalid_reduce[tid] |= s_invalid_reduce[tid + stride];
            }
            __syncthreads();
        }

        if (s_invalid_reduce[0] != 0u)
        {
            if (tid == 0u)
            {
                MoEOverlayDynamicLayerPrepSummary summary{};
                summary.status = 3u;
                base_scratch.layer_summaries()[layer] = summary;
            }
            return;
        }

        /* Pass 2: update EWMA demand history and 128 B/layer admission filter
         * using VRAM-staged deltas and SMEM saturated window deltas (zero
         * duplicate PCIe reads of demand_pub_base). */
        const std::uint64_t layer_observations = s_obs_reduce[0];
        if (tid == 0u)
        {
            s_hdr.do_admission_decay = 0u;
            if (economy_ready && layer_observations > 0u)
            {
                const std::uint32_t next_wave =
                    loadPeerPublished(binding.admission_wave_counters + layer) +
                    1u;
                binding.admission_wave_counters[layer] = next_wave;
                if (s_hdr.admission_decay_wave_period > 0u &&
                    (next_wave % s_hdr.admission_decay_wave_period) == 0u)
                {
                    s_hdr.do_admission_decay = 1u;
                }
            }
        }
        __syncthreads();

        if (layer_observations > 0u)
        {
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
                    const std::uint64_t delta =
                        scratch.phaseExpertRows()[phase][expert];
                    const auto update =
                        moeOverlayUpdateDeviceDemandHistoryEwma(
                            loadPeerPublished(binding.demand_history + offset),
                            combined_count,
                            delta,
                            s_hdr.historical_window_weight,
                            s_hdr.current_window_weight);
                    binding.demand_history[offset] = update.updated_phase_count;
                    const bool priced = (active_sources & (1u << phase)) != 0u;
                    scratch.phaseExpertRows()[phase][expert] =
                        priced ? update.updated_phase_count : 0u;
                    if (priced)
                        combined_count = update.combined_count;
                }
                scratch.expert_counts()[expert] = combined_count;
                s_expert_counts[expert] = combined_count;
            }

            if (economy_ready)
            {
                const std::uint32_t layer_filter_bytes =
                    moe_rebalance_policy::moeOverlayAdmissionFilterLayerBytes(
                        expert_count);
                const std::uint64_t layer_filter_base =
                    static_cast<std::uint64_t>(layer) * layer_filter_bytes;
                const bool do_decay = s_hdr.do_admission_decay != 0u;
                for (std::uint32_t byte_idx = tid;
                     byte_idx < layer_filter_bytes;
                     byte_idx += kControllerThreads)
                {
                    std::uint8_t packed =
                        binding.admission_filter[layer_filter_base + byte_idx];
                    const std::uint32_t e_base = byte_idx * 4u;
                    for (std::uint32_t lane = 0u;
                         lane < 4u && e_base + lane < expert_count;
                         ++lane)
                    {
                        const std::uint32_t e = e_base + lane;
                        const std::uint64_t window_delta = s_win_delta_sat[e];
                        packed = moe_rebalance_policy::
                            moeOverlayAdmissionFilterUpdateLane(
                                packed, lane, window_delta > 0u);
                        const std::uint32_t seen = moe_rebalance_policy::
                            moeOverlayAdmissionFilterGetSeen(packed, lane);
                        scratch.admission_eligible()[e] =
                            moe_rebalance_policy::moeOverlayAdmissionEligible(
                                window_delta,
                                seen,
                                s_hdr.admission_min_hits,
                                s_hdr.admission_min_seen)
                                ? 1u
                                : 0u;
                    }
                    if (do_decay)
                    {
                        packed = moe_rebalance_policy::
                            moeOverlayAdmissionFilterDecayByte(packed);
                    }
                    binding.admission_filter[layer_filter_base + byte_idx] =
                        packed;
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
                base_scratch.layer_summaries()[layer] = summary;
            }
            return;
        }

        /* Pass 3: parallel economy table loads (last_moved, service costs,
         * migration costs) + parallel exact rank sort in SMEM. */
        const std::uint64_t last_moved_layer_base =
            static_cast<std::uint64_t>(layer) * expert_count;
        for (std::uint32_t expert = tid;
             expert < expert_count;
             expert += kControllerThreads)
        {
            scratch.last_moved()[expert] = loadPeerPublished(
                binding.economy_last_moved + last_moved_layer_base + expert);
            const std::uint64_t my_count = s_expert_counts[expert];
            std::uint32_t rank = 0u;
            for (std::uint32_t other = 0u; other < expert_count; ++other)
            {
                const std::uint64_t oc = s_expert_counts[other];
                if (oc > my_count || (oc == my_count && other < expert))
                    ++rank;
            }
            scratch.ordered_experts()[rank] = expert;
        }

        const std::uint32_t service_entries =
            target_count * kMoEOverlayDeviceControllerDemandPhaseCount;
        for (std::uint32_t idx = tid;
             idx < service_entries;
             idx += kControllerThreads)
        {
            const std::uint32_t target =
                idx / kMoEOverlayDeviceControllerDemandPhaseCount;
            const std::uint32_t phase_index =
                idx % kMoEOverlayDeviceControllerDemandPhaseCount;
            scratch.serviceRows()[target][phase_index] =
                dynamicEconomyServiceCost(binding, target, layer, phase_index);
        }
        const std::uint32_t pair_entries = target_count * target_count;
        for (std::uint32_t idx = tid;
             idx < pair_entries;
             idx += kControllerThreads)
        {
            const std::uint32_t source = idx / target_count;
            const std::uint32_t destination = idx % target_count;
            const auto movement = dynamicEconomyMigrationCost(
                binding, source, destination, layer);
            scratch.transferRows()[source][destination] =
                movement.transfer_and_repack_ns;
            scratch.interferenceRows()[source][destination] =
                movement.inference_interference_ns;
        }
        __syncthreads();

        /* Pass 4 (parallel across all layer blocks): greedy target assignment,
         * initial working score, and 1-pass cycle eligibility probe. */
        if (tid != 0u)
            return;

        scratch.minimum_residency_generations()[0] = loadPeerPublished(
            &binding.economy->minimum_residency_generations);
        scratch.payoff_horizon_tokens()[0] = loadPeerPublished(
            &binding.economy->payoff_horizon_tokens);
        scratch.minimum_net_benefit_ns()[0] = loadPeerPublished(
            &binding.economy->minimum_net_benefit_ns);

        for (std::uint32_t participant = 0u;
             participant < target_count;
             ++participant)
        {
            scratch.quotas()[participant] = 0u;
#pragma unroll
            for (std::uint32_t phase = 0u;
                 phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                 ++phase)
            {
                scratch.phaseTargetRows()[phase][participant] = 0u;
            }
            if (participant < kDynamicAuthorMaxCachedTargets)
                s_working_load[participant] = 0u;
        }
        std::uint64_t layer_observed_activations = 0u;
        for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
        {
            const auto owner_index =
                static_cast<std::uint32_t>(scratch.current_owner()[expert]);
            const std::uint64_t cnt = s_expert_counts[expert];
            ++scratch.quotas()[owner_index];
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
                scratch.phaseTargetRows()[phase][owner_index] = saturatingAdd(
                    scratch.phaseTargetRows()[phase][owner_index],
                    scratch.phaseExpertRows()[phase][expert]);
            }
        }

        const std::uint32_t priority_count = s_hdr.priority_count;
        std::uint32_t assigned_total = 0u;
        bool greedy_ok = true;
        for (std::uint32_t priority_index = 0u;
             priority_index < priority_count && greedy_ok;
             ++priority_index)
        {
            const std::int32_t priority_value =
                scratch.priorities()[priority_index];
            std::uint32_t member_count = 0u;
            std::uint32_t group_quota = 0u;
            for (std::uint32_t participant = 0u;
                 participant < target_count;
                 ++participant)
            {
                if (scratch.target_priority()[participant] == priority_value)
                {
                    scratch.priority_targets()[member_count] = participant;
                    scratch.remaining()[member_count] =
                        scratch.quotas()[participant];
                    scratch.target_load()[member_count] = 0u;
                    group_quota += scratch.quotas()[participant];
                    ++member_count;
                }
            }
            std::uint32_t assigned_in_group = 0u;
            for (std::uint32_t scan = 0u;
                 scan < expert_count && assigned_in_group < group_quota;
                 ++scan)
            {
                const std::uint32_t expert = scratch.ordered_experts()[scan];
                if (scratch.desired_owner()[expert] != -1)
                    continue;
                const std::int32_t current_priority =
                    scratch.target_priority()[scratch.current_owner()[expert]];
                if (current_priority > priority_value &&
                    scratch.admission_eligible()[expert] == 0u)
                {
                    continue;
                }
                std::uint32_t selected = member_count;
                for (std::uint32_t member = 0u; member < member_count; ++member)
                {
                    if (scratch.remaining()[member] == 0u)
                        continue;
                    if (selected == member_count ||
                        scratch.target_load()[member] <
                            scratch.target_load()[selected] ||
                        (scratch.target_load()[member] ==
                             scratch.target_load()[selected] &&
                         scratch.priority_targets()[member] <
                             scratch.priority_targets()[selected]))
                    {
                        selected = member;
                    }
                }
                if (selected == member_count)
                {
                    greedy_ok = false;
                    break;
                }
                const std::int32_t assigned_target = static_cast<std::int32_t>(
                    scratch.priority_targets()[selected]);
                scratch.desired_owner()[expert] = assigned_target;
                s_des_owner[expert] =
                    static_cast<std::int16_t>(assigned_target);
                --scratch.remaining()[selected];
                scratch.target_load()[selected] = saturatingAdd(
                    scratch.target_load()[selected], s_expert_counts[expert]);
                ++assigned_in_group;
                ++assigned_total;
            }
            if (assigned_in_group != group_quota)
                greedy_ok = false;
        }

        MoEOverlayDynamicLayerPrepSummary summary{};
        summary.observations = layer_observations;
        summary.priority_count = priority_count;
        if (!greedy_ok || assigned_total != expert_count)
        {
            summary.status = 4u;
            base_scratch.layer_summaries()[layer] = summary;
            return;
        }

        const DynamicPlacementScore working_score = scoreDynamicLayer(
            scratch,
            scratch.current_owner(),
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
        summary.working_load_saturated = working_load_saturated ? 1u : 0u;

        if (s_hdr.maximum_cycles_per_layer == 0u)
        {
            summary.status = 1u;
            base_scratch.layer_summaries()[layer] = summary;
            return;
        }

        /* Exact 1-pass cycle eligibility probe (command_count == 0). If zero
         * eligible cycles exist on this layer, Kernel 2 folds `summary` in O(1);
         * on the very first eligible cycle we stop immediately (status = 2) and
         * let Kernel 2 run exact wave-budgeted selection from VRAM. */
        const bool use_compressed_search =
            target_count <= kDynamicAuthorMaxCompressedTargets &&
            expert_count <= kMoEOverlayDeviceControllerFabricMaxExperts;
        std::uint32_t *const cycle_out = scratch.cycle();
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
                s_enum[expert] = 0u;
                const auto u = static_cast<std::uint32_t>(s_cur_owner[expert]);
                const auto v = static_cast<std::uint32_t>(s_des_owner[expert]);
                if (u == v)
                    continue;
                const std::uint32_t slot = u * target_count + v;
                s_pair_next[expert] = s_pair_head[slot];
                s_pair_head[slot] = static_cast<std::uint16_t>(expert);
            }
        }
        else
        {
            for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                scratch.enumerated()[expert] = 0u;
        }

        bool found_eligible = false;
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
                      scratch.enumerated(),
                      target_count,
                      expert_count,
                      search_first);
            if (cycle_length == 0u)
                break;
            search_first = cycle_out[0] + 1u;
            if (cycle_length > summary.max_checked_cycle_len)
                summary.max_checked_cycle_len = cycle_length;
            for (std::uint32_t edge = 0u; edge < cycle_length; ++edge)
            {
                const std::uint32_t e = cycle_out[edge];
                if (use_compressed_search)
                    s_enum[e] = 1u;
                else
                    scratch.enumerated()[e] = 1u;
            }
            if (cycle_length > s_hdr.maximum_commands)
                continue;

            const DynamicPlacementScore candidate_score =
                computeCandidateLayerScore(
                    scratch,
                    working_score,
                    working_load_saturated,
                    cycle_length,
                    target_count,
                    expert_count,
                    priority_count,
                    s_working_load,
                    s_candidate_load,
                    s_target_priority_rank,
                    s_expert_counts);
            const bool improves_priority =
                candidate_score.priority_cost < working_score.priority_cost;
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
                ++summary.rejected_cycles;
                continue;
            }

            const DynamicCycleEconomyScore economy = scoreDynamicCycleEconomy(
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
            summary.residency_rejected_cycles +=
                economy.residency_eligible ? 0u : 1u;
            summary.phase_tradeoff_candidates +=
                economy.phase_non_regressing ? 0u : 1u;
            summary.improvement_floor_rejected_cycles +=
                economy.improvement_floor_met ? 0u : 1u;
            summary.payoff_rejected_cycles +=
                (economy.improvement_floor_met && !economy.payoff_eligible)
                    ? 1u
                    : 0u;
            if (!economy.eligible())
            {
                ++summary.rejected_cycles;
                continue;
            }

            found_eligible = true;
            break;
        }

        summary.status = found_eligible ? 2u : 1u;
        base_scratch.layer_summaries()[layer] = summary;
    }

    /**
     * @brief Phase 2 of `AuthorDynamicPolicy`: authoritative sequential wave fold.
     *
     * Consumes the per-layer VRAM summaries and slices prepared by
     * `authorDynamicPolicyPrepareLayersKernel` in exact canonical scan order,
     * preserving 100% bit-exact equivalence with CPU `MoEOverlayDevicePlacementPolicy`.
     */
    __device__ __forceinline__ void authorDynamicPolicy(
        const MoEOverlayDeviceControllerActionLaunch &launch,
        DynamicPolicyScratch &base_scratch) noexcept
    {
        const auto &binding = launch.binding;
        const std::uint32_t tid = threadIdx.x;

        __shared__ DynamicAuthorSharedHeader s_hdr;
        __shared__ std::uint32_t s_target_priority_rank[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_working_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_candidate_load[kDynamicAuthorMaxCachedTargets];
        __shared__ std::uint64_t s_expert_counts[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t s_cur_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::int16_t s_des_owner[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_excl[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_enum[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint16_t s_pair_head[kDynamicAuthorMaxCompressedTargets * kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint16_t s_pair_next[kMoEOverlayDeviceControllerFabricMaxExperts];
        __shared__ std::uint8_t s_dead_pair[kDynamicAuthorMaxCompressedTargets * kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint8_t s_dfs_visited[kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint8_t s_dfs_sources[kDynamicAuthorMaxCompressedTargets];
        __shared__ std::uint16_t s_dfs_min_edge[kDynamicAuthorMaxCompressedTargets];

        if (tid == 0u)
        {
            DynamicPolicyScratch scratch0 = base_scratch.forLayer(0u);
            loadDynamicAuthorHeader(
                launch,
                scratch0,
                s_hdr,
                /*s_targets=*/nullptr,
                /*s_member_pids=*/nullptr,
                s_target_priority_rank,
                /*emit_failure=*/true);
        }
        __syncthreads();
        if (s_hdr.ok == 0u)
            return;

        if (tid != 0u)
            return;

        MoEOverlayDeviceControllerPolicyResult result{};
        result.kind = raw(MoEOverlayDeviceControllerTransactionKind::DynamicPlacement);
        result.layer_scan_next = (s_hdr.layer_scan_start + 1u) % s_hdr.layer_count;
        moe_rebalance_policy::DynamicPlacementAxisProgress axis_progress;

        const std::uint32_t target_count = s_hdr.target_count;
        const std::uint32_t layer_count = s_hdr.layer_count;
        const std::uint32_t expert_count = s_hdr.expert_count;
        const std::uint32_t priority_count = s_hdr.priority_count;
        const bool use_compressed_search =
            target_count <= kDynamicAuthorMaxCompressedTargets &&
            expert_count <= kMoEOverlayDeviceControllerFabricMaxExperts;

        for (std::uint32_t layer_offset = 0u;
             layer_offset < layer_count;
             ++layer_offset)
        {
            const std::uint32_t layer =
                (s_hdr.layer_scan_start + layer_offset) % layer_count;
            const MoEOverlayDynamicLayerPrepSummary summary =
                base_scratch.layer_summaries()[layer];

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

            if (result.accepted_cycles >= s_hdr.maximum_cycles)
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
             * directly from this layer's pre-populated VRAM slice (zero PCIe
             * snapshot/history/economy reads). */
            DynamicPolicyScratch scratch = base_scratch.forLayer(layer);
            std::uint64_t layer_observed_activations = 0u;
            if (target_count <= kDynamicAuthorMaxCachedTargets)
            {
                for (std::uint32_t p = 0u; p < target_count; ++p)
                    s_working_load[p] = 0u;
            }
            for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
            {
                const std::uint64_t cnt = scratch.expert_counts()[expert];
                const std::int32_t cur = scratch.current_owner()[expert];
                const std::int32_t des = scratch.desired_owner()[expert];
                s_expert_counts[expert] = cnt;
                s_cur_owner[expert] = static_cast<std::int16_t>(cur);
                s_des_owner[expert] = static_cast<std::int16_t>(des);
                scratch.excluded()[expert] = 0u;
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
            std::uint32_t *const cycle_out = scratch.cycle();
            while (result.accepted_cycles < s_hdr.maximum_cycles &&
                   layer_cycles < s_hdr.maximum_cycles_per_layer)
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
                        scratch.enumerated()[expert] = scratch.excluded()[expert];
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
                              scratch.enumerated(),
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
                            scratch.enumerated()[e] = 1u;
                    }
                    if (result.command_count + cycle_length >
                        s_hdr.maximum_commands)
                    {
                        continue;
                    }

                    const DynamicPlacementScore candidate_score =
                        computeCandidateLayerScore(
                            scratch,
                            working_score,
                            working_load_saturated,
                            cycle_length,
                            target_count,
                            expert_count,
                            priority_count,
                            s_working_load,
                            s_candidate_load,
                            s_target_priority_rank,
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
                            scratch.excluded()[e] = 1u;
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
                            scratch.excluded()[e] = 1u;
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
                            scratch.fallback_cycle()[edge] =
                                scratch.cycle()[edge];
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
                            scratch.best_cycle()[edge] = scratch.cycle()[edge];
                        }
                    }
                }

                const std::uint32_t remaining_cycles =
                    s_hdr.maximum_cycles > result.accepted_cycles
                        ? s_hdr.maximum_cycles - result.accepted_cycles
                        : 0u;
                if (moe_rebalance_policy::DynamicPlacementAxisProgress::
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
                        scratch.best_cycle()[edge] =
                            scratch.fallback_cycle()[edge];
                    }
                }
                if (best_cycle_length == 0u)
                    break;

                for (std::uint32_t edge = 0u; edge < best_cycle_length; ++edge)
                    scratch.cycle()[edge] = scratch.best_cycle()[edge];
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
                    const auto expert = scratch.cycle()[edge];
                    const bool same =
                        scratch.target_tier()[scratch.current_owner()[expert]] ==
                        scratch.target_tier()[scratch.desired_owner()[expert]];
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
                    const std::uint32_t expert = scratch.cycle()[edge];
                    const auto source = static_cast<std::uint32_t>(
                        scratch.current_owner()[expert]);
                    const auto destination = static_cast<std::uint32_t>(
                        scratch.desired_owner()[expert]);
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

                    const std::int32_t source_priority =
                        scratch.target_priority()[source];
                    const std::int32_t destination_priority =
                        scratch.target_priority()[destination];
                    if (destination_priority < source_priority)
                        ++result.promotions;
                    else if (destination_priority > source_priority)
                        ++result.demotions;
                    else
                        ++result.same_priority_moves;

                    scratch.current_owner()[expert] =
                        static_cast<std::int32_t>(destination);
                    if (use_compressed_search)
                    {
                        s_cur_owner[expert] =
                            static_cast<std::int16_t>(destination);
                    }
                }
                for (std::uint32_t expert = 0u; expert < expert_count; ++expert)
                {
                    scratch.excluded()[expert] = 0u;
                    if (use_compressed_search)
                        s_excl[expert] = 0u;
                }
#pragma unroll
                for (std::uint32_t phase = 0u;
                     phase < kMoEOverlayDeviceControllerDemandPhaseCount;
                     ++phase)
                {
                    for (std::uint32_t participant = 0u;
                         participant < target_count;
                         ++participant)
                    {
                        scratch.phaseTargetRows()[phase][participant] = 0u;
                    }
                    for (std::uint32_t expert = 0u;
                         expert < expert_count;
                         ++expert)
                    {
                        const auto owner = static_cast<std::uint32_t>(
                            scratch.current_owner()[expert]);
                        scratch.phaseTargetRows()[phase][owner] = saturatingAdd(
                            scratch.phaseTargetRows()[phase][owner],
                            scratch.phaseExpertRows()[phase][expert]);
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
                        const auto owner = static_cast<std::uint32_t>(
                            scratch.current_owner()[expert]);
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
