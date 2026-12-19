/**
 * @file MoEOverlaySharedDispatchSelection.h
 * @brief Stateless original-row selection for one authenticated shared channel group.
 *
 * The original router and same acquired bank select useful rows against fixed
 * original consumer identities. This
 * helper owns no union mask, placement state, counters or storage. Metadata
 * validates the complete prefix before the mapped row writer executes.
 */
#pragma once
#include "MoEOverlayActivationPacketABI.h"
#include <span>
#include <bit>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_SHARED_ROW_HD __host__ __device__
#else
#define LLAMINAR_SHARED_ROW_HD
#endif
namespace llaminar2 {
    /** @brief Original cold target/member identity; no expert membership or epoch state. */
    struct MoEOverlaySharedDispatchTarget
    {
        std::int32_t participant = -1;
        MoEOverlayJointRouteTarget membership{};
    };
    /**
     * @brief Authenticate a shared consumer group before retaining its channel pointers.
     * @param experts Original source expert axis.
     * @param layer Original model-global layer.
     * @param members Complete original transport consumer identities.
     * @return Whether members are unique, fixed and belong to this captured geometry.
     */
    inline bool validateMoEOverlaySharedDispatchGroup(
        std::uint32_t experts, std::int32_t layer,
        std::span<const MoEOverlaySharedDispatchTarget> members) noexcept
    {
        if (!experts || experts > moe_runtime_abi::kMaxExperts || layer < 0 || members.empty())
            return false;
        for (std::size_t i = 0; i < members.size(); ++i)
        {
            if (members[i].participant < 0 ||
                !members[i].membership.validFor(experts, members[i].participant, layer))
                return false;
            for (std::size_t prior = 0; prior < i; ++prior)
                if (members[prior].participant == members[i].participant)
                    return false;
        }
        return true;
    }
    /**
     * @brief Test exact IEEE signed zero independently of a GPU program's FTZ arithmetic.
     * @param weight Original finite coefficient, validated separately before compaction.
     * @return True only for the two zero encodings; nonzero subnormals remain live data.
     */
    LLAMINAR_SHARED_ROW_HD inline bool moeOverlayJointRouteWeightIsZero(float weight) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return (__float_as_uint(weight) & 0x7fffffffu) == 0u;
#else
        return (std::bit_cast<std::uint32_t>(weight) & 0x7fffffffu) == 0u;
#endif
    }
    /** @brief Complete row decision; invalid inputs never authorize a write. */
    enum class MoEOverlaySharedRowDecision : std::uint8_t
    {
        Invalid,
        Unneeded,
        Needed
    };
    /** @brief Original token/slot geometry shared by exact GPU-lane and hosted row selection. */
    struct MoEOverlayOriginalDispatchRouteRows
    {
        const float *experts = nullptr;
        const float *weights = nullptr;
        const std::int32_t *live_rows = nullptr;
        std::int32_t capacity = 0;
        std::int32_t top_k = 0;
        std::uint32_t expert_count = 0;
        std::int32_t model_layer = -1;
    };

    /**
     * @brief Authenticate a live token's original routes and evaluate its consumers in slot order.
     * @tparam Choose Decisions authored by the original consumer group, independent of packet storage.
     * @param rows The exact router outputs and native row authority.
     * @param routes Exact request-acquired participant/cohort bank.
     * @param epoch Epoch of the same selected bank.
     * @param row Original token coordinate; inactive suffixes are never read.
     * @param choose Validate and classify each valid non-neutral route.
     * @return Whether at least one original consumer needs this token, or any contract failed.
     */
    template<typename Choose>
    LLAMINAR_SHARED_ROW_HD inline MoEOverlaySharedRowDecision
    selectMoEOverlayOriginalDispatchRow(const MoEOverlayOriginalDispatchRouteRows &rows,
        const std::int32_t *routes, std::uint64_t epoch, std::int32_t row, Choose choose) noexcept
    {
        if (!routes || !rows.experts || !rows.weights || row < 0 || !epoch || rows.capacity <= 0 ||
            rows.top_k <= 0 || !rows.expert_count || rows.model_layer < 0)
            return MoEOverlaySharedRowDecision::Invalid;
        const auto active = rows.live_rows ? *rows.live_rows : rows.capacity;
        if (active < 0 || active > rows.capacity) return MoEOverlaySharedRowDecision::Invalid;
        if (row >= active) return MoEOverlaySharedRowDecision::Unneeded;
        bool needed = false;
        for (int slot = 0; slot < rows.top_k; ++slot)
        {
            const auto coordinate = static_cast<std::size_t>(row) * rows.top_k + slot;
            const float value = rows.experts[coordinate], weight = rows.weights[coordinate];
            if (!(value >= 0.0f && value < rows.expert_count) ||
                !(weight >= -0x1.fffffep+127F && weight <= 0x1.fffffep+127F))
                return MoEOverlaySharedRowDecision::Invalid;
            const auto expert = static_cast<std::int32_t>(value);
            if (static_cast<float>(expert) != value) return MoEOverlaySharedRowDecision::Invalid;
            const auto target = routes[expert];
            if (MoEOverlayRouteTarget::fromWord(target).isCohort() && moeOverlayJointRouteWeightIsZero(weight))
                continue;
            const auto selection = choose(expert, target);
            if (selection == MoEOverlaySharedRowDecision::Invalid) return selection;
            needed = needed || selection == MoEOverlaySharedRowDecision::Needed;
        }
        return needed ? MoEOverlaySharedRowDecision::Needed : MoEOverlaySharedRowDecision::Unneeded;
    }

    /**
     * @brief Decide whether the original CPU receiver union needs one token, without duplicate rows.
     * @param rows The exact routed source operands of this ticket.
     * @param acquired_routes Original placement authority selected by the request epoch.
     * @param epoch That exact nonzero acquired epoch.
     * @param row Original token coordinate.
     * @param consumers Cold authenticated CPU consumer membership (not a second owner table).
     * @param count Number of admitted CPU consumers in the original group.
     * @return One needed row for the union, even if several original CPU consumers need it.
     */
    LLAMINAR_SHARED_ROW_HD inline MoEOverlaySharedRowDecision
    selectMoEOverlayHostedDispatchRow(const MoEOverlayOriginalDispatchRouteRows &rows,
        const std::int32_t *acquired_routes, std::uint64_t epoch, std::int32_t row,
        const MoEOverlaySharedDispatchTarget *consumers, std::uint32_t count) noexcept
    {
        if (!consumers || !count) return MoEOverlaySharedRowDecision::Invalid;
        return selectMoEOverlayOriginalDispatchRow(rows, acquired_routes, epoch, row,
            [&](std::int32_t expert, std::int32_t word) {
                if (MoEOverlayRouteTarget::fromWord(word).isAbsent()) return MoEOverlaySharedRowDecision::Invalid;
                bool needed = false;
                for (std::uint32_t i = 0; i < count; ++i)
                {
                    const auto &member = consumers[i];
                    std::int32_t target = -1;
                    if (member.participant < 0 || !member.membership.validFor(rows.expert_count, member.participant, rows.model_layer) ||
                        !member.membership.resolve(expert, word, &target))
                        return MoEOverlaySharedRowDecision::Invalid;
                    needed = needed || target == member.participant;
                }
                return needed ? MoEOverlaySharedRowDecision::Needed : MoEOverlaySharedRowDecision::Unneeded;
            });
    }

    /**
     * @brief Resolve one original row against every original consumer, without mutation.
     * @param launch Immutable source operand and original group descriptor.
     * @param routes Acquired original placement bank, not an independent owner table.
     * @param epoch SAME acquired placement epoch; the outer grant validates selector/generation.
     * @param row Original physical row owned by one copy CTA.
     * Keep the GPU route loop on the launch operands directly: a callback over a
     * materialized row view increases live registers in inlined verifier callers.
     * Slot validation matches selectMoEOverlayOriginalDispatchRow. The launch
     * geometry (physical_rows, top_k, expert_count, model layer) is not
     * rechecked per row: MoEOverlayActivationDispatchPackLaunch::valid()
     * admits it, and every reread stays live in the inlined gfx906 verifier,
     * which then spills at its two-wave register cap.
     * @return Needed exactly once if any consumer selects an original route slot.
     */
    LLAMINAR_SHARED_ROW_HD inline MoEOverlaySharedRowDecision
    selectMoEOverlaySharedRow(const MoEOverlayActivationDispatchPackLaunch &launch,
                              const std::int32_t *routes, std::uint64_t epoch,
                              std::int32_t row) noexcept
    {
        if (!routes || !launch.route_expert_ids_fp32 || !launch.route_weights || row < 0 ||
            ((launch.shared_row_controls == nullptr) != (launch.shared_row_target_count == 0u)) ||
            epoch == 0)
            return MoEOverlaySharedRowDecision::Invalid;
        const auto active =
            launch.active_row_count_device ? *launch.active_row_count_device : launch.physical_rows;
        if (active < 0 || active > launch.physical_rows)
            return MoEOverlaySharedRowDecision::Invalid;
        if (row >= active)
            return MoEOverlaySharedRowDecision::Unneeded;
        bool needed = false;
        for (int slot = 0; slot < launch.packet.top_k; ++slot)
        {
            const auto coordinate = static_cast<std::size_t>(row) * launch.packet.top_k + slot;
            const float value = launch.route_expert_ids_fp32[coordinate],
                        weight = launch.route_weights[coordinate];
            if (!(value >= 0.0f && value < launch.placement.expert_count) ||
                !(weight >= -0x1.fffffep+127F && weight <= 0x1.fffffep+127F))
                return MoEOverlaySharedRowDecision::Invalid;
            const auto expert = static_cast<std::int32_t>(value);
            if (static_cast<float>(expert) != value)
                return MoEOverlaySharedRowDecision::Invalid;
            if (MoEOverlayRouteTarget::fromWord(routes[expert]).isCohort() &&
                moeOverlayJointRouteWeightIsZero(weight))
                continue;
            if (launch.shared_row_target_count == 0u)
            {
                std::int32_t selected = -1;
                if (!launch.joint_route_target.validFor(launch.placement.expert_count,
                                                        launch.target_participant_id,
                                                        launch.model_layer_index) ||
                    !launch.joint_route_target.resolve(expert, routes[expert], &selected))
                    return MoEOverlaySharedRowDecision::Invalid;
                needed = needed || selected == launch.target_participant_id;
            }
            if (launch.shared_row_target_count != 0u)
            {
                const auto target = MoEOverlayRouteTarget::fromWord(routes[expert]);
                for (std::uint32_t member = 0; member < launch.shared_row_target_count; ++member)
                {
                    const auto &channel = launch.shared_row_controls[member].channel;
                    const bool joint =
                        channel.return_role !=
                        static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary);
                    if (!moeOverlayActivationReturnRoleValid(channel.return_role) ||
                        (joint && channel.cohort_target >= -1) ||
                        (!joint && channel.cohort_target != -1))
                        return MoEOverlaySharedRowDecision::Invalid;
                    if (joint && target.isWhole() &&
                        routes[expert] == channel.target_participant_id)
                        return MoEOverlaySharedRowDecision::Invalid;
                    needed =
                        needed ||
                        (target.isWhole() && routes[expert] == channel.target_participant_id) ||
                        (joint && routes[expert] == channel.cohort_target);
                }
            }
        }
        return needed ? MoEOverlaySharedRowDecision::Needed : MoEOverlaySharedRowDecision::Unneeded;
    }

    /**
     * @brief Zero-PCIe-read fast row selector using pre-validated immutable member channel targets.
     *
     * Identical contract to @ref selectMoEOverlaySharedRow, eliminating per-row uncached PCIe
     * channel-header reads when the caller already holds authenticated member targets in GPU
     * device memory or CTA shared memory.
     */
    struct MoEOverlayCachedSharedMember
    {
        std::int32_t target_participant_id = -1;
        std::int32_t cohort_target = -1;
        std::uint8_t is_joint = 0u;
        std::uint8_t pad[3]{};
    };

    LLAMINAR_SHARED_ROW_HD inline MoEOverlaySharedRowDecision
    selectMoEOverlaySharedRowWithCachedMembers(
        const MoEOverlayActivationDispatchPackLaunch &launch,
        const std::int32_t *routes,
        std::uint64_t epoch,
        std::int32_t row,
        const MoEOverlayCachedSharedMember *members,
        std::uint32_t member_count) noexcept
    {
        if (!routes || !launch.route_expert_ids_fp32 || !launch.route_weights || row < 0 ||
            !members || member_count == 0u || epoch == 0u)
            return MoEOverlaySharedRowDecision::Invalid;
        const auto active =
            launch.active_row_count_device ? *launch.active_row_count_device : launch.physical_rows;
        if (active < 0 || active > launch.physical_rows)
            return MoEOverlaySharedRowDecision::Invalid;
        if (row >= active)
            return MoEOverlaySharedRowDecision::Unneeded;
        bool needed = false;
        for (int slot = 0; slot < launch.packet.top_k; ++slot)
        {
            const auto coordinate = static_cast<std::size_t>(row) * launch.packet.top_k + slot;
            const float value = launch.route_expert_ids_fp32[coordinate],
                        weight = launch.route_weights[coordinate];
            if (!(value >= 0.0f && value < launch.placement.expert_count) ||
                !(weight >= -0x1.fffffep+127F && weight <= 0x1.fffffep+127F))
                return MoEOverlaySharedRowDecision::Invalid;
            const auto expert = static_cast<std::int32_t>(value);
            if (static_cast<float>(expert) != value)
                return MoEOverlaySharedRowDecision::Invalid;
            const auto route_word = routes[expert];
            const auto target = MoEOverlayRouteTarget::fromWord(route_word);
            if (target.isCohort() && moeOverlayJointRouteWeightIsZero(weight))
                continue;
            for (std::uint32_t member = 0; member < member_count; ++member)
            {
                const auto &m = members[member];
                if (m.is_joint != 0u && target.isWhole() && route_word == m.target_participant_id)
                    return MoEOverlaySharedRowDecision::Invalid;
                needed =
                    needed ||
                    (target.isWhole() && route_word == m.target_participant_id) ||
                    (m.is_joint != 0u && route_word == m.cohort_target);
            }
        }
        return needed ? MoEOverlaySharedRowDecision::Needed : MoEOverlaySharedRowDecision::Unneeded;
    }
    /** @brief Write one useful element after complete-prefix validation and row selection. */
    LLAMINAR_SHARED_ROW_HD inline void
    copyMoEOverlaySharedRowElement(const MoEOverlayActivationDispatchPackLaunch &launch,
                                   std::int32_t row, std::int32_t column) noexcept
    {
        const auto index = static_cast<std::size_t>(row) * launch.packet.d_model + column;
        launch.packet.hidden_rows_fp32[index] = launch.hidden_rows_fp32[index];
    }

}
#undef LLAMINAR_SHARED_ROW_HD
