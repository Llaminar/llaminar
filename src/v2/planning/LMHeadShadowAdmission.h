/**
 * @file LMHeadShadowAdmission.h
 * @brief PhysicalMemoryAuthority BOM admission for Track 70 Certified Q4_0_L2opt M=1 LMHead Shadow Screening.
 *
 * Evaluates post-mandatory VRAM headroom across every GPU participant that owns
 * `output.weight` (or a tied `token_embd.weight` LM head) BEFORE the immutable
 * `PhysicalMemoryPlanAdmissionCertificate` is minted.
 *
 * All participating GPU vocabulary shards in a plan make one symmetric decision:
 *   - If every terminal GPU participant has `admission_available_bytes >= incrementalBytes()
 *     + shadow_bytes + workspace_bytes + kLMHeadShadowSafetyMarginBytes` and the resulting
 *     `PhysicalMemoryPlan` fits (including rank-host-pool checks), the exact BOM delta is
 *     billed to `PhysicalMemoryOwner::AdditionalModelWeights` + `ExecutionWorkspace` and
 *     `LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt` is sealed.
 *   - Otherwise (e.g. tight-VRAM models like `4xMI50 UD-Q6_K_XL` with ~85 MiB/GPU free),
 *     `LMHeadShadowScreenPolicy::Standard1Pass` is sealed cleanly without failing admission.
 */

#pragma once

#include "kernels/common/LMHeadShadowScreenContract.h"
#include "planning/MemoryPlanner.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    /** @brief Per-allocator BOM delta for one GPU participant owning an eligible LMHead shard. */
    struct LMHeadShadowParticipantCharge
    {
        PhysicalMemoryResource resource;
        std::size_t shadow_weight_bytes = 0u;
        std::size_t shadow_workspace_bytes = 0u;
        int vocab_local = 0;
        int hidden_dim = 0;
        std::uint8_t native_codebook_id = 0u;
        bool already_resident = false;
    };

    /** @brief Pre-computed admission request passed into certificate sealing (ordinary or overlay). */
    struct LMHeadShadowAdmissionRequest
    {
        std::vector<LMHeadShadowParticipantCharge> participants;
        /**
         * True when overlay setup already billed these exact PMA charges onto the
         * base physical budgets before greedy preferred-tier expert packing so
         * `draft.admit(...)` seals `CertifiedQ4_0L2Opt` without double-billing.
         */
        bool pre_reserved_in_base_plan = false;

        [[nodiscard]] bool eligible() const noexcept
        {
            return !participants.empty();
        }
    };

    /**
     * @return True iff none of @p request's terminal GPU participants appear in @p excluded.
     *
     * Used by TieredOverlay pre-reservation to ensure Track 70 shadow VRAM is reserved
     * ahead of greedy automatic preferred-tier packing only on non-fallback tiers, never
     * starving mandatory fallback expert coverage.
     */
    [[nodiscard]] inline bool lmHeadShadowParticipantsExcludeAllocators(
        const LMHeadShadowAdmissionRequest &request,
        std::span<const PhysicalMemoryAllocatorIdentity> excluded) noexcept
    {
        if (!request.eligible())
            return false;
        for (const auto &p : request.participants)
        {
            const PhysicalMemoryAllocatorIdentity id{
                .world_rank = p.resource.world_rank,
                .device = p.resource.device,
            };
            if (std::find(excluded.begin(), excluded.end(), id) != excluded.end())
                return false;
        }
        return true;
    }

    /**
     * @return True iff pre-reserving Track 70 shadow VRAM ahead of greedy preferred-tier
     *         overlay expert packing is net-economical on @p request.
     *
     * Economy basis (vs already-coalesced 1-launch fused-argmax):
     *   - `Q8_0` (`CB = 19`, `1.0625 B/elem` -> `0.5625 B/elem`, `-47%` traffic, `1.75x`
     *     speedup, `-160..-185 us/hop`) strongly dominates displacing `~1.4..2.3` preferred-tier
     *     experts/layer across all decode modes (`off`, `f7`, `f15`, `dyn15`).
     *   - `Q6_K` (`CB = 8`, `0.8125 B/elem` -> `0.5625 B/elem`) already executes via the
     *     1-launch coalesced Q6_K fused-argmax (`~299 us/hop`), so actively evicting tiny
     *     low-bit experts (`~5..9 experts/L`) from a preferred GPU tier regresses `M=1` and
     *     prefill. `Q6_K` still admits Track 70 automatically at zero expert cost whenever
     *     post-quota headroom fits (standalone GPUs or pinned/headroom-available overlays).
     */
    [[nodiscard]] inline bool lmHeadShadowShouldPreReserveAheadOfOverlayExperts(
        const LMHeadShadowAdmissionRequest &request,
        std::span<const PhysicalMemoryAllocatorIdentity> fallback_allocators,
        bool allow_q6k_for_draft_diet = false) noexcept
    {
        if (!lmHeadShadowParticipantsExcludeAllocators(request, fallback_allocators))
            return false;
        for (const auto &p : request.participants)
        {
            const bool eligible_cb =
                (p.native_codebook_id == kLMHeadShadowCodebookQ8_0) ||
                (allow_q6k_for_draft_diet && p.native_codebook_id == kLMHeadShadowCodebookQ6_K);
            if (!eligible_cb)
                return false;
        }
        return true;
    }

    /** @brief Immutable BOM selection returned before minting PhysicalMemoryPlanAdmissionCertificate. */
    struct LMHeadShadowAdmissionSelection
    {
        LMHeadShadowScreenPolicy policy = LMHeadShadowScreenPolicy::Standard1Pass;
        PhysicalMemoryPlan physical_plan;
        std::size_t max_per_device_bytes = 0u;
    };

    namespace detail
    {
        /** @return NativeQuantised codebook ID (`19` for Q8_0, `8` for Q6_K), or `0` if ineligible. */
        [[nodiscard]] inline std::uint8_t resolveLMHeadShadowCodebook(
            const ModelMemoryProfile &profile) noexcept
        {
            const TensorSizeInfo *output_info = nullptr;
            const TensorSizeInfo *embed_info = nullptr;
            for (const auto &t : profile.tensors)
            {
                if (t.name == "output.weight")
                {
                    output_info = &t;
                    break;
                }
                if (t.name == "token_embd.weight")
                    embed_info = &t;
            }
            const TensorSizeInfo *head = output_info ? output_info : embed_info;
            if (!head)
                return 0u;
            if (head->quant_type == "Q8_0")
                return kLMHeadShadowCodebookQ8_0;
            if (head->quant_type == "Q6_K")
                return kLMHeadShadowCodebookQ6_K;
            return 0u;
        }
    } // namespace detail

    /**
     * @brief Build a typed Track 70 admission request for all terminal GPU participants in @p devices.
     *
     * Returns an empty (ineligible) request when disabled via `LLAMINAR_LM_HEAD_SHADOW_SCREEN=0`,
     * when the model's LM head is neither `Q8_0` nor `Q6_K`, when no GPU participant owns the
     * terminal head, or when any terminal GPU shard falls below minimum geometry thresholds.
     */
    [[nodiscard]] inline LMHeadShadowAdmissionRequest buildLMHeadShadowAdmissionRequest(
        const ModelMemoryProfile &profile,
        std::span<const DevicePlanConfig> devices)
    {
        LMHeadShadowAdmissionRequest req;
        if (!lmHeadShadowScreenEnabled(true))
            return req;

        const std::uint8_t cb = detail::resolveLMHeadShadowCodebook(profile);
        if (cb == 0u || profile.vocab_size <= 0 ||
            profile.d_model < kLMHeadShadowMinHiddenDim || (profile.d_model & 31) != 0)
        {
            return req;
        }

        const int main_layers = profile.mainLayerCount();
        for (const auto &cfg : devices)
        {
            if (!cfg.device.is_gpu())
                continue;
            if (cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph)
                continue;
            if (!cfg.weight_residency.includesNonRoutedWeights())
                continue;
            const int last = (cfg.last_layer < 0) ? (main_layers - 1) : cfg.last_layer;
            if (last < main_layers - 1)
                continue;

            const int shards = std::max(1, cfg.total_shards);
            const int vocab_local = (profile.vocab_size + shards - 1) / shards;
            if (vocab_local < kLMHeadShadowMinVocabShard)
            {
                // Require uniform eligibility across all terminal GPU participants.
                req.participants.clear();
                return req;
            }

            // Slimmed Track 70 Q4_0_L2opt shadow slab (`qs + ds + radii`, ~171 MiB/GPU at N=124160, K=2560);
            // sparse Seed1/Pass2 refinement reads directly from already-resident block-major native weights.
            const auto geom = computeLMHeadShadowMemoryGeometry(
                vocab_local, profile.d_model, cb, /*native_meta_coded=*/false, 0u);
            if (!geom.valid())
            {
                req.participants.clear();
                return req;
            }
            const auto ws = computeLMHeadShadowWorkspaceBytes(vocab_local);
            const std::size_t ws_bytes =
                alignUp256(ws.ub_bytes) + alignUp256(ws.survivor_ids_bytes) +
                alignUp256(ws.control_bytes) + alignUp256(ws.draft_shortlist_bytes);

            req.participants.push_back(LMHeadShadowParticipantCharge{
                .resource = cfg.deviceResource(),
                .shadow_weight_bytes = geom.total_device_bytes,
                .shadow_workspace_bytes = ws_bytes,
                .vocab_local = vocab_local,
                .hidden_dim = profile.d_model,
                .native_codebook_id = cb,
                .already_resident = (cfg.prepared_weight_admission ==
                                     PreparedWeightAdmission::ReuseCertifiedCompleteSet),
            });
        }
        return req;
    }

    /**
     * @brief Admit Track 70 shadow screening into @p base_plan if every terminal GPU participant fits with margin.
     *
     * Never throws on tight VRAM: returns `Standard1Pass` with @p base_plan unchanged when any
     * owning GPU allocator lacks `shadow_weight_bytes + shadow_workspace_bytes + kLMHeadShadowSafetyMarginBytes`.
     */
    [[nodiscard]] inline LMHeadShadowAdmissionSelection selectLMHeadShadowAdmission(
        const LMHeadShadowAdmissionRequest &request,
        const PhysicalMemoryPlan &base_plan)
    {
        LMHeadShadowAdmissionSelection out{
            .policy = LMHeadShadowScreenPolicy::Standard1Pass,
            .physical_plan = base_plan,
            .max_per_device_bytes = 0u,
        };
        if (!request.eligible() || !base_plan.fits())
            return out;

        if (request.pre_reserved_in_base_plan)
        {
            std::size_t max_bytes = 0u;
            for (const auto &p : request.participants)
            {
                const PhysicalMemoryAllocatorIdentity id{
                    .world_rank = p.resource.world_rank,
                    .device = p.resource.device,
                };
                const PhysicalMemoryBOM *bom = base_plan.find(id);
                if (!bom)
                    return out;
                if (bom->bytes(PhysicalMemoryOwner::AdditionalModelWeights) < p.shadow_weight_bytes ||
                    bom->bytes(PhysicalMemoryOwner::ExecutionWorkspace) < p.shadow_workspace_bytes)
                {
                    return out;
                }
                max_bytes = std::max(max_bytes, p.shadow_weight_bytes + p.shadow_workspace_bytes);
            }
            out.policy = LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt;
            out.physical_plan = base_plan;
            out.max_per_device_bytes = max_bytes;
            return out;
        }

        PhysicalMemoryPlanBuilder builder(base_plan);
        std::size_t max_bytes = 0u;
        for (const auto &p : request.participants)
        {
            const PhysicalMemoryAllocatorIdentity id{
                .world_rank = p.resource.world_rank,
                .device = p.resource.device,
            };
            const PhysicalMemoryBOM *bom = base_plan.find(id);
            if (!bom)
                return out;

            const std::size_t weight_credit = p.already_resident ? p.shadow_weight_bytes : 0u;
            const std::size_t incremental_weight = p.shadow_weight_bytes - weight_credit;
            const std::size_t delta = incremental_weight + p.shadow_workspace_bytes;
            const std::size_t required_with_margin =
                p.already_resident ? delta : (delta + kLMHeadShadowSafetyMarginBytes);
            const std::size_t avail = bom->resource().admission_available_bytes;
            const std::size_t used = bom->incrementalBytes();
            if (avail < used || (avail - used) < required_with_margin)
            {
                LOG_INFO("[LMHeadShadowAdmission] Sealing Standard1Pass on "
                         << p.resource.device.toString()
                         << " (headroom=" << ((avail >= used) ? ((avail - used) / (1024u * 1024u)) : 0u)
                         << " MiB < required " << (delta / (1024u * 1024u))
                         << " MiB + " << (kLMHeadShadowSafetyMarginBytes / (1024u * 1024u)) << " MiB margin)");
                return out;
            }
            builder.add(p.resource, PhysicalMemoryOwner::AdditionalModelWeights, p.shadow_weight_bytes, weight_credit);
            builder.add(p.resource, PhysicalMemoryOwner::ExecutionWorkspace, p.shadow_workspace_bytes);
            max_bytes = std::max(max_bytes, p.shadow_weight_bytes + p.shadow_workspace_bytes);
        }

        PhysicalMemoryPlan candidate = builder.build();
        if (!candidate.fits())
            return out;

        LOG_INFO("[LMHeadShadowAdmission] Admitted CertifiedQ4_0L2Opt across "
                 << request.participants.size() << " terminal GPU participant(s) ("
                 << (max_bytes / (1024u * 1024u)) << " MiB/GPU billed to PMA AdditionalModelWeights+ExecutionWorkspace)");
        out.policy = LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt;
        out.physical_plan = std::move(candidate);
        out.max_per_device_bytes = max_bytes;
        return out;
    }

    /** @brief Convenience overload combining request construction and BOM admission. */
    [[nodiscard]] inline LMHeadShadowAdmissionSelection selectLMHeadShadowAdmission(
        const ModelMemoryProfile &profile,
        std::span<const DevicePlanConfig> devices,
        const PhysicalMemoryPlan &base_plan)
    {
        return selectLMHeadShadowAdmission(
            buildLMHeadShadowAdmissionRequest(profile, devices), base_plan);
    }

} // namespace llaminar2
