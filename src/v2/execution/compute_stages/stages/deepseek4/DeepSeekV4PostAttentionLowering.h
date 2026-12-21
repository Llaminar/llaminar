/**
 * @file DeepSeekV4PostAttentionLowering.h
 * @brief Participant-local post-attention lowering from the original layer cut.
 *
 * The model declares placement and phases only. This backend binder consumes
 * their original arena, runtime table and explicit ticket roles, and neither
 * rebuilds placement nor creates a private CPU transaction.
 */
#pragma once

#include "DeepSeekV4DecodeIngressLowering.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "execution/compute_stages/IComputeStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include <array>

namespace llaminar2::deepseek4
{
    /** @brief Exact original output and FFN retirement references in the composed graph. */
    struct PostAttentionFrontier
    {
        GraphNodeRef grouped, projection, attentionWrite, ffnWrite;
        GraphNodeRef projectionSum; ///< Explicit rank-local FP32 sum; never contracted into a compute stage.
        GraphNodeRef ffnSum; ///< Dense TP: local FFN sum or the mapped shared-partial sum.
        /** @brief Original external reduction edges. None of these collectives enter local compute. */
        struct Mapped
        {
            GraphNodeRef fragments, shared, reduction, combine;
        };
        std::optional<Mapped> mapped;
    };

    /** @brief One manifested layer's observation in the original PMA-backed target arena. */
    struct DSparkPrefillHCTapeBinding
    {
        FloatBinding root; ///< Original DSPARK_CONTEXT_CAPTURE root (not a copied trunk).
        int window, layers, ordinal;
        std::optional<DeviceRowRange::CaptureIdentity> rows; ///< Counted prefill identity; absent for exact verifier rows.
    };

    /** @brief The dense projection chain in front of existing graph-owned HC and ExpertOverlay FFN. */
    struct AttentionProjectionFrontier
    {
        GraphNodeRef grouped, projection, sum, attentionWrite;
        GraphNodeRef raw; ///< Optional original counted raw store ordered after attention.
    };

    namespace cuda { struct AttentionOutputPartialBinding; }
    namespace cuda::split_output { struct FusedWoOutputCut; }

    /** @brief Cold output sub-owner of a contracted sparse+Wo capture.
     * Never inserted as an independent graph node in the fused family. */
    class FusedWoProjectionOwner : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        using IComputeStage::IComputeStage;
        virtual std::shared_ptr<const cuda::split_output::FusedWoOutputCut> fusedCut(void *stream) const = 0;
        virtual const cuda::AttentionOutputPartialBinding &preSumCut(void *stream) const = 0;
        virtual std::array<TensorBase *, 3> fusedOutputRoots() const noexcept = 0;
    };

    /** @brief Validate original local output/collective refs and retain only their fused cold owner. */
    std::unique_ptr<FusedWoProjectionOwner> makeFusedWoProjectionOwner(ComputeGraph &graph,
        const ExactPrefillIngressRows &rows, const AttentionProjectionFrontier &frontier);

    std::unique_ptr<FusedWoProjectionOwner> makePreSumProjection(ComputeGraph &,
        const ExactDecodeRow &, const AttentionProjectionFrontier &);

    /** @brief Contract the verifier's original local Wo pair without committing residual or cache state. */
    void lowerExactVerifierOutput(ComputeGraph &graph, DeviceId device, int width, GraphNodeRef grouped, GraphNodeRef projection);

    /**
     * @brief Contract the participant's projection producers only, preserving the explicit native sum.
     * @param graph Original local attention DAG with its collective and downstream HC consumer.
     * @param rows The counted chunk owner. Fixed TP decode always owns Wo inside the pre-sum.
     * @param frontier Edges that must preserve local partial → native sum → HC publication.
     */
    void lowerAttentionProjectionPartial(ComputeGraph &graph, ExactPrefillIngressRows rows,
        const AttentionProjectionFrontier &frontier);

    /**
     * @brief Fuse a counted whole output projection and raw publication before external FFN service.
     *
     * The original HC consumer and the later routed ticket are left in the
     * graph. No collective, CPU participant, or CPU transport is absorbed by
     * this local contraction.
     */
    void lowerCountedLocalAttentionOutput(ComputeGraph &graph, ExactPrefillIngressRows rows,
        const AttentionProjectionFrontier &frontier);

    /** @brief Quote dedicated counted Wo scratch in a non-executable graph,
     * before its device count and first workspace generation exist. */
    void declareCountedAttentionOutputWorkspace(ComputeGraph &graph, DeviceId device, int capacity,
        GraphNodeRef grouped, GraphNodeRef projection);

    /** @brief Publish the rounded post plane before serial graph-family workspace is sealed. */
    void declareCountedRoundedPostWorkspace(ComputeGraph &graph, const ForwardInput &input,
        const PostAttentionFrontier &frontiers, CountedRoutedArithmetic routedArithmetic);

    /** @brief Bind original local FFN and residual writes after the retained verifier projection. */
    void lowerExactVerifierPostAttention(ComputeGraph &graph, DeviceId device, int width, const PostAttentionFrontier &frontiers,
        std::optional<DSparkPrefillHCTapeBinding> tape = std::nullopt);

    /**
     * @brief Contract the original CUDA output/FFN region with the declared execution boundary.
     * @param graph Original cold merged attention/FFN declaration.
     * @param rows The exact ordinary decode or counted prefill owner, not a bucket-size test.
     * @param frontiers Original output projection chain and final paired HC write.
     * @param boundary Exact physical service policy; a missing CPU ticket cannot become a singleton.
     * @param tape The optional manifested local HC observation; invalid for nonlocal cuts or exact decode.
     * @throws std::invalid_argument If the graph lacks the complete original operands or ticket witness.
     */
    void lowerPackedPostAttention(ComputeGraph &graph, AttentionIngressRows rows,
        const PostAttentionFrontier &frontiers, PostAttentionBoundary boundary,
        std::optional<DSparkPrefillHCTapeBinding> tape = std::nullopt);
}
