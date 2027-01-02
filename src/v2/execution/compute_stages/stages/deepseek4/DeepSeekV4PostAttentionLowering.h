/**
 * @file DeepSeekV4PostAttentionLowering.h
 * @brief Participant-local post-attention lowering from the original layer cut.
 *
 * The model declares placement and phases only. This backend binder consumes
 * their original arena, runtime table and explicit ticket roles, and neither
 * rebuilds placement nor creates a private CPU transaction.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include "DeepSeekV4DecodeIngressLowering.h"
#include "DeepSeekV4GridVisitBinding.h"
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
        std::optional<GridVisitBinding> visit{}; ///< Same terminal witness as the joined attention grid.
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
        /** @return FP8 planes of the low-rank and of the output projection. */
        virtual std::array<std::shared_ptr<const ProjectionFP8PreparedOwner>, 2> exactPlanes() const = 0;
    };

    /** @brief Validate original local output/collective refs and retain only their fused cold owner. */
    std::unique_ptr<FusedWoProjectionOwner> makeFusedWoProjectionOwner(ComputeGraph &graph,
        const ExactPrefillIngressRows &rows, const AttentionProjectionFrontier &frontier);

    std::unique_ptr<FusedWoProjectionOwner> makePreSumProjection(ComputeGraph &,
        const ExactDecodeRow &, const AttentionProjectionFrontier &);

    /**
     * @brief Persistent memory for a verifier second grid whose rows run as ordinary decode rows (DeepSeekV4VerifierUndo.h).
     * Intervals of one arena root: scratch and banks of the rows, shared by all layers.
     */
    struct VerifierPostDecodeRows
    {
        TensorBase *root;
        std::size_t scratchOffset, scratchBytes, banksOffset, banksBytes;
        const std::uint32_t *liveRows = nullptr; ///< Optional device live-row count word for counted wide serving bodies (Issue #163 Stage 2).
    };

    /** @brief Take over the output projection pair of one verifier width for its joined first-half grid. */
    std::unique_ptr<FusedWoProjectionOwner> makePreSumProjection(ComputeGraph &graph, DeviceId device, int width,
        const GraphNodeRef &grouped, const GraphNodeRef &projection);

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

    /**
     * @brief Publish the persistent banks of the decode dataflow kernels before serial graph-family workspace is sealed.
     * @param graph Non-executable decode graph. One declaration serves all layers, because they share the banks.
     * @param after Any node of the graph; it only keeps the declaration connected.
     * @param major,minor Compute capability of the participant. Others than Hopper declare nothing.
     */
    void declareDecodeFlowWorkspace(ComputeGraph &graph, const ForwardInput &input, const GraphNodeRef &after, int major, int minor);

    /** @brief Bind original local FFN and residual writes after the retained verifier projection. */
    void lowerExactVerifierPostAttention(ComputeGraph &graph, DeviceId device, int width, const PostAttentionFrontier &frontiers,
        std::optional<DSparkPrefillHCTapeBinding> tape = std::nullopt, std::optional<VerifierPostDecodeRows> decodeRows = std::nullopt);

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
