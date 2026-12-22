/**
 * @file DeepSeekV4DSparkCPUCanonicalStorage.h
 * @brief A single cold CPU declaration for all paired graph and controller operands.
 *
 * The native control and comparison regions are typed allocations, not
 * objects placed inside INT32 tensor backing. All allocations claim the same
 * original rank PMA; the live runner frontier is never part of these roots.
 */
#pragma once

#include "DeepSeekV4DSparkCPUAcceptedState.h"
#include "DeepSeekV4DSparkCPUProposalGraph.h"
#include "DeepSeekV4DSparkCPUTargetSampler.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "memory/CPUStorageRoot.h"

namespace llaminar2::deepseek4
{
/** @brief Transient original CPU transaction ingress and actual-width receipt. */
struct DSparkCPUTransactionWords
{
    std::int32_t before, evaluated, accepted; ///< Stable graph inputs; none is the live runner frontier.
    std::int32_t step; ///< Running proposal of a recurrent drafter; unused by a block drafter.
    std::uint64_t seed; ///< Original request RNG seed, constant during one request.
};

/** @brief Mutable native control and scratch views used by one prepared CPU program. */
struct DSparkCPUCanonicalOperands
{
    DSparkCPUTransactionWords &transaction;
    DSparkResponsePublication response;
    DSparkTargetInputRows targetInput;
    std::span<const float> logits;     ///< All-position target root, sliced to actual work on invocation.
    const float *confidence;           ///< Authored draft confidence on the exact proposal rows.
    DSparkCPUProposalTable draft;      ///< Actual compact q stride; greedy consumes only its published IDs.
    std::span<std::int32_t> targetIds;
    std::span<float> targetMass, targetScratch;
    std::span<DSparkVerificationRow> comparisons;
};

/** @brief Own native typed control backing and borrow exact arena roots through graph retirement. */
class DSparkCPUCanonicalBinding final
{
public:
    DSparkCPUCanonicalBinding(const DSparkCPUCanonicalBinding &) = delete;
    DSparkCPUCanonicalBinding &operator=(const DSparkCPUCanonicalBinding &) = delete;
    /** @return Stable typed views; this owner and the original arena must outlive the graphs. */
    [[nodiscard]] DSparkCPUCanonicalOperands operands() const noexcept { return views_; }

private:
    friend class DSparkCPUCanonicalStorage;
    /** @brief Adopt already admitted exact native roots and bind their non-owning controller view. */
    DSparkCPUCanonicalBinding(BufferArena &arena, AlignedVector<DSparkCPUTransactionWords> transaction,
        AlignedVector<DSparkVerificationRow> comparisons, int width, int context, int vocab, int proposalSupport);
    AlignedVector<DSparkCPUTransactionWords> transaction_;
    AlignedVector<DSparkVerificationRow> comparisons_;
    const DSparkCPUCanonicalOperands views_;
};

/** @brief Declare a reusable CPU paired activation family before creating any graph or request. */
class DSparkCPUCanonicalStorage final
{
public:
    /**
     * @brief Combine existing exact target, paired context, and prepared draft graph declarations.
     * @param manifest Exact paired-source manifest, including target vocabulary and draft window.
     * @param target Authenticated original target policy.
     * @param device Exact CPU participant.
     * @param contextLimit Original admitted context.
     * @param maxRows Retained exact target rows, including the anchor.
     * @param proposalSupport Physical compact q stride used by the authored stochastic draft law.
     * @param targetSupport Maximum admitted target sampler support; independent of q.
     */
    DSparkCPUCanonicalStorage(const DeepSeekV4DrafterManifest &manifest, const DeepSeekV4Config &target,
        DeviceId device, int contextLimit, int maxRows, int proposalSupport, int targetSupport);

    /** @return Exact additive bytes of arena and typed controller roots, not a live reservation. */
    [[nodiscard]] std::size_t activationBytes() const;
    /** @return Exact unchanged pending/operand declaration consumed by the target family. */
    [[nodiscard]] const DSparkCPUExactTargetStorage &target() const noexcept { return target_; }
    /** @return Allocated draft compact stride; logical greedy support is always one. */
    [[nodiscard]] int proposalSupport() const noexcept { return proposalSupport_; }
    /** @return Maximum admitted target compact support. */
    [[nodiscard]] int targetSupport() const noexcept { return targetSupport_; }
    /** @return Original retained context capacity. */
    [[nodiscard]] int contextLimit() const noexcept { return contextLimit_; }
    /** @return Physical arena declarations, excluding the two typed instance roots. */
    [[nodiscard]] std::span<const GraphArenaStorageEntry> entries() const noexcept { return entries_; }

    /** @brief Register the same disjoint roots used for admission before arena materialization. */
    void registerIn(BufferArena &arena) const;
    /** @brief Authenticate the original arena and materialize the typed CPU control backing on its exact authority. */
    [[nodiscard]] DSparkCPUCanonicalBinding bind(BufferArena &arena, std::shared_ptr<PhysicalMemoryAuthority> memory) const;

private:
    DSparkCPUExactTargetStorage target_;
    DeviceId device_;
    int contextLimit_, maxRows_, vocab_, proposalSupport_, targetSupport_;
    CPUStorageRoot<DSparkCPUTransactionWords> transaction_;
    CPUStorageRoot<DSparkVerificationRow> comparisons_;
    std::vector<GraphArenaStorageEntry> entries_;
};
} // namespace llaminar2::deepseek4
