/**
 * @file DeepSeekV4DSparkWeightPlan.h
 * @brief Translate the authenticated DSpark sidecar directory to the normal weight-planning contract.
 *
 * A draft plan is materialized by a WeightManager bound to the sidecar's
 * loader, never the main loader. Target embedding/LM head are outside the
 * plan because the target already owns their native/prepared backing.
 */
#pragma once

#include "DeepSeekV4DSparkManifest.h"
#include "loaders/GPUVramPreflight.h"
#include "loaders/WeightPlan.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <utility>

namespace llaminar2::deepseek4
{
/**
 * @brief Declare all and only the draft-owned operands of one placed DSpark participant.
 * @param manifest Authenticated pair and original tensor geometry.
 * @param draftModel Distinct context ID used by this sidecar's loader and prepared store.
 * @param device Exact admitted CPU or CUDA participant retaining the complete draft.
 * @return Immutable-source plan to be admitted/materialized by the ordinary weight authority.
 */
WeightPlan makeDSparkWeightPlan(const DeepSeekV4DSparkManifest &manifest, ModelContextId draftModel, DeviceId device);

/** @brief Immutable CPU-side draft BOM inputs; the rank PMA owns all bookings and allocations. */
struct DSparkCPUWeightMemory
{
    std::size_t retainedBytes = 0;    ///< Concurrent final native dense/raw/expert roots of this sidecar.
    std::size_t stagingPeakBytes = 0; ///< Largest one serialized native-source window/scratch transaction.
};

/**
 * @brief Quote this manifest's original explicit CPU draft plan without preparing any weights.
 * @param manifest Same paired operand manifest consumed by weight and graph construction.
 * @param loader Its original sidecar directory/source placement, never the target loader.
 * @param draftModel The sidecar context which will be used to materialize the plan.
 * @param device Exact CPU execution participant.
 * @return AdditionalModelWeights and serialized WeightLoadStaging contributions, excluding borrowed
 *         target vocabulary tables, activation/workspace/graph lifetime, and source-file storage.
 */
[[nodiscard]] DSparkCPUWeightMemory quoteDSparkCPUWeightMemory(
    const DeepSeekV4DSparkManifest &manifest, ModelLoader &loader, ModelContextId draftModel, DeviceId device);

/** @brief One CUDA sidecar's immutable native load contributions, before admission. */
struct DSparkCUDAWeightMemory
{
    std::size_t retainedBytes = 0;    ///< Ordinary pool, explicitly leased raw operands and prepared lookups.
    std::size_t rawWeightBytes = 0;   ///< Raw operands alone, a subset of retainedBytes.
    GPUWeightLoadMemoryGeometry packedStaging;
    std::size_t hostStagingPeakBytes = 0; ///< Peak serialized packed-ring or embedding preparation bytes.
};

/**
 * @brief Quote exact CUDA sidecar storage using the native GPU pool and loader staging policy.
 * @param manifest Same paired operand manifest consumed by weight and graph construction.
 * @param loader Original sidecar directory (file-backed native source; no eager duplicate).
 * @param draftModel Original distinct draft model context.
 * @param device Exact CUDA participant.
 * @return Weight-related addition to the topology PMA BOM, excluding target table borrows and graph storage.
 */
[[nodiscard]] DSparkCUDAWeightMemory quoteDSparkCUDAWeightMemory(
    const DeepSeekV4DSparkManifest &manifest, ModelLoader &loader, ModelContextId draftModel, DeviceId device);

/**
 * @brief Immutable weight-only inputs to the paired physical-memory plan.
 *
 * The original target loader keeps the borrowed draft and its manifest alive;
 * the quote owns no allocation or release ledger. The two staging sides retain
 * their actual resources (distinct device and pinned-host on CUDA).
 */
class DSparkPairedWeightRequirements final
{
public:
    /**
     * @brief Resolve draft weight ownership and exact staging geometry on one participant.
     * @param target Original loader with the authenticated, active pair.
     * @param device Exact device resolving the complete block.
     * @return Immutable original draft loading requirements and native byte quotes.
     */
    [[nodiscard]] static DSparkPairedWeightRequirements declare(ModelLoader &target, DeviceId device);

    /**
     * @brief Contribute paired native weights and one serial setup allowance to the original target plan.
     * @param target Complete pre-admission target BOM, with no draft charges.
     * @param participant Original physical model allocator, including MPI ownership.
     * @param hostStaging Original observed host allocator for the draft reader/upload, identical to participant on CPU.
     * @return Canonical plan builder; callers add other proven concurrent graph/prefix contributions before admission.
     * @details The corresponding setup must retire ordinary staging before preparing the sidecar.
     * Existing target credits and unrelated physical lines retain their identities.
     */
    [[nodiscard]] PhysicalMemoryPlanBuilder extendColdPlan(const PhysicalMemoryPlan &target,
        PhysicalMemoryAllocatorIdentity participant, PhysicalMemoryAllocatorIdentity hostStaging) const;

    /** @return Same original manifest used for the quote and program construction. */
    const DeepSeekV4DSparkManifest &manifest() const noexcept { return manifest_; }
    /** @return Original draft namespace; never the model's target name index. */
    ModelLoader &draftLoader() const noexcept { return draft_; }
    /** @return Frozen source identity and native roles for preparation. */
    const WeightPlan &weightPlan() const noexcept { return weights_; }
    /** @return Concurrent draft-only native roots; exclude borrowed vocabulary tables. */
    std::size_t retainedBytes() const noexcept { return retained_bytes_; }
    /** @return Serialized host upload/CPU-reader peak, not a physical allocation. */
    std::size_t hostStagingBytes() const noexcept { return host_staging_bytes_; }
    /** @return Serialized on-device upload peak; absent for the CPU participant. */
    std::size_t deviceStagingBytes() const noexcept { return device_staging_bytes_; }

private:
    /** @brief Keep the authenticated original loaders and the projections of this one quote. */
    DSparkPairedWeightRequirements(const DeepSeekV4DSparkManifest &manifest, ModelLoader &draft, WeightPlan weights,
        std::size_t retained, std::size_t host_staging, std::size_t device_staging)
        : manifest_(manifest), draft_(draft), weights_(std::move(weights)), retained_bytes_(retained),
          host_staging_bytes_(host_staging), device_staging_bytes_(device_staging) {}

    const DeepSeekV4DSparkManifest &manifest_;
    ModelLoader &draft_;
    WeightPlan weights_;
    std::size_t retained_bytes_, host_staging_bytes_, device_staging_bytes_;
};

/**
 * @brief Resolve one native draft binding without consulting the target or mutable source cache.
 * @param frozen Complete sidecar weight set returned from materialization.
 * @param source Manifest-owned original draft descriptor.
 * @param layer Exact layer ordinal, or -1 for global.
 * @param device Exact graph participant to which the binding belongs.
 * @return Immutable original binding from the sidecar's frozen namespace.
 */
const WeightBinding &requireDSparkDraftWeight(const FrozenModelWeightSet &frozen, const DSparkWeightSource &source,
                                              int layer, DeviceId device);
} // namespace llaminar2::deepseek4
