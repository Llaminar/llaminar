/**
 * @file DeepSeekV4DSparkPreparedSidecar.h
 * @brief Original-source cold preparation for one admitted DSpark sidecar.
 *
 * The target and draft have distinct immutable weight identities but a single
 * rank PMA. Staging is serial: the ordinary loader has already completed and
 * retired its workspace before the draft can start. Native target tables are
 * borrowed later by the graph; this owner never prepares another copy.
 */
#pragma once

#include "DeepSeekV4DSparkWeightPlan.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "loaders/ModelContext.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/WeightManager.h"

#include <array>
#include <string_view>
#include <vector>

namespace llaminar2 { class PreparedGPUContextUsePermit; }

namespace llaminar2::deepseek4
{
/** @brief Keep the complete draft freeze and its original loader/manager alive through graph retirement. */
class DeepSeekV4DSparkPreparedSidecar final
{
public:
    DeepSeekV4DSparkPreparedSidecar(const DeepSeekV4DSparkPreparedSidecar &) = delete;
    DeepSeekV4DSparkPreparedSidecar &operator=(const DeepSeekV4DSparkPreparedSidecar &) = delete;
    DeepSeekV4DSparkPreparedSidecar(DeepSeekV4DSparkPreparedSidecar &&) noexcept = default;
    // Replacing a live owner member-by-member could retire the loader before its borrowers.
    DeepSeekV4DSparkPreparedSidecar &operator=(DeepSeekV4DSparkPreparedSidecar &&) = delete;

    /**
     * @brief Materialize the already admitted active pair after ordinary staging retirement.
     * @param target Original target and sealed draft loader lifetime.
     * @param quote Cold requirements used in this same rank's capacity admission.
     * @param device Exact graph participant.
     * @param memory Sole PMA installed on the original target manager.
     * @return Sole draft manager/weights owner, never a new participant or allocator.
     * @throws std::invalid_argument For foreign source or CPU participant ownership.
     * @throws std::logic_error Unless ordinary preparation on the same PMA has completed.
     */
    [[nodiscard]] static DeepSeekV4DSparkPreparedSidecar materializeCPU(std::shared_ptr<ModelContext> target,
        const DSparkPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory);

    /**
     * @brief Prepare the original active CUDA sidecar after authenticated target upload-ring retirement.
     * @param target Source and prepared vocabulary-owner lifetime supplied by the ordinary factory.
     * @param quote Exact draft-only declaration already admitted in the rank's PMA.
     * @param original Borrow of the original source-bound CUDA worker and that same PMA.
     * @return Immutable complete draft operands, without replacing target weights or creating a second context.
     */
    [[nodiscard]] static DeepSeekV4DSparkPreparedSidecar materializeCUDA(std::shared_ptr<ModelContext> target,
        const DSparkPairedWeightRequirements &quote, const PreparedGPUContextUsePermit &original);

    /**
     * @brief Borrow an original sidecar global operand for this owner's lifetime.
     * @param role Manifested draft role; target vocabulary roles are rejected.
     * @return Immutable binding from this owner's exact device and namespace.
     */
    const WeightBinding &global(DSparkGlobalWeight role) const
    {
        return resolve(target_->concreteLoader().dsparkManifest()->global(role), -1);
    }

    /**
     * @brief Borrow an original sidecar layer operand for this owner's lifetime.
     * @param layer Exact manifested draft stage ordinal.
     * @param role Role within that stage.
     * @return Immutable binding from this owner's exact device and namespace.
     */
    const WeightBinding &stage(std::size_t layer, DSparkStageWeight role) const
    {
        const auto &source = target_->concreteLoader().dsparkManifest()->stage(layer, role);
        return resolve(source, static_cast<int>(layer));
    }

    /**
     * @brief Borrow a prepared global GEMM from this owner, never from an external prepared ref.
     * @param role Manifested global draft projection role.
     * @return Original prepared kernel, valid only while this owner lives.
     * @throws std::invalid_argument For a role that does not own a prepared GEMM.
     */
    ITensorGemm &globalGemm(DSparkGlobalWeight role) const
    {
        const auto &binding = global(role);
        auto *kernel = binding.prepared ? manager_->preparedWeightStore()->gemmKernel(*binding.prepared) : nullptr;
        if (!kernel)
            throw std::invalid_argument("DeepSeek-V4 DSpark: draft role has no original prepared GEMM");
        return *kernel;
    }

    /**
     * @brief Borrow the original prepared per-layer matrix from the sidecar's own store.
     * @param layer Exact manifested draft stage ordinal.
     * @param role Source-authenticated matrix role; non-GEMM roles reject.
     */
    ITensorGemm &stageGemm(std::size_t layer, DSparkStageWeight role) const
    {
        const auto &binding = stage(layer, role);
        auto *kernel = binding.prepared ? manager_->preparedWeightStore()->gemmKernel(*binding.prepared) : nullptr;
        if (!kernel)
            throw std::invalid_argument("DeepSeek-V4 DSpark: draft layer role has no original prepared GEMM");
        return *kernel;
    }

    /**
     * @brief Inspect one cold original CUDA expert directory, in Gate/Up/Down order.
     * @param layer Exact manifested draft stage ordinal.
     * @return Immutable descriptor image borrowing weights retained by this sidecar.
     * @throws std::invalid_argument If the original complete native MXFP4 triplets are unavailable.
     */
    [[nodiscard]] std::array<std::vector<DeviceNativeQuantisedMatrixDesc>, 3>
    inspectCUDAExpertDirectory(std::size_t layer) const;

    /** @return The original authenticated sidecar geometry borrowed by its local graph. */
    const DeepSeekV4DSparkManifest &manifest() const noexcept { return *target_->concreteLoader().dsparkManifest(); }
    /** @return Exact admitted participant; never supplied a second time by a graph caller. */
    DeviceId device() const noexcept { return device_; }

private:
    /** @brief Join the one original source/manager lifecycle with its selected backend preparation. */
    [[nodiscard]] static DeepSeekV4DSparkPreparedSidecar materialize(std::shared_ptr<ModelContext> target,
        const DSparkPairedWeightRequirements &quote, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> memory,
        const PreparedGPUContextUsePermit *cuda);
    /** @brief Publish only scoped native draft operands that do not have a packed provider. */
    void publishCUDARawOperands(const DSparkPairedWeightRequirements &quote, const PreparedGPUContextUsePermit &original);
    friend class DSparkCPUCommittedContextGraph;
    friend class DSparkCUDACommittedContext;
    friend class DSparkCUDADraftIngress;
    friend class DSparkCUDABlockAttention;
    friend class DSparkCUDAQKVWave;
    friend class DSparkCUDADraftPost;
    friend class DSparkCUDADraftGraph;
    friend class DSparkCUDAMarkovStage;
    friend class DSparkCPUDraftAttentionGraph;
    friend class DSparkCPUDraftFFNGraph;
    friend class DSparkCPUProposalGraph;
    /** @brief Resolve only this owner's declared source and exact execution device. */
    const WeightBinding &resolve(const DSparkWeightSource &source, int layer) const
    {
        if (source.file != DSparkFile::Draft)
            throw std::invalid_argument("DeepSeek-V4 DSpark: a target role is not a prepared draft operand");
        const auto &name = source.tensor.name;
        std::string_view lookup = name;
        if (layer >= 0)
        {
            const auto prefix = "blk." + std::to_string(layer) + ".";
            if (!lookup.starts_with(prefix))
                throw std::invalid_argument("DeepSeek-V4 DSpark: wrong draft layer source scope");
            lookup.remove_prefix(prefix.size());
        }
        const auto *binding = frozen_.optionalLayerForDevice(layer, std::string(lookup), device_);
        if (!binding || !binding->immutable || binding->identity.canonical_name != name || !binding->tensor)
            throw std::invalid_argument("DeepSeek-V4 DSpark: missing exact native binding " + name);
        return *binding;
    }

    /** @brief Declare lifetime ordering: frozen leases, manager, then original loader retire. */
    DeepSeekV4DSparkPreparedSidecar(std::shared_ptr<ModelContext> target, std::shared_ptr<PreparedWeightStore> targetStore,
        std::unique_ptr<WeightManager> manager, FrozenModelWeightSet frozen, DeviceId device)
        : target_(std::move(target)), target_store_(std::move(targetStore)), manager_(std::move(manager)),
          frozen_(std::move(frozen)), device_(device) {}

    std::shared_ptr<const ModelContext> target_;
    std::shared_ptr<PreparedWeightStore> target_store_; ///< Exact original vocabulary projection store.
    std::unique_ptr<WeightManager> manager_;
    FrozenModelWeightSet frozen_;
    DeviceId device_;
};
} // namespace llaminar2::deepseek4
