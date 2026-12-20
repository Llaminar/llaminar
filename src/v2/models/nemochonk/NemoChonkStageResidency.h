/**
 * @file NemoChonkStageResidency.h
 * @brief Graph-build-time residency binder for NemoChonk persistent megakernel stages.
 *
 * NemoChonk compute stages are pure launchers: they may never allocate GPU
 * storage or upload host data (Test__GpuWorkspaceAllocationPolicy). This
 * participant-local owner performs every one-time setup action at graph
 * construction, strictly before capture:
 *  - makes arena activation/state buffers and fallback floating weights
 *    device-resident through the public TransferEngine;
 *  - converts FP16/BF16 control tensors (e.g. hc_*_mix in IQ2_M checkpoints)
 *    to FP32 exactly once and caches them by source identity;
 *  - creates one zeroed 16-word cooperative grid barrier per stage instance;
 *  - resolves routed-expert MatrixDesc tables and their fast-path flags.
 * Stage-owned objects (grid barriers, descriptor tables) are handed to the
 * stage through shared ownership so they retire with the stage; converted
 * controls live as long as this binder (the graph builder's lifetime).
 */
#pragma once

#include "../../backends/DeviceId.h"
#include "../../execution/compute_stages/stages/nemochonk/NemoChonkMegakernelStages.h"

#include <memory>
#include <unordered_map>
#include <vector>

namespace llaminar2
{
    class TensorBase;

    /** @brief One exact participant device's NemoChonk stage residency binder. */
    class NemoChonkStageResidency
    {
    public:
        explicit NemoChonkStageResidency(DeviceId device);

        /** @brief Bind every pointer a GDP stage dereferences. */
        void prepare(NemoChonkGDPMegakernelStage::Params &params);
        /** @brief Bind every pointer an MQA-DSA stage dereferences. */
        void prepare(NemoChonkMQADSAMegakernelStage::Params &params);
        /** @brief Bind every pointer and routed-expert descriptor table an FFN/MoE stage dereferences. */
        void prepare(NemoChonkFFNMoEMegakernelStage::Params &params);
        /** @brief Bind every pointer a Head/MTP stage dereferences. */
        void prepare(NemoChonkHeadMTPMegakernelStage::Params &params);

        [[nodiscard]] DeviceId device() const noexcept { return device_; }

    private:
        TensorBase *resident(TensorBase *tensor);
        TensorBase *fp32Control(TensorBase *tensor);
        void residentMatrix(const NemoChonkMatrixRef &ref, PreparedWeightStore *store);
        void prepareEpilogue(NemoChonkPrevEpilogueParams &epilogue, PreparedWeightStore *store);
        std::shared_ptr<TensorBase> gridBarrier();
        std::shared_ptr<TensorBase> descriptorTable(const std::vector<nemochonk::MatrixDesc> &descriptors);

        DeviceId device_;
        std::unordered_map<const TensorBase *, std::shared_ptr<TensorBase>> fp32_controls_;
    };

} // namespace llaminar2
