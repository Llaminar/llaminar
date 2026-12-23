/**
 * @file ROCmDeepSeekV4NativeAttention.h
 * @brief Prepared shortlist, sparse attention and raw-window program of one ROCm layer.
 *
 * One program serves one retained graph: a counted prefill bucket or the fixed
 * decode row. Live counts and positions are read on the device.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/rocm/ROCmResidentTeam.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <memory>
#include <optional>

namespace llaminar2::deepseek4::rocm
{
    /** @brief Phase owns arithmetic and control geometry, not an inference from storage shape. */
    enum class NativeAttentionPhase : std::uint8_t { CountedPrefill, FixedDecodePosition };

    /** @brief Original attention/state roles; a missing indexer is valid only for W/HCA. */
    struct NativeAttentionBinding
    {
        DeviceRowRange rows;
        SparseAttentionArgs attention;
        RawStoreArgs raw;
        std::optional<IndexerTopKArgs> indexer;
        NativeAttentionPhase phase = NativeAttentionPhase::CountedPrefill;
        ::llaminar2::rocm::ResidentTeamState *team = nullptr; ///< Required with an indexer; ordered by the recording stream.
    };

    /** @brief Prepared graph-only attention chain, with no manufactured storage or launch arguments. */
    class NativeAttentionProgram final
    {
    public:
        /** @brief Authenticate original row aliases, geometry and loaded cooperative residency. */
        [[nodiscard]] static NativeAttentionProgram prepare(DeviceId device, const NativeAttentionBinding &binding,
            std::uint64_t workspaceGeneration);
        /** @brief Record the layer nodes in reader-before-writer order. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        struct Impl;
        /** @brief Retain the immutable native arguments and exact observed program resources. */
        explicit NativeAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
