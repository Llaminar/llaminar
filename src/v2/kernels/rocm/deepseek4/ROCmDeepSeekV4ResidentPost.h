/**
 * @file ROCmDeepSeekV4ResidentPost.h
 * @brief One resident launch for everything a DeepSeek-V4 layer does after attention.
 *
 * The program covers the attention output projections, both hyper-connection
 * writes, the feed-forward read, scored or hashed routing, all routed experts
 * and the shared expert. Every expert is resident on the device; there is no
 * ticket, shard or collective role. Decode is the exact single-row case of the
 * same arithmetic.
 */
#pragma once

#include "ROCmDeepSeekV4DenseMatrix.h"
#include "backends/DeviceId.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/rocm/ROCmResidentTeam.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace llaminar2 { struct DeviceMoELayerRuntime; }

namespace llaminar2::deepseek4::rocm
{
    /** @brief Router weights, selection policy and the published route planes. */
    struct ResidentRouter
    {
        DenseMatrix gate;                         ///< [experts, hidden].
        int topK = 0;
        const float *selectionBias = nullptr;
        const std::int32_t *hashTable = nullptr;  ///< [vocabulary, topK] for hashed layers.
        int hashVocabulary = 0;
        const std::int32_t *tokenIDs = nullptr;
        const float *imageBias = nullptr;
        int imageBase = 0, imageCount = 0;
        float routeScale = 1.0f;
        std::span<float> logits;                  ///< rows x experts scratch.
        float *ids = nullptr, *weights = nullptr; ///< rows x topK arena planes.
    };

    /** @brief Quantised routed experts, read from the active bank of the device runtime. */
    struct ResidentExperts
    {
        const DeviceMoELayerRuntime *runtime = nullptr;
        int count = 0, intermediate = 0;
        std::uint8_t codebook = 0;       ///< Prepared codebook shared by all experts of the layer.
        std::uint8_t policyCodebook = 0; ///< Source codebook that fixes the order of partial sums.
        float operandLimit = 0.0f;
        std::span<std::int8_t> hiddenCodes, activationCodes; ///< rows x hidden, routes x intermediate.
        std::span<float> hiddenScales, activationScales;     ///< One per 32 codes.
        std::span<float> down;                ///< routes x hidden weighted contributions.
        std::span<std::uint32_t> routes;      ///< count x rows route lists, counted rows only.
        std::span<std::uint32_t> directory;   ///< 1 + count + routes words, counted rows only.
        NativeEmbeddingIQTables tables;
    };

    /** @brief The always-active expert with dense weights. */
    struct ResidentSharedExpert
    {
        DenseMatrix gate, up, down;
        float operandLimit = 0.0f;
        float *gateRows = nullptr, *upRows = nullptr; ///< rows x intermediate FP32 scratch.
        float *output = nullptr;                      ///< rows x hidden.
    };

    /** @brief Complete operands of one layer. Every row extent names the same rows. */
    struct ResidentPostBinding
    {
        RowExtent rows; ///< One exact row, or a retained bucket with a device-owned live count.
        GroupedProjectionArgs lowRank; ///< Input order is [groups, row capacity, groupWidth], as the attention program stores it.
        DenseMatrix output;
        float *projection = nullptr;
        HCWriteArgs attentionWrite;
        DenseMatrix mix;
        HCReadArgs read;
        ResidentRouter router;
        ResidentExperts experts;
        std::optional<ResidentSharedExpert> shared;
        float *routed = nullptr, *combined = nullptr;
        HCWriteArgs terminal;
        ::llaminar2::rocm::ResidentTeamState *team = nullptr; ///< Zeroed state, ordered by the recording stream.
    };

    /** @brief Immutable program with its admitted grid. */
    class ResidentPostProgram final
    {
    public:
        /** @throws std::invalid_argument If an operand, extent or encoding is not representable. */
        [[nodiscard]] static ResidentPostProgram prepare(DeviceId device, const ResidentPostBinding &binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Submit the single launch on an exact stream, normally during capture. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        struct Impl;
        explicit ResidentPostProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::rocm
