/**
 * @file ROCmDeepSeekV4ResidentIngress.h
 * @brief One resident launch for everything a DeepSeek-V4 layer does before attention.
 *
 * The program covers the hyper-connection read, the query, key/value,
 * compressor and indexer projections, their head transforms and the
 * publication of completed compressed blocks with their carry. Decode is the
 * exact single-row case of the same arithmetic.
 */
#pragma once

#include "ROCmDeepSeekV4DenseMatrix.h"
#include "backends/DeviceId.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/rocm/ROCmResidentTeam.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace llaminar2::deepseek4::rocm
{
    /** @brief A prepared projection and its FP32 destination, one row of matrix.columns per token. */
    struct IngressProjection
    {
        DenseMatrix matrix;
        float *output = nullptr;
    };

    /** @brief Fresh compressor operands and the compact state they advance. */
    struct IngressCompressor
    {
        IngressProjection kv, score;
        CompressorPoolArgs pool;      ///< Reads the old carry; writes completed blocks.
        float *stateKV = nullptr;     ///< Writable alias of pool.stateKV.
        float *stateScore = nullptr;  ///< Writable alias of pool.stateScore.
    };

    /** @brief Extra producers of a layer with an indexer. */
    struct IngressIndexer
    {
        IngressCompressor compressor;
        IngressProjection weights, query;
        HeadNormRopeArgs queryFinish;
    };

    /** @brief Complete operands of one layer. Every row extent names the same rows. */
    struct ResidentIngressBinding
    {
        RowExtent rows; ///< One exact row, or a retained bucket with a device-owned live count.
        IngressProjection mixes;
        HCReadArgs read;
        IngressProjection queryA, queryB, rawKV;
        HeadNormRopeArgs queryBottleneck, queryFinish, rawFinish;
        std::optional<IngressCompressor> compressor;
        std::optional<IngressIndexer> indexer;
        ::llaminar2::rocm::ResidentTeamState *team = nullptr; ///< Zeroed state, ordered by the recording stream.
    };

    /** @brief Immutable program with its admitted grid. */
    class ResidentIngressProgram final
    {
    public:
        /** @throws std::invalid_argument If an operand, extent or encoding is not representable. */
        [[nodiscard]] static ResidentIngressProgram prepare(DeviceId device, const ResidentIngressBinding &binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Submit the single launch on an exact stream, normally during capture. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        struct Impl;
        explicit ResidentIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::rocm
