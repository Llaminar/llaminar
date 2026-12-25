/**
 * @file CUDADeepSeekV4DecodeIngress.h
 * @brief Participant-local fixed-row CUDA compute up to the explicit attention and bank consumers.
 *
 * A typed declaration describes window, HCA or CSA input producers. Every
 * projection is an original prepared row contraction. No CUDA graph or CPU
 * boundary is hidden behind a state/attention output.
 */
#pragma once

#include "collective/PeerPushBank.h"
#include "collective/CohortRouteBroadcast.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Original prepared projection and retained FP32 destination. */
    struct DecodeProjectionOutput
    {
        ::llaminar2::cuda::DecodeProjectionWeights weights;
        float *output;
        int columns;
    };

    /** @brief Original compact-state pair: old carry and its authorized exact writable aliases. */
    struct IngressCompactStateBinding
    {
        CompressorPoolArgs pool;
        float *stateKV;
        float *stateScore;
    };

    /** @brief Original dense projections and, for retained decode, their compact-bank publication. */
    struct DecodeCompressorInputs
    {
        DecodeProjectionOutput kv;
        DecodeProjectionOutput score;
        std::optional<IngressCompactStateBinding> state;
    };

    /** @brief Original CSA-only producers; no attention scores or shortlist are computed in ingress. */
    struct DecodeIndexerInputs
    {
        DecodeCompressorInputs compressor;
        DecodeProjectionOutput weights;
        DecodeProjectionOutput query;
        HeadNormRopeArgs queryFinish;
    };

    /** @brief The preceding FFN publication at the next layer's first HC read.
     * Local shards have a single reduced block. For a mapped cohort the shared
     * sum and the routed broadcast meet here, not in an intermediate tensor.
     * Keep the original FP32 add as a separate rounding point before HC.
     */
    struct IngressFFN
    {
        HCWriteArgs write;
        const float *routed = nullptr;
        PeerPushBinding sum{}; ///< Declared inline sum of write.block, exclusive of both routed forms.
        CohortRouteBroadcast cohort{}; ///< Declared inline rooted publication, exclusive of a precomputed broadcast.
        PeerPushBankBinding bankSum{}; ///< Packed prefill sum of write.block whose peer half waits in the receive bank, exclusive of all others.

        /** @brief Both FP32 sources must still be independent of the in-place trunk. */
        [[nodiscard]] bool validSources() const noexcept
        {
            if (!write.block || write.block == write.trunk) return false;
            if (bankSum.active())
                return !routed && !cohort.present() && !sum.endpoints && write.extent.liveRows && bankSum.peer.endpoints && bankSum.peer.abort;
            if (sum.endpoints)
                return !routed && !cohort.present() && !write.extent.liveRows && write.extent.rows == 1 && sum.abort &&
                    sum.rank >= 0 && sum.rank < sum.layout.participants && std::size_t(write.hidden) <= sum.layout.bank_elements / 2u;
            if (cohort.present())
                return !routed && cohort.valid(write.extent.rows, write.hidden) &&
                    (!cohort.slots || (cohort.slots != write.trunk && cohort.slots != write.block));
            return !routed || (routed != write.block && routed != write.trunk);
        }
#if defined(__CUDACC__)
        __device__ __forceinline__ float column(unsigned i) const
        {
            return routed ? __fadd_rn(write.block[i], routed[i]) : write.block[i];
        }
#endif
    };

    /** @brief Complete fixed decode ingress bindings, including original compact-bank producers. */
    struct DecodeIngressBinding
    {
        DecodeProjectionOutput mixes;
        HCReadArgs read;
        DecodeProjectionOutput queryA;
        HeadNormRopeArgs queryBottleneck;
        DecodeProjectionOutput queryB;
        HeadNormRopeArgs queryFinish;
        DecodeProjectionOutput rawKV;
        HeadNormRopeArgs rawFinish;
        std::optional<DecodeCompressorInputs> compressor;
        std::optional<DecodeIndexerInputs> indexer;
        std::span<std::int8_t> codes;
        std::span<float> scales;
        std::optional<IngressFFN> priorFFN; ///< Original preceding FFN publications.
    };

    /** @brief Cold-prepared complete pre-attention CUDA decode program. */
    class DecodeIngressProgram final
    {
    public:
        /** @brief Resolve original schedules and admit one exact cooperative CUDA grid. */
        [[nodiscard]] static DecodeIngressProgram prepare(DeviceId device, const DecodeIngressBinding &invocation,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve);
        /** @brief Record exactly the admitted compute node on its explicit worker stream. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        /** @return Resident work bound derived from this invocation's actual tasks. */
        [[nodiscard]] unsigned blocks() const noexcept;
    private:
        struct Impl;
        /** @brief Construct only after backend arithmetic and residency admission. */
        explicit DecodeIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
