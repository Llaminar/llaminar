/**
 * @file MoEOverlayTicketPublishStage.h
 * @brief Captured GPU publication for original heterogeneous MoE tickets.
 *
 * The stage is the final producer in a native GPU graph segment. It publishes
 * the live router records and consumer-needed hidden rows for an admitted
 * hosted program, or the payload of the separately declared native protocol,
 * through one model-lifetime mapped ticket's device alias, then system-release
 * publishes its isolated mapped timeline word. The following explicitly
 * declared manual participant boundary acquires only that word, never the graph
 * terminal. No captured D2H memcpy node participates in the transaction.
 */

#pragma once

#include "../IComputeStage.h"
#include "../StageParamsBase.h"
#include "../../../execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "../../../execution/moe/MoEOverlayActivationPacketABI.h"
#include "../../../execution/moe/MoEOverlaySparseCollective.h"
#include "../../../memory/BufferId.h"

#include <memory>
#include <optional>

namespace llaminar2
{
    class TensorBase;
    class IEarlyPacketPublication;
    class IMoEKernel;

    /** @brief Graph-capturable publisher for the original mapped ticket. */
    class MoEOverlayTicketPublishStage final : public IComputeStage, public ICUDANativeArrivalCaptureStage
    {
    public:
        /** @brief Capture-bound roster, scratch and original request-acquired epoch. */
        struct RetainedHostedDispatch
        {
            MoEOverlayRoutePlacementDeviceBinding placement;
            std::shared_ptr<const MoEOverlayHostedDispatchArena> arena;
        };

        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            TensorBase *hidden = nullptr;
            TensorBase *routing_indices = nullptr;
            TensorBase *routing_weights = nullptr;
            std::optional<BufferId> hidden_buffer_id;
            std::optional<BufferId> routing_indices_buffer_id;
            std::optional<BufferId> routing_weights_buffer_id;
            const int32_t *active_row_count_device = nullptr;
            int layer_idx = -1;
            int bucket_rows = 0;
            int top_k = 0;
            int d_model = 0;
            std::shared_ptr<MoEOverlayDispatchTicketStorage> ticket_storage;
            std::optional<RetainedHostedDispatch> retained_hosted_dispatch;
        };

        static_assert(StageParamsRequired<Params>);

        /** @brief Admit the immutable original geometry and selected publisher. */
        explicit MoEOverlayTicketPublishStage(Params params);
        /** @brief Destroy the prepared publisher before releasing its packet bindings. */
        ~MoEOverlayTicketPublishStage() override;
        /** @copydoc ICUDANativeArrivalCaptureStage::cudaLiveArrivalSites */
        [[nodiscard]] std::size_t cudaLiveArrivalSites() const noexcept override;
        /** @brief Seal exact hosted producer ownership, scratch and placement in capture identity. */
        [[nodiscard]] std::uint64_t graphCaptureVariantSignature() const override;

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override
        {
            return ComputeStageType::MOE_OVERLAY_TICKET_PUBLISH;
        }
        std::string name() const override
        {
            return "moe_overlay_ticket_publish";
        }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        bool supportsPaddedPrefillRealLengthContract() const override
        {
            return params_.active_row_count_device != nullptr;
        }
        std::string graphCaptureReadinessDebugString() const override;
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return supportsGraphCaptureAfterLaunchPreparation()
                       ? GraphLaunchPreparationPolicy::CaptureAndReplay
                       : GraphLaunchPreparationPolicy::None;
        }
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        StageDumpInfo buildDumpInfoImpl() const override;

        const Params &params() const noexcept { return params_; }

        /**
         * @brief Borrow the original CUDA hosted publication for a participant-local resident owner.
         * @pre Cold preparation armed the same mapped ticket for the exact capture stream.
         * @return Immutable complete dispatch image; no work is submitted and no live values are read.
         */
        [[nodiscard]] MoEOverlayHostedDispatchPackLaunch boundNativeHostedDispatch() const;

        /** @brief Bind the original GPU router export before native capture. */
        void bindEarlyRoutePublication(std::shared_ptr<IEarlyPacketPublication> publication, const int32_t* live_rows);

    private:
        /** @brief Resolve fixed device views only; preparation retains their lifetime through capture. */
        [[nodiscard]] MoEOverlayDispatchTicketStorage::CapturedDevicePayload capturedPayload() const;

        /** @brief Record the original ticket against the currently selected native frontier. */
        bool executePacket(IDeviceContext *ctx);
        /**
         * @brief Validate immutable geometry and pinned-ticket identity only.
         *
         * Cold prefill preflight runs before BufferArena has published device
         * addresses. It may certify this static contract, but capture readiness
         * still requires @ref hasFixedTicketContract and therefore every exact
         * device pointer.
         */
        bool hasStaticTicketContract() const noexcept;

        /** @brief Validate the complete capture-ready ticket and device bindings. */
        bool hasFixedTicketContract() const noexcept;

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
        std::shared_ptr<IEarlyPacketPublication> early_route_publication_;
    };

} // namespace llaminar2
