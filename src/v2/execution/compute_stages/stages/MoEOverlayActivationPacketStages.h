/**
 * @file MoEOverlayActivationPacketStages.h
 * @brief Typed graph stages for node-local ExpertOverlay activation packets.
 *
 * These stages are the declarative bridge between model graphs and the
 * backend-neutral activation packet ABI. Topology planning resolves an exact
 * mapped lane and participant role during setup; each stage records its packet
 * kernel and adjacent mapped-timeline edge into one complete endpoint graph on
 * the exact non-null stream. No stage chooses a backend, rank, tier,
 * continuation owner, or participant count.
 *
 * The four operations remain separate types so their read/write authority and
 * lifecycle cannot be confused: continuation dispatch pack, follower dispatch
 * consume, follower return pack, and continuation return consume. Their mapped
 * pointers are model-lifetime graph identity and must outlive every retained
 * parent transaction that imports these stages. Original native slots add a
 * captured stage-zero handoff and post-payload retirement, with their fixed
 * roster and family geometry included in each stage's capture identity.
 */

#pragma once

#include "../IComputeStage.h"
#include "../StageParamsBase.h"
#include "../../../execution/moe/MoEOverlayNodeLocalRankBatchTransport.h"
#include "../../../memory/BufferId.h"

#ifdef HAVE_CUDA
#include "kernels/cuda/moe/CUDAMoEOverlayActivationPacketKernels.h"
#endif

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{
    class IEarlyPacketPublication;
    class IBackend;
    class IMoEKernel;
    class TensorBase;
    class PhysicalMemoryAuthority;
    class PhysicalMemoryAllocationLease;
    class DeviceTransferBuffer;
    class PreparedGPUContextUsePermit;
    class GPUCaptureDependencyRoster;
    class MoEOverlayActivationBatchStorage;

    /**
     * @brief Pack one planner-targeted sparse dispatch packet on continuation.
     *
     * The router-owned indices, route weights, and hidden rows are the same
     * typed arena tensors consumed by the ordinary local MoE path. Both
     * placement-bank target arrays remain stable raw device allocations in the
     * model runtime table. The request ticket selects one bank on device, so
     * migration cannot expose a host-side owner decision or require a second
     * route representation.
     */
    class MoEOverlayActivationDispatchPackStage final : public IComputeStage
    {
    public:
        /** @brief Immutable capture geometry and source bindings. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;
            MoEOverlayMappedActivationDeviceLane lane;
            TensorBase *hidden = nullptr;
            TensorBase *routing_indices = nullptr;
            TensorBase *routing_weights = nullptr;
            /** Ticket, banks, and geometry resolved from one runtime table. */
            MoEOverlayRoutePlacementDeviceBinding placement{};
            /** Fixed original CPU cohort/member geometry, empty for whole-owner lanes. */
            MoEOverlayJointRouteTarget joint_route_target{};
            const std::int32_t *active_row_count_device = nullptr;
            std::optional<BufferId> hidden_buffer_id;
            std::optional<BufferId> routing_indices_buffer_id;
            std::optional<BufferId> routing_weights_buffer_id;
            std::int32_t physical_rows = 0;
            std::uint32_t stage_ordinal = 0u;
            std::int32_t model_layer_index = -1;
        };

        static_assert(StageParamsRequired<Params>);

        /** @brief Construct one independently owned packet-kernel launch site. */
        explicit MoEOverlayActivationDispatchPackStage(Params params);
        ~MoEOverlayActivationDispatchPackStage() override;

        /** @return Immutable lane, layer, and graph-family capture identity. */
        [[nodiscard]] const Params &getParams() const noexcept { return params_; }

        /** @brief Bind the original GPU router export before native capture. */
        void bindEarlyRoutePublication(std::shared_ptr<IEarlyPacketPublication> publication, const int32_t* live_rows);

        /** @return Immutable original-slot, lane, role and retained-row capture identity. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /** @brief Enqueue deterministic row-major route compaction. */
        bool execute(IDeviceContext *ctx) override;
        /** @return MOE_OVERLAY_ACTIVATION_DISPATCH_PACK. */
        ComputeStageType type() const override;
        /** @return Native participant-local endpoint capture, never runtime CCL readiness. */
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
        }
        /** @return Stable diagnostic operation name. */
        std::string name() const override;
        /** @return Whether CUDA/ROCm supplies the packet kernel. */
        bool supportsBackend(ComputeBackendType backend) const override;
        /** @return Whether every final device address is capture-ready. */
        bool isGraphCapturable() const override;
        /** @return Whether arena prebinding can complete capture readiness. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        /** @return Whether immutable packet geometry admits cold prefill capture. */
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        /** @return Whether device-owned live rows make padded capture exact. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        /** @return Whether padding is excluded by the device live-row scalar. */
        bool supportsPaddedPrefillRealLengthContract() const override;
        /** @brief Bind and validate the exact future capture stream. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        /** @return CaptureOnly; no mutable per-replay host metadata exists. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        /** @return Typed arena reads for hidden/routing producers. */
        StageBufferContract bufferContract() const override;
        /** @return Stable tensor geometry used by workspace planning. */
        StageBufferRequirements getBufferRequirements() const override;
        /** @return Complete capture-readiness diagnostic. */
        std::string graphCaptureReadinessDebugString() const override;

    protected:
        /** @return Diagnostic description of tensor inputs and immutable geometry. */
        StageDumpInfo buildDumpInfoImpl() const override;

    private:
        /**
         * @brief Record the original packet against the selected native frontier.
         * @param ctx Original participant execution context.
         * @return Whether the full original dispatch was recorded.
         */
        bool executePacket(IDeviceContext *ctx);
        /** @return Whether topology and shape are valid before device allocation. */
        bool hasStaticContract() const noexcept;
        /** @return Whether every captured device pointer is final. */
        bool hasFixedContract() const noexcept;

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
        /** Setup proof that the exact capture stream joined grant creation. */
        bool grant_initialization_joined_ = false;
        std::shared_ptr<IEarlyPacketPublication> early_route_publication_;
    };

    /**
     * @brief Own one layer's immutable continuation-to-follower lane transaction.
     *
     * Decode uses a fused direct-mapped kernel and therefore needs no auxiliary
     * resources. Wider prefill/verifier rows fork every outbound lane from one
     * exact continuation stream and keep dispatch publication on context-owned
     * auxiliary streams. Stage zero joins only the lane-local admission writes
     * before allowing the main graph to advance: a reusable return signal from
     * the preceding transaction must not bypass acquisition of the new grant.
     * Payload writes and later stages remain asynchronous. The consumer acquires each mapped
     * return timeline directly on its own graph stream. The mapped timeline is
     * therefore the sole return-completion authority across both complete and
     * heterogeneously segmented graphs; no backend event crosses a native
     * executable lifetime. Streams are topology-bounded and shared by lane
     * ordinal.
     *
     * This object is the only mutable ordering authority shared by the fork and
     * join stages. It stores no host mirror of packet progress and performs no
     * inference-time allocation, polling, or synchronization.
     */
    class MoEOverlayActivationLaneBatchState final
    {
    public:
        /**
         * @brief Freeze canonical lane order and graph geometry.
         *
         * @throws std::invalid_argument when lanes disagree on device, shape,
         *         stage identity, or target participant uniqueness.
         */
        MoEOverlayActivationLaneBatchState(
            DeviceId device,
            std::vector<MoEOverlayMappedActivationDeviceLane> lanes,
            std::int32_t physical_rows,
            std::uint32_t stage_ordinal,
            std::int32_t model_layer_index,
            std::shared_ptr<PhysicalMemoryAuthority> physical_memory_authority);

        /** @brief Release graph borrows; actual internal events and streams remain context-owned. */
        ~MoEOverlayActivationLaneBatchState();

        MoEOverlayActivationLaneBatchState(
            const MoEOverlayActivationLaneBatchState &) = delete;
        MoEOverlayActivationLaneBatchState &operator=(
            const MoEOverlayActivationLaneBatchState &) = delete;

        /** @return Same original ledger used by the production source and shared resource declaration. */
        const std::shared_ptr<PhysicalMemoryAuthority>& memory()const noexcept{return physical_memory_authority_;}
        /** @return Original source/context permit retained through all captured stage users. */
        const PreparedGPUContextUsePermit& originalContext()const;
        /** @return Prepared context-owned internal events, never external publication receipts. */
        const std::shared_ptr<GPUCaptureDependencyRoster>& captureDependencies()const noexcept{return capture_dependencies_;}

        /** @return Exact planner-selected continuation device. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }
        /** @return Canonical participant order used for dispatch and FP32 fold. */
        [[nodiscard]] const std::vector<MoEOverlayMappedActivationDeviceLane> &
        lanes() const noexcept
        {
            return lanes_;
        }
        /** @return Fixed captured row capacity for this graph family. */
        [[nodiscard]] std::int32_t physicalRows() const noexcept
        {
            return physical_rows_;
        }
        /** @return Ordinal authenticated by the mapped activation epoch. */
        [[nodiscard]] std::uint32_t stageOrdinal() const noexcept
        {
            return stage_ordinal_;
        }
        /** @return Declarative model-layer identity. */
        [[nodiscard]] std::int32_t modelLayerIndex() const noexcept
        {
            return model_layer_index_;
        }
        /** @return Shared hidden width of every lane. */
        [[nodiscard]] std::int32_t dModel() const noexcept;
        /** @return Shared top-k route width of every lane. */
        [[nodiscard]] std::int32_t topK() const noexcept;
        /** @return Whether this geometry uses forked side-stream transactions. */
        [[nodiscard]] bool usesAsynchronousLanes() const noexcept;

        /**
         * @brief Create persistent events and resolve bounded auxiliary streams.
         *
         * This setup-only operation is idempotent for the frozen identity and
         * must run before native capture begins.
         */
        bool materializePersistentResources();
        /** @return Whether every required stream/event is bound to this identity. */
        [[nodiscard]] bool persistentResourcesReady() const noexcept;
        /** @brief Release layer-owned events without destroying shared streams. */
        void release();

        /** @return Main-to-lane fork event, or nullptr for fused one-row decode. */
        [[nodiscard]] void *producerReadyEvent() const noexcept
        {
            return producer_ready_event_;
        }
        /** @return Context-owned auxiliary stream for canonical lane @p index. */
        [[nodiscard]] void *laneStream(std::size_t index) const;
        /**
         * @brief Publish stage-zero grant acquisition on the exact lane stream.
         * @param index Canonical lane whose metadata kernel was just submitted.
         * @return Success; later stages need no new epoch-admission edge.
         *
         * Called before bulk dispatch copies so their latency remains overlapped.
         */
        bool publishEpochAdmission(std::size_t index);
        /**
         * @brief Join all stage-zero grants before the main graph can advance.
         * @param stream Exact originating graph stream, never null/default.
         * @return Success; no host wait or cross-executable event is introduced.
         *
         * Fork and join are recorded within the same dispatch stage/capture.
         * Later stages already inherit this generation and monotonic bank visits.
         */
        bool joinEpochAdmissions(void *stream);
        /** @return Number of distinct shared physical dispatch publications. */
        [[nodiscard]] std::size_t sharedDispatchPayloadGroupCount() const noexcept
        {
            return shared_dispatch_payload_groups_.size();
        }
        /** @return Whether lane @p index consumes a shared physical payload. */
        [[nodiscard]] bool laneUsesSharedDispatchPayload(
            std::size_t index) const;
        /**
         * @return Whether lane @p index owns the one D2H publication for its
         *         mapped rank-pair group.
         */
        [[nodiscard]] bool lanePublishesSharedDispatchPayload(
            std::size_t index) const;
        /** @return Number of participant lanes sharing lane @p index's payload. */
        [[nodiscard]] std::size_t sharedDispatchPayloadLaneCount(
            std::size_t index) const;
        /**
         * @return Layer-owned copy-completion event shared by lane @p index's
         *         publication group.
         */
        [[nodiscard]] void *sharedDispatchPayloadReadyEvent(
            std::size_t index) const;

    private:
        /** @brief One physical activation publication and all CSR consumers. */
        struct SharedDispatchPayloadGroup
        {
            /** Registered mapping identity; different channels never alias. */
            const MappedHostTransferRegion *mapped_region = nullptr;
            /** Fixed destination offset within @ref mapped_region. */
            std::size_t destination_offset = 0u;
            /** First canonical lane that enqueues the physical D2H copy. */
            std::size_t publisher_lane_index = 0u;
            /** Number of lane-local timeline publications covered by the copy. */
            std::size_t lane_count = 0u;
            /** Producer-stream copy completion consumed by other lane streams. */
            void *ready_event = nullptr;
        };

        std::shared_ptr<PhysicalMemoryAuthority> physical_memory_authority_;
        std::unique_ptr<PreparedGPUContextUsePermit> original_context_;
        std::shared_ptr<GPUCaptureDependencyRoster> capture_dependencies_;
        DeviceId device_ = DeviceId::invalid();
        std::vector<MoEOverlayMappedActivationDeviceLane> lanes_;
        std::int32_t physical_rows_ = 0;
        std::uint32_t stage_ordinal_ = 0u;
        std::int32_t model_layer_index_ = -1;
        IBackend *event_backend_ = nullptr;
        int event_device_ordinal_ = -1;
        void *producer_ready_event_ = nullptr;
        std::vector<void *> lane_streams_;
        /** Stage-zero-only native fork/join events; no remote completion state. */
        std::vector<void *> admission_ready_events_;
        /** Per-lane group index, or -1 for a direct compact packet. */
        std::vector<std::int32_t> lane_shared_dispatch_payload_groups_;
        /** Unique groups in first-canonical-lane order. */
        std::vector<SharedDispatchPayloadGroup>
            shared_dispatch_payload_groups_;
    };

    /**
     * @brief Fork a topology-sized remote-lane transaction from continuation.
     *
     * Exact one-row direct mappings retain the single-grid decode fast path.
     * Wider rows publish the physical activation matrix once per rank-pair,
     * then compact lane metadata and publication proceed independently on
     * persistent lane streams. Only stage-zero admission is joined here;
     * no copy or remote-compute completion is joined on the public stream,
     * allowing continuation-local experts to overlap the complete remote
     * transaction. Return acquisition belongs exclusively to the later
     * consumer so a backend event never crosses a native executable boundary.
     */
    class MoEOverlayActivationDispatchPackBatchStage final
        : public IComputeStage
    {
    public:
        /** @brief Immutable shared sources and canonical target-lane order. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;
            std::shared_ptr<MoEOverlayActivationLaneBatchState> transaction;
            TensorBase *hidden = nullptr;
            TensorBase *routing_indices = nullptr;
            TensorBase *routing_weights = nullptr;
            MoEOverlayRoutePlacementDeviceBinding placement{};
            /** Fixed cohort/member geometry in the transaction's exact canonical lane order. */
            std::vector<MoEOverlayJointRouteTarget> joint_route_targets;
            const std::int32_t *active_row_count_device = nullptr;
            std::optional<BufferId> hidden_buffer_id;
            std::optional<BufferId> routing_indices_buffer_id;
            std::optional<BufferId> routing_weights_buffer_id;
        };

        static_assert(StageParamsRequired<Params>);

        /** @brief Retain one canonical lane batch for setup-time preparation. */
        explicit MoEOverlayActivationDispatchPackBatchStage(Params params);
        ~MoEOverlayActivationDispatchPackBatchStage() override;

        /** @return Immutable topology and tensor bindings used by this batch. */
        [[nodiscard]] const Params &getParams() const noexcept { return params_; }

        /** @brief Bind the original GPU router export before native capture. */
        void bindEarlyRoutePublication(std::shared_ptr<IEarlyPacketPublication> publication, const int32_t* live_rows);

        /** @return Immutable original-slot, lane, role and retained-row capture identity. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /** @brief Enqueue fused decode or a non-blocking side-stream fork. */
        bool execute(IDeviceContext *ctx) override;
        /** @return MOE_OVERLAY_ACTIVATION_DISPATCH_PACK. */
        ComputeStageType type() const override;
        /** @return Native participant-local endpoint capture, never runtime CCL readiness. */
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
        }
        /** @return Stage-owned mapped activation dispatch packet authority. */
        StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
        {
            return StageOwnedActivationPacketRole::Dispatch;
        }
        /** @return Stable batch-stage diagnostic name. */
        std::string name() const override;
        /** @return Whether CUDA/ROCm provides the batch kernel. */
        bool supportsBackend(ComputeBackendType backend) const override;
        /** @return Whether tensor addresses and device descriptors are fixed. */
        bool isGraphCapturable() const override;
        /** @return Whether setup can prepare immutable descriptor storage. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        /** @return Whether the frozen geometry is statically valid. */
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        /** @return Whether the device live-row scalar makes padding exact. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        /** @return Whether inactive padded rows are excluded on device. */
        bool supportsPaddedPrefillRealLengthContract() const override;
        /** @brief Prepare decode descriptors or persistent fork/join resources. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        /** @return CaptureOnly when the static contract is complete. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        /** @return Arena inputs shared by every lane. */
        StageBufferContract bufferContract() const override;
        /** @return Shared input geometry for workspace planning. */
        StageBufferRequirements getBufferRequirements() const override;
        /** @return Complete topology and descriptor readiness diagnostic. */
        std::string graphCaptureReadinessDebugString() const override;

    protected:
        /** @return Diagnostic view of shared tensors and batch identity. */
        StageDumpInfo buildDumpInfoImpl() const override;

    private:
        /**
         * @brief Record the original packet batch against the selected native frontier.
         * @param ctx Original participant execution context.
         * @return Whether the full original dispatch batch was recorded.
         */
        bool executePacket(IDeviceContext *ctx);
        /** @return Whether lane topology and source tensor geometry are valid. */
        bool hasStaticContract() const noexcept;
        /** @return Whether every persistent device address is capture-ready. */
        bool hasFixedContract() const noexcept;
        /** @brief Materialize the persistent device descriptor array once. */
        bool prepareDescriptors(void *stream);

        /** @brief Materialize original rank-pair target descriptors before capture. */
        bool prepareSharedRowGroups(void* stream);
        bool shared_row_groups_prepared_ =
            false; ///< Cold proof for the immutable original lane roster.

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
        /** Graph-transaction-owned immutable launch descriptors. */
        std::shared_ptr<MoEOverlayActivationBatchStorage>
            descriptor_storage_;
        /** Setup proof covering every main or persistent lane stream. */
        bool grant_initialization_joined_ = false;
        std::shared_ptr<IEarlyPacketPublication> early_route_publication_;
    };

    /**
     * @brief Expand one shared sparse dispatch packet into follower tensors.
     *
     * Unused rows and route slots are cleared by the backend kernel. The
     * device-local live-row scalar is published in the same stream before the
     * following real expert stage consumes it.
     */
    class MoEOverlayActivationDispatchConsumeStage final : public IComputeStage
    {
    public:
        /** @brief Immutable lane and fixed-capacity follower destinations. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;
            MoEOverlayMappedActivationDeviceLane lane;
            /** Follower-local device ticket and durable placement banks. */
            MoEOverlayRoutePlacementDeviceBinding placement{};
            TensorBase *hidden = nullptr;
            TensorBase *routing_indices = nullptr;
            TensorBase *routing_weights = nullptr;
            std::int32_t *active_row_count_device = nullptr;
            BufferId hidden_buffer_id = BufferId::NORMALIZED;
            BufferId routing_indices_buffer_id = BufferId::MOE_EXPERT_INDICES;
            BufferId routing_weights_buffer_id = BufferId::MOE_EXPERT_WEIGHTS;
            std::int32_t physical_rows = 0;
            std::uint32_t stage_ordinal = 0u;
            std::int32_t model_layer_index = -1;
        };

        static_assert(StageParamsRequired<Params>);

        /** @brief Construct one independently owned packet-kernel launch site. */
        explicit MoEOverlayActivationDispatchConsumeStage(Params params);
        ~MoEOverlayActivationDispatchConsumeStage() override;

        /** @return Immutable lane, layer, and graph-family capture identity. */
        [[nodiscard]] const Params &getParams() const noexcept { return params_; }

        /** @return Immutable original-slot, lane, role and retained-row capture identity. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /** @brief Enqueue descriptor validation and fixed-capacity expansion. */
        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override;
        /** @return Native participant-local endpoint capture, never runtime CCL readiness. */
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
        }
        std::string name() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        /** @return Whether immutable packet geometry admits cold prefill capture. */
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        /** @return Whether descriptor-owned live rows make padded capture exact. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        /** @return true because the dispatch descriptor owns the live prefix. */
        bool supportsPaddedPrefillRealLengthContract() const override;
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        StageBufferContract bufferContract() const override;
        StageBufferRequirements getBufferRequirements() const override;
        std::string graphCaptureReadinessDebugString() const override;

    protected:
        StageDumpInfo buildDumpInfoImpl() const override;

    private:
        bool hasStaticContract() const noexcept;
        bool hasFixedContract() const noexcept;

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
        /** Setup proof that the exact capture stream joined grant creation. */
        bool grant_initialization_joined_ = false;
    };

    /** @brief Pack follower-local route contributions into shared canonical slots. */
    class MoEOverlayActivationReturnPackStage final : public IComputeStage
    {
    public:
        /** @brief Immutable lane and fixed-capacity local output binding. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;
            MoEOverlayMappedActivationDeviceLane lane;
            /** Compact follower route bank indexed by packet-local route slot. */
            TensorBase *local_canonical_route_contributions = nullptr;
            BufferId local_canonical_route_contributions_buffer_id =
                BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
            std::int32_t physical_rows = 0;
            std::uint32_t stage_ordinal = 0u;
            std::int32_t model_layer_index = -1;
        };

        static_assert(StageParamsRequired<Params>);

        explicit MoEOverlayActivationReturnPackStage(Params params);
        ~MoEOverlayActivationReturnPackStage() override;

        /** @return Immutable lane, layer, and graph-family capture identity. */
        [[nodiscard]] const Params &getParams() const noexcept { return params_; }

        /** @return Immutable original-slot, lane, role and retained-row capture identity. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /** @brief Enqueue compact return publication in dispatch row order. */
        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override;
        /** @return Native participant-local endpoint capture, never runtime CCL readiness. */
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
        }
        std::string name() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        /** @return Whether immutable packet geometry admits cold prefill capture. */
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        /** @return Whether descriptor-owned live rows make padded capture exact. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        /** @return true because only dispatch-live rows enter the return lane. */
        bool supportsPaddedPrefillRealLengthContract() const override;
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        StageBufferContract bufferContract() const override;
        StageBufferRequirements getBufferRequirements() const override;
        std::string graphCaptureReadinessDebugString() const override;

    protected:
        StageDumpInfo buildDumpInfoImpl() const override;

    private:
        bool hasStaticContract() const noexcept;
        bool hasFixedContract() const noexcept;

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
    };

    /** @brief Materialize one returned lane in continuation canonical slots. */
    class MoEOverlayActivationReturnConsumeStage final : public IComputeStage
    {
    public:
        /** @brief Immutable lane and continuation accumulation binding. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;
            MoEOverlayMappedActivationDeviceLane lane;
            TensorBase *canonical_route_contributions = nullptr;
            BufferId canonical_route_contributions_buffer_id =
                BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
            std::int32_t physical_rows = 0;
            std::uint32_t stage_ordinal = 0u;
            std::int32_t model_layer_index = -1;
        };

        static_assert(StageParamsRequired<Params>);

        explicit MoEOverlayActivationReturnConsumeStage(Params params);
        ~MoEOverlayActivationReturnConsumeStage() override;

        /** @return Immutable lane, layer, and graph-family capture identity. */
        [[nodiscard]] const Params &getParams() const noexcept { return params_; }

        /** @return Immutable original-slot, lane, role and retained-row capture identity. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /** @brief Enqueue descriptor validation and deterministic FP32 fold. */
        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override;
        /** @return Native participant-local endpoint capture, never runtime CCL readiness. */
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
        }
        std::string name() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        /** @return Whether immutable packet geometry admits cold prefill capture. */
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        /** @return Whether descriptor-owned live rows make padded capture exact. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        /** @return true because only returned live-row identities are folded. */
        bool supportsPaddedPrefillRealLengthContract() const override;
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        StageBufferContract bufferContract() const override;
        StageBufferRequirements getBufferRequirements() const override;
        std::string graphCaptureReadinessDebugString() const override;

    protected:
        StageDumpInfo buildDumpInfoImpl() const override;

    private:
        bool hasStaticContract() const noexcept;
        bool hasFixedContract() const noexcept;

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
    };

    /**
     * @brief Join independent lane returns and materialize canonical slots.
     *
     * Exact one-row decode retains the topology-sized gather kernel. Wider-row
     * transactions acquire every lane's immutable mapped return timeline on
     * the exact consumer stream, validate/index all lanes in one
     * topology-parallel kernel, then fold them in planner order with one writer
     * per output element. The peer's return publication is transitively after
     * dispatch DMA and remote compute, so this one authority orders the whole
     * transaction without a cross-executable backend event. Completion timing
     * therefore cannot perturb FP32 arithmetic.
     */
    class MoEOverlayActivationReturnConsumeBatchStage final
        : public IComputeStage
    {
    public:
        /** @brief Immutable canonical lanes and continuation accumulator. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;
            std::shared_ptr<MoEOverlayActivationLaneBatchState> transaction;
            TensorBase *canonical_route_contributions = nullptr;
            BufferId canonical_route_contributions_buffer_id =
                BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS;
        };

        static_assert(StageParamsRequired<Params>);

        /** @brief Retain one canonical return batch for setup preparation. */
        explicit MoEOverlayActivationReturnConsumeBatchStage(Params params);
        ~MoEOverlayActivationReturnConsumeBatchStage() override;

        /** @return Immutable canonical lane order and accumulator binding. */
        [[nodiscard]] const Params &getParams() const noexcept { return params_; }

        /** @return Immutable original-slot, lane, role and retained-row capture identity. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /** @brief Enqueue parallel gather and deterministic fold. */
        bool execute(IDeviceContext *ctx) override;
        /** @return MOE_OVERLAY_ACTIVATION_RETURN_CONSUME. */
        ComputeStageType type() const override;
        /** @return Native participant-local endpoint capture, never runtime CCL readiness. */
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
        }
        /** @return Stage-owned mapped activation return packet authority. */
        StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
        {
            return StageOwnedActivationPacketRole::Return;
        }
        /** @return Stable batch-stage diagnostic name. */
        std::string name() const override;
        /** @return Whether CUDA/ROCm provides both kernels. */
        bool supportsBackend(ComputeBackendType backend) const override;
        /** @return Whether descriptors and scratch addresses are fixed. */
        bool isGraphCapturable() const override;
        /** @return Whether setup can prepare persistent batch storage. */
        bool supportsGraphCaptureAfterLaunchPreparation() const override;
        /** @return Whether the frozen geometry is statically valid. */
        bool supportsLazyPrefillGraphCapturePreflight() const override;
        /** @return Whether returned live-row metadata makes padding exact. */
        bool supportsPaddedPrefillGraphCapturePreflight() const override;
        /** @return Whether only descriptor-live rows enter the canonical fold. */
        bool supportsPaddedPrefillRealLengthContract() const override;
        /** @brief Allocate descriptors and gather scratch before capture. */
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
        /** @return CaptureOnly when the static contract is complete. */
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override;
        /** @return In/out continuation accumulator contract. */
        StageBufferContract bufferContract() const override;
        /** @return Accumulator geometry for workspace planning. */
        StageBufferRequirements getBufferRequirements() const override;
        /** @return Complete topology and storage readiness diagnostic. */
        std::string graphCaptureReadinessDebugString() const override;

    protected:
        /** @return Diagnostic view of accumulator and lane count. */
        StageDumpInfo buildDumpInfoImpl() const override;

    private:
        /** @return Whether lane topology and one-row output geometry are valid. */
        bool hasStaticContract() const noexcept;
        /** @return Whether every persistent device address is capture-ready. */
        bool hasFixedContract() const noexcept;
        /** @brief Materialize descriptors and topology-sized scratch once. */
        bool prepareStorage(void *stream);

        Params params_;
        std::unique_ptr<IMoEKernel> moe_kernel_;
        /** Persistent planner-ordered launch descriptors for either batch geometry. */
        std::shared_ptr<MoEOverlayActivationBatchStorage>
            descriptor_storage_;
        /** One device word per lane, published only after authentication. */
        std::shared_ptr<MoEOverlayActivationBatchStorage> lane_valid_;
    };

    /**
     * @brief The follower lanes of one captured graph whose resident grids carry the packets themselves.
     * @details Every layer's grid embeds the ends of its own stage, see bind(). Around all of them lie two small launches: begin() waits for
     * the scheduler's admission of this transaction and takes the grants, and end() retires lanes that the device schedules itself.
     */
    class MoEOverlayActivationGridLanes final
    {
    public:
        /** @throws std::invalid_argument for lanes of another device or a shape that they cannot carry. */
        MoEOverlayActivationGridLanes(DeviceId device, std::vector<MoEOverlayMappedActivationDeviceLane> lanes,
                                      MoEOverlayRoutePlacementDeviceBinding placement, std::int32_t physical_rows, std::int32_t first_model_layer,
                                      std::shared_ptr<PhysicalMemoryAuthority> memory);
        ~MoEOverlayActivationGridLanes();
        MoEOverlayActivationGridLanes(const MoEOverlayActivationGridLanes &) = delete;
        MoEOverlayActivationGridLanes &operator=(const MoEOverlayActivationGridLanes &) = delete;

        /** @return Both ends of one stage of one lane. Nothing is launched and no live value is read. */
        [[nodiscard]] static MoEOverlayActivationGridLane bind(const MoEOverlayMappedActivationDeviceLane &lane,
            const MoEOverlayRoutePlacementDeviceBinding &placement, std::int32_t physical_rows, std::uint32_t stage_ordinal, std::int32_t model_layer_index);
        /** @return Identity of a lane for the capture of a graph that embeds it. */
        [[nodiscard]] static std::uint64_t captureIdentity(const MoEOverlayMappedActivationDeviceLane &lane);

        /** @return Device bytes that one graph with @p lanes lanes uploads; zero in a build without CUDA. */
        [[nodiscard]] static std::size_t imageBytes(std::size_t lanes) noexcept;
        /** @brief Upload the admission images once, outside capture. */
        bool prepare(void *stream);
        /** @brief Record the launch in front of the first grid. */
        bool begin(void *stream) const;
        /** @brief Record the launch behind the last grid; none when the host schedules every lane. */
        bool end(void *stream, std::uint32_t last_stage) const;
        /** @return Whether end() records anything. */
        [[nodiscard]] bool deviceScheduled() const noexcept;

    private:
        DeviceId device_;
        std::vector<MoEOverlayMappedActivationDeviceLane> lanes_;
        MoEOverlayRoutePlacementDeviceBinding placement_;
        std::int32_t physical_rows_, first_model_layer_;
        std::shared_ptr<PhysicalMemoryAuthority> memory_;
        std::unique_ptr<PhysicalMemoryAllocationLease> lease_;
        std::shared_ptr<DeviceTransferBuffer> images_;
        std::unique_ptr<IMoEKernel> kernel_;
    };
} // namespace llaminar2
