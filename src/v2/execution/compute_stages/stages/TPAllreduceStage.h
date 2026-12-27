/**
 * @file TPAllreduceStage.h
 * @brief All-reduce stage for tensor parallelism (LOCAL and GLOBAL)
 *
 * Performs all-reduce across devices within a TP context, supporting both:
 * - LOCAL TP: Intra-rank device all-reduce (NCCL/RCCL/HOST)
 * - GLOBAL TP: Cross-rank MPI all-reduce (UPI/MPI backends)
 *
 * This stage uses ITPContext to abstract over both LOCAL and GLOBAL contexts,
 * enabling unified stage creation regardless of TP scope.
 *
 * This stage is used after row-parallel GEMM operations (e.g., Wo projection,
 * FFN down projection) to sum partial results across TP devices.
 *
 * @author David Sanftenberg
 * @date February 2026
 */

#pragma once

#include "../IComputeStage.h"
#include "../StageParamsBase.h"
#include "../../../collective/ILocalTPContext.h"
#include "../../../collective/ITPContext.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../../memory/BufferId.h"
#include "../../moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
    class DeviceWorkspaceManager;
    class IMoEKernel;
    class MappedHostTransferRegion;
    class MoEOverlayNodeLocalRouteExchange;
    struct WorkspaceRequirements;

    /**
     * @brief Arithmetic authority used to publish one tensor-parallel sum.
     *
     * NativeCollective delegates both transport and floating-point reduction
     * to the configured collective backend. CanonicalRankOrder uses the native
     * backend only to allgather immutable participant banks, then folds those
     * banks on device from rank zero upward. The latter is required whenever a
     * grouped MTP row must be byte-identical to an independently decoded row.
     */
    enum class TPAllreduceArithmeticPolicy
    {
        NativeCollective,
        CanonicalRankOrder
    };

    /** @return Stable diagnostic name for @p policy. */
    const char *toString(TPAllreduceArithmeticPolicy policy) noexcept;

    /**
     * @brief Native rooted LocalTP collective selected declaratively by a graph.
     */
    enum class TPLocalRootedCollectiveOperation
    {
        ReduceSum,
        Broadcast
    };

    /** @return Stable diagnostic name for @p operation. */
    const char *toString(TPLocalRootedCollectiveOperation operation) noexcept;

    /**
     * @brief Exact tensor ownership role of one rooted-collective participant.
     *
     * A rooted collective is not uniformly in-place on every participant.
     * Reduce contributors and the broadcast root only consume their local
     * tensor, while the reduce root and broadcast receivers produce bytes.
     * Keeping this distinction typed prevents the graph executor from
     * requiring nonexistent receiver input or publishing imaginary writes.
     */
    enum class TPLocalRootedCollectiveTensorRole
    {
        ReduceRootInOut,
        ReduceContributorInput,
        BroadcastRootInput,
        BroadcastReceiverOutput
    };

    /** @return Stable diagnostic name for @p role. */
    const char *toString(TPLocalRootedCollectiveTensorRole role) noexcept;

    /**
     * @brief Workspace-backed control sideband attached to a TP allreduce.
     *
     * The graph builder names persistent device workspace buffers here. At
     * execution/capture time TPAllreduceStage resolves them to raw device
     * pointers and passes the compact sideband to LocalTP. This keeps rebalance
     * metadata on the graph stream without baking allocator addresses into graph
     * construction.
     */
    struct TPAllreduceSidebandWorkspaceBinding
    {
        LocalTPCollectiveSidebandKind kind = LocalTPCollectiveSidebandKind::AllreduceSum;
        std::string send_buffer_name;
        std::string recv_buffer_name;
        size_t element_count = 0;
        CollectiveDataType dtype = CollectiveDataType::INT32;
        int root_device_index = 0;
        std::string name;
    };

    /**
     * @brief Parameters for TPAllreduceStage
     */
    struct TPAllreduceParams
    {
        STAGE_PARAMS_COMMON_FIELDS;

        ITPContext *tp_ctx = nullptr;             ///< TP context (LOCAL or GLOBAL, required)
        TensorBase *tensor = nullptr;             ///< Tensor to all-reduce (in-place)
        size_t count = 0;                         ///< Elements to reduce (0 = use tensor->numel())
        std::string stage_name;                   ///< Stage identifier for registered tensor lookup (optional)
        std::string precision;                    ///< Allreduce precision override ("fp32", "fp16", "bf16", "" = use global default)
        TPAllreduceArithmeticPolicy arithmetic_policy =
            TPAllreduceArithmeticPolicy::NativeCollective; ///< Floating-point reduction authority.
        std::optional<BufferId> tensor_buffer_id; ///< Arena BufferId for the in-place tensor (enables contract-based coherence)
        int sideband_device_index = -1;           ///< LocalTP participant index for optional sidebands.
        std::vector<LocalTPCollectiveSidebandBuffer> sidebands; ///< Optional same-stream control sidebands.
        std::vector<TPAllreduceSidebandWorkspaceBinding> sideband_workspace_bindings; ///< Workspace-resolved sidebands.
        std::optional<NativeCollectiveRows> live_rows; ///< Device-owned prefix; count retains the admitted bank stride.
        std::optional<NativeAllreduceRequestRows> request_rows; ///< Independent prefixes in fixed request-major banks.
    };

    /**
     * @brief All-reduce stage for tensor parallelism
     *
     * Performs in-place sum reduction across all devices in the TP context.
     * The actual backend (NCCL/RCCL/HOST for LOCAL, UPI/MPI for GLOBAL)
     * is determined by the tp_ctx implementation.
     *
     * Thread safety: Execute must be called from appropriate device context.
     */
    class TPAllreduceStage : public IComputeStage, public IWorkspaceConsumer
    {
    public:
        using Params = TPAllreduceParams;
        static_assert(StageParamsRequired<Params>, "Params must have device_id and mpi_ctx");

        /**
         * @brief Construct with parameters
         * @param params Stage parameters
         */
        explicit TPAllreduceStage(Params params);

        ~TPAllreduceStage() override = default;

        // =====================================================================
        // IComputeStage Interface
        // =====================================================================

        /**
         * @brief Execute the all-reduce operation
         *
         * Reduces tensor values across all TP devices using sum reduction.
         * The operation is in-place: input tensor is modified with result.
         *
         * @param ctx Device context for execution
         * @return true on success, false on error
         */
        bool execute(IDeviceContext *ctx) override;

        /**
         * @brief Submit this native reduction on an authenticated graph fork.
         * @param input Exact input and auxiliary stream acquired by TransferEngine.
         * @return Native enqueue success; the paired join still owns publication.
         * @throws std::invalid_argument For sidebands, invalid arithmetic/extent or a foreign frontier.
         *
         * Used by the typed overlap builder, not an alternate arithmetic path.
         * It shares ordinary execution's transport precision, rank-order fold,
         * admitted workspace and BOM reporting. The join publishes only after
         * both transport and arithmetic finish on the acquired stream.
         */
        bool enqueueAcquiredInput(const AcquiredDeviceTransferInput &input) const;

        /** @return Immutable declaration for lossless graph-edge lowering. */
        const Params &params() const noexcept { return params_; }
        /**
         * @brief Leave the transport of this sum to the two adjacent resident kernels.
         *
         * The stage keeps its place in the graph, its ordering and its bill of materials, and launches nothing.
         * The caller must bind the same communicator endpoint into the producer and the only consumer.
         * @param rows Rows of the sum. Each travels in an inline channel of its own (PeerPushBinding::channel()).
         * @return False when the sum is not that many small fixed FP32 rows on a native peer-push communicator.
         */
        bool declareInlineTransport(std::size_t rows = 1);
        /** @return Whether the adjacent kernels transport this sum. */
        bool transportsInline() const noexcept { return inline_transport_; }
        /**
         * @brief Let the two adjacent megakernels carry a packed BF16 sum of two participants (PeerPushBank).
         * The stage remains the declaration of the sum and its order, and launches nothing.
         * @return False when the sum keeps its own launch: other precision, more participants or no direct peer push.
         */
        bool declareInlineBank();
        /** @return Whether the producer stores into the peer's bank and the consumer adds both partial results. */
        bool transportsInlineBank() const noexcept { return inline_bank_; }
        /** @brief Seal the physical packed row image independently of the FP32 allocation. */
        std::uint64_t graphCaptureVariantSignature() const override;

        /**
         * @brief Get stage type
         * @return ComputeStageType::ALLREDUCE
         */
        ComputeStageType type() const override { return ComputeStageType::ALLREDUCE; }

        /**
         * @brief Get stage name
         * @return "TPAllreduce"
         */
        std::string name() const override { return "TPAllreduce"; }

        /**
         * @brief Check if stage requires all-reduce
         * @return true
         */
        bool requiresAllreduce() const override { return true; }

        /** @brief Small CPU ShmemSpin allreduces run on master inside a retained decode team. */
        CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
        {
            const size_t effective_count =
                (params_.count > 0) ? params_.count : (params_.tensor ? params_.tensor->numel() : 0u);
            if (!params_.device_id.is_gpu() && params_.tp_ctx && !params_.tp_ctx->isLocal() &&
                effective_count > 0 && effective_count < 64u * 1024u &&
                params_.sidebands.empty() && params_.sideband_workspace_bindings.empty() &&
                !params_.request_rows && !params_.live_rows &&
                params_.arithmetic_policy == TPAllreduceArithmeticPolicy::NativeCollective)
            {
                return CPURetainedTeamMode::MasterSingle;
            }
            return CPURetainedTeamMode::None;
        }

        /** @brief Cache raw host FP32 pointer once on master before entering a retained CPU team. */
        void prepareForRetainedTeam(IDeviceContext *ctx) override
        {
            (void)ctx;
            cached_cpu_allreduce_data_ = nullptr;
            cached_cpu_allreduce_count_ = 0;
            if (cpuRetainedTeamMode() == CPURetainedTeamMode::MasterSingle &&
                params_.tensor && params_.tensor->native_type() == TensorType::FP32 &&
                params_.tp_ctx && params_.tp_ctx->degree() > 1)
            {
                const size_t cnt = (params_.count > 0) ? params_.count : params_.tensor->numel();
                if (cnt > 0 && cnt <= params_.tensor->numel())
                {
                    cached_cpu_allreduce_data_ = params_.tensor->mutable_data();
                    cached_cpu_allreduce_count_ = cnt;
                }
            }
        }

        /**
         * @brief TP allreduce sidebands reuse buffers declared by producer stages.
         */
        /**
         * @brief Declare the actual canonical rank bank before a native domain exists.
         * @param elements Exact FP32 live-bank capacity per participant.
         * @param participants Original complete native cohort width.
         * @return Same named requirement consumed by this stage, or empty for invalid geometry.
         * @note This contributes storage metadata only; it admits no communicator or execution.
         */
        static WorkspaceRequirements canonicalRankWorkspaceRequirements(
            size_t elements,size_t participants);

        WorkspaceRequirements getWorkspaceRequirements(
            int m, int n = 0, int k = 0) const override;
        void bindWorkspace(DeviceWorkspaceManager *workspace) override;
        void unbindWorkspace() override;
        bool hasWorkspace() const override { return bound_workspace_ != nullptr; }
        DeviceWorkspaceManager *getWorkspace() const override { return bound_workspace_; }

        /**
         * @brief Check if stage supports a backend type
         * @param backend Backend to check
         * @return true for all backends (TP context handles routing internally)
         */
        bool supportsBackend(ComputeBackendType backend) const override;

        /**
         * @brief Get buffer requirements for this stage
         * @return Buffer requirements (single in-place buffer)
         */
        StageBufferRequirements getBufferRequirements() const override;

        /**
         * @brief Get dump info for debugging
         * @return StageDumpInfo with tensor info
         */
        StageDumpInfo buildDumpInfoImpl() const override;

        /**
         * @brief Declarative buffer contract for arena-based coherence
         * @return Contract with single inout binding, or empty if no buffer_id set
         */
        StageBufferContract bufferContract() const override;

        /**
         * @brief Get coherence policy
         *
         * OUTPUT: The allreduce operates in-place on GPU buffers that are
         * already on-device (cohered by the preceding GEMM stage), so we
         * skip INPUT coherence. But we MUST mark outputs dirty so that
         * snapshot callbacks and subsequent host reads trigger a D2H copy
         * to get the post-allreduce data (not stale pre-allreduce data).
         *
         * @return CoherencePolicy::OUTPUT
         */
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }

        // =====================================================================
        // Accessors
        // =====================================================================

        /**
         * @brief Get the TP context (LOCAL or GLOBAL)
         * @return Pointer to ITPContext
         */
        ITPContext *getTPContext() const { return params_.tp_ctx; }

        /**
         * @brief Get the tensor being reduced
         * @return Pointer to TensorBase
         */
        TensorBase *getTensor() const { return params_.tensor; }

        /**
         * @brief Return the explicit collective element count.
         * @return Number of tensor elements passed to the collective, or zero
         *         when the full tensor size is selected at execution time.
         */
        [[nodiscard]] size_t getCount() const { return params_.count; }

        /**
         * @brief Return the graph-bound collective precision policy.
         * @return Empty string for the global policy, otherwise the explicit
         *         precision name supplied by the graph builder.
         */
        [[nodiscard]] const std::string &getPrecision() const
        {
            return params_.precision;
        }

        /** @return Graph-bound floating-point reduction authority. */
        [[nodiscard]] TPAllreduceArithmeticPolicy getArithmeticPolicy() const
            noexcept
        {
            return params_.arithmetic_policy;
        }

        /**
         * @brief Return the arena identity of the in-place tensor.
         * @return Optional BufferId used by declarative coherence handling.
         */
        [[nodiscard]] std::optional<BufferId> getTensorBufferId() const
        {
            return params_.tensor_buffer_id;
        }

        /**
         * @brief Return immutable workspace-backed sideband declarations.
         *
         * Graph-lowering tests and topology diagnostics use this view to prove
         * that a producer was attached to the intended physical collective.
         * The returned declarations contain stable workspace names rather than
         * bound device pointers, so inspecting them cannot observe or mutate a
         * live graph transaction.
         *
         * @return Graph-owned sideband declarations in launch order.
         */
        [[nodiscard]] const std::vector<TPAllreduceSidebandWorkspaceBinding> &
        sidebandWorkspaceBindings() const noexcept
        {
            return params_.sideband_workspace_bindings;
        }

        /**
         * @brief Update parameters (for stage reuse)
         * @param params New parameters
         */
        void setParams(const Params &params);

    private:
        /**
         * @brief Execute the native-allgather plus fixed-rank device fold.
         *
         * @param local_tp Homogeneous LocalTP authority owning the collective.
         * @param effective_count FP32 values contributed by each participant.
         * @param stage_stream Exact graph stream for transport and reduction.
         * @param sidebands Optional control collectives ordered after allgather.
         * @return true after all operations were enqueued successfully.
         */
        bool executeCanonicalRankOrder(
            ILocalTPContext *local_tp,
            size_t effective_count,
            void *stage_stream,
            const std::vector<LocalTPCollectiveSidebandBuffer> &sidebands) const;

        Params params_;
        DeviceWorkspaceManager *bound_workspace_ = nullptr;
        float *cached_cpu_allreduce_data_ = nullptr;
        size_t cached_cpu_allreduce_count_ = 0;
        bool inline_bank_ = false; ///< As inline_transport_, for the bulk form.
        bool inline_transport_ = false; ///< Set once while the graph is lowered, before any capture.
    };

    /**
     * @brief Graph-capturable rooted collective with participant-specific ownership.
     *
     * This stage exists for protocols whose result is needed on one fixed root
     * before a compact publication. `ReduceSum` reduces the complete tensor to
     * that root; `Broadcast` publishes the root tensor to every participant.
     * The declarative contract distinguishes existing root/contributor inputs
     * from receiver outputs that the executor prepares before capture. Both
     * operations are issued directly on the executor-selected explicit stream.
     * There is no host rendezvous, transport emulation, hot-path allocation, or
     * synchronization path.
     */
    class TPLocalRootedCollectiveStage final
        : public IComputeStage,
          public IWorkspaceConsumer
    {
    public:
        /** @brief Immutable graph-bound operation parameters. */
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            ILocalTPContext *tp_ctx = nullptr;
            TensorBase *tensor = nullptr;
            size_t count = 0;
            CollectiveDataType dtype = CollectiveDataType::FLOAT32;
            TPLocalRootedCollectiveOperation operation =
                TPLocalRootedCollectiveOperation::ReduceSum;
            int root_device_index = 0;
            int participant_device_index = -1;
            std::string stage_name;
            /**
             * @brief Optional transport precision override for GPU FP32 rooted broadcasts.
             *
             * Empty string resolves Llaminar's canonical global collective precision policy
             * (`AllreducePrecisionPolicy.h`, defaulting to `"fp16"`). Explicit `"fp32"`
             * selects lossless 0-ULP FP32 transport. Ignored for non-FP32 (e.g. INT32)
             * and ReduceSum operations.
             */
            std::string precision;
            std::optional<BufferId> tensor_buffer_id;
            /**
             * @brief Explicit no-P2P dense publication authority.
             *
             * Non-null is valid only for `Broadcast`. The graph builder sets
             * this after topology selection proves the native homogeneous
             * collective has no peer path. Native NCCL/RCCL remains mandatory
             * whenever this owner is absent.
             */
            std::shared_ptr<MoEOverlayNodeLocalRouteExchange>
                mapped_dense_publication_exchange;
            /**
             * @brief Explicit direct-P2P overlapped broadcast authority.
             *
             * When non-null on a CUDA `Broadcast` stage, this stage MUST be
             * lowered symmetrically across root (`CUDAMappedOverlayReturnFoldGateStage`
             * Phase-3 overlapped P2P TX) and non-root peers
             * (`CUDAMappedOverlayPeerReceiveCombinedStage`). Leaving an un-lowered
             * stage with this field set is a fatal capture/execution error.
             */
            std::shared_ptr<MoEOverlayNodeLocalRouteExchange>
                direct_p2p_overlapped_exchange;
            /**
             * @brief Persistent-workspace metadata collectives ordered after
             *        the rooted activation collective on the same stream.
             *
             * Rebalance metadata used to ride beside the routed activation
             * allreduce. Keeping these declarations on the replacement stage
             * preserves one symmetric collective order on every participant
             * without retaining a dummy activation allreduce.
             */
            std::vector<TPAllreduceSidebandWorkspaceBinding>
                sideband_workspace_bindings;
        };

        explicit TPLocalRootedCollectiveStage(Params params);

        /** @brief Release the endpoint-local kernel facade after graph teardown. */
        ~TPLocalRootedCollectiveStage() override;

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override
        {
            return ComputeStageType::ROOTED_COLLECTIVE;
        }
        std::string name() const override
        {
            return "tp_local_rooted_collective";
        }
        bool requiresAllreduce() const override { return true; }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority() const noexcept override
        {
            return ((params_.direct_p2p_overlapped_exchange != nullptr ||
                     params_.mapped_dense_publication_exchange != nullptr) &&
                    device().is_gpu())
                       ? CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer
                       : CollectiveGraphCaptureAuthority::RuntimeBackend;
        }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        StageDumpInfo buildDumpInfoImpl() const override;
        WorkspaceRequirements getWorkspaceRequirements(
            int m,
            int n = 0,
            int k = 0) const override;
        void bindWorkspace(DeviceWorkspaceManager *workspace) override;
        void unbindWorkspace() override;
        bool hasWorkspace() const override
        {
            return bound_workspace_ != nullptr;
        }
        DeviceWorkspaceManager *getWorkspace() const override
        {
            return bound_workspace_;
        }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::OUTPUT;
        }
        /**
         * @brief Return this participant's exact read/write ownership role.
         * @return Role derived solely from the graph-bound operation, root,
         *         and participant indices.
         */
        [[nodiscard]] TPLocalRootedCollectiveTensorRole tensorRole() const
            noexcept;
        /** @return Immutable operation parameters for graph regressions. */
        [[nodiscard]] const Params &params() const { return params_; }
        /** @return Whether GPU FP32 rooted broadcast narrows to RN FP16 per AllreducePrecisionPolicy.h. */
        [[nodiscard]] bool usesFP16BroadcastTransport() const noexcept
        {
            return broadcastUsesFP16Transport();
        }

    private:
        [[nodiscard]] bool broadcastUsesFP16Transport() const noexcept;
        void recordBillOfMaterials() const;

        Params params_;
        DeviceWorkspaceManager *bound_workspace_ = nullptr;

        /**
         * @brief Prebound device descriptors for same-stream control collectives.
         *
         * Workspace names are resolved once while the graph is bound. Keeping
         * the resulting descriptors here makes execute() allocation-free and
         * guarantees that capture observes stable device addresses. The vector
         * reserves its complete capacity during stage construction and is only
         * populated outside graph capture by bindWorkspace().
         */
        std::vector<LocalTPCollectiveSidebandBuffer> bound_sidebands_;

        /** Capture-stable endpoint aliases for mapped dense publication. */
        MoENodeLocalDensePublicationDeviceBinding
            mapped_dense_publication_binding_{};

        /** Registration lifetime retained by every embedded copy node. */
        std::shared_ptr<const MappedHostTransferRegion>
            mapped_dense_publication_region_;

        /** Byte offset of the one shared dense FP32 payload bank. */
        std::size_t mapped_dense_publication_payload_offset_ = 0u;

        /** Backend facade that owns only explicit-stream progress kernels. */
        std::unique_ptr<IMoEKernel> mapped_dense_publication_kernel_;
    };

} // namespace llaminar2
