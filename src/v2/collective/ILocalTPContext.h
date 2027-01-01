/**
 * @file ILocalTPContext.h
 * @brief Interface for LOCAL tensor parallelism operations
 *
 * LOCAL TP = multiple devices within a single MPI rank, decoupled from MPI world_size.
 * This enables tensor parallelism across GPUs owned by one rank, using high-bandwidth
 * backends like NCCL, RCCL, or HOST instead of cross-node MPI.
 * Shared ITPContext operations are explicit overrides: local-only geometry must
 * not accidentally create a second virtual dispatch contract during native builds.
 *
 * Key concepts:
 * - LOCAL TP degree can be different from MPI world_size
 * - Supports proportional work distribution via weights (e.g., NVIDIA 73%, AMD 27%)
 * - Backend selection based on device types (NCCL for CUDA-only, HOST for mixed)
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "collective/RankOrderedNativeResources.h"

#include "LocalTPCaptureSourceDefinition.h"
#include "NativeLocalTPContextBorrow.h"
#include "../backends/GlobalDeviceAddress.h"
#include "../config/OrchestrationConfig.h"
#include "../tensors/ITensor.h"
#include "collective/NativeCollectiveBytes.h"
#include "ICollectiveBackend.h"
#include "ITPContext.h"
#include "NativeAllreduceRequestRows.h"
#include <memory>
#include <exception>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace llaminar2
{

    // Forward declarations
    class TensorBase;
    class PhysicalMemoryAuthority;
    class AcquiredDeviceTransferInput;
    class DeviceCountedAllGather;

    /**
     * @brief Operation semantics for compact LocalTP control sidebands.
     *
     * These are intentionally explicit instead of reusing an activation
     * allreduce's type by convention. Rebalance histograms are additive and may
     * use AllreduceSum. Command metadata is not additive and must use Allgather
     * or Broadcast.
     */
    enum class LocalTPCollectiveSidebandKind
    {
        AllreduceSum,
        Allgather,
        Broadcast
    };

    inline const char *toString(LocalTPCollectiveSidebandKind kind)
    {
        switch (kind)
        {
        case LocalTPCollectiveSidebandKind::AllreduceSum:
            return "AllreduceSum";
        case LocalTPCollectiveSidebandKind::Allgather:
            return "Allgather";
        case LocalTPCollectiveSidebandKind::Broadcast:
            return "Broadcast";
        }
        return "Unknown";
    }

    /**
     * @brief One compact control sideband attached to a LocalTP collective stage.
     *
     * The buffers live on the participant identified by device_index in
     * collectiveSidebandOnStream(). For AllreduceSum, recv_buffer is the mutable
     * reduction buffer; send_buffer may be null for in-place reduction or point
     * at a distinct device buffer for out-of-place implementations. For
     * Allgather, send_buffer is the participant contribution and recv_buffer
     * receives degree() contiguous slices. For Broadcast, root_device_index owns
     * the source bytes and recv_buffer is overwritten on non-root participants.
     */
    struct LocalTPCollectiveSidebandBuffer
    {
        LocalTPCollectiveSidebandKind kind = LocalTPCollectiveSidebandKind::AllreduceSum;
        const void *send_buffer = nullptr;
        void *recv_buffer = nullptr;
        size_t element_count = 0;
        CollectiveDataType dtype = CollectiveDataType::INT32;
        int root_device_index = 0;
        std::string name;
    };

    /**
     * @brief Interface for LOCAL tensor parallelism operations
     *
     * LOCAL TP = multiple devices within a single MPI rank.
     * This decouples TP degree from MPI world_size, enabling:
     * - Single-rank multi-GPU execution
     * - Heterogeneous GPU TP (CUDA + ROCm on same rank)
     * - Proportional work distribution for mixed-capability GPUs
     *
     * Thread safety: All methods are thread-safe. Collective operations
     * must be called from all participating threads/devices.
     */
    class ILocalTPContext : public ITPContext
    {
    public:
        ~ILocalTPContext() override = default;
        /** @return Revocable borrow issued by this exact original context for every public native factory. */
        [[nodiscard]] NativeLocalTPContextBorrow borrowOriginalNativeContext()const{return native_lifetime_.borrow();}
        /**
         * @brief Abort from the failing participant before its future can be hidden behind another blocked participant.
         * @param preparation Actual original participant cold preparation/capture body.
         * @throws Original preparation exception after native abort publication. Failed abort is fatal before any storage retires.
         */
        template<class Preparation> void prepareOriginalNativeParticipant(Preparation&& preparation) {
            try{std::forward<Preparation>(preparation)();}
            catch(...){
                try{if(!signalNativeCompletionAbort())std::terminate();}
                catch(...){std::terminate();}
                throw;
            }
        }

        /**
         * @brief LOCAL TP is always intra-rank
         * @return Always TPScope::RANK_LOCAL for LOCAL TP contexts
         */
        TPScope scope() const override { return TPScope::RANK_LOCAL; }

        // =====================================================================
        // Configuration
        // =====================================================================

        /**
         * @brief Get devices participating in LOCAL TP
         * @return Vector of GlobalDeviceAddress for all devices in this context
         */
        virtual const std::vector<GlobalDeviceAddress> &devices() const = 0;

        /**
         * @brief Get weights for proportional TP
         *
         * Weights determine work distribution. A device with weight 0.73 gets
         * 73% of the heads/columns in column-parallel operations.
         *
         * @return Vector of weights (sum to 1.0), same length as devices()
         */
        virtual const std::vector<float> &weights() const = 0;

        /**
         * @brief Get backend type for collective operations
         *
         * AUTO resolution:
         * - All CUDA devices → NCCL
         * - All ROCm devices → RCCL
         * - Mixed or CPU involved → HOST
         *
         * @return CollectiveBackendType
         */
        virtual CollectiveBackendType backend() const override = 0;

        /**
         * @brief Get total TP degree (number of devices)
         * @return Number of devices participating in LOCAL TP
         */
        int degree() const override = 0;

        /**
         * @brief Get the current device's index within the LOCAL TP domain
         *
         * For orchestrator-driven LOCAL TP, this returns the device index that
         * the orchestrator is currently operating on behalf of. Must be set via
         * setCurrentDeviceIndex() before calling sharding methods.
         *
         * @return Index in range [0, degree()) for the current device
         */
        int myIndex() const override = 0;

        // =====================================================================
        // Collective Operations
        // =====================================================================

        /**
         * @brief All-reduce across LOCAL devices (in-place)
         *
         * Performs sum reduction across all devices, leaving result on all devices.
         * This is the core operation after row-parallel GEMM (e.g., Wo projection).
         *
         * @param tensor Tensor to all-reduce (modified in-place)
         * @return true on success, false on error
         */
        bool allreduce(TensorBase *tensor) override = 0;

        /**
         * @brief All-reduce across LOCAL devices with stage name (in-place)
         *
         * Like allreduce(), but with stage name for tensor lookup.
         * If output tensors are registered for this stage,
         * they are used for the reduction.
         *
         * @param tensor Tensor to all-reduce (modified in-place)
         * @param stage_name Stage identifier (e.g., "layer0_wo_allreduce")
         * @param count Number of elements to reduce (0 = use tensor->numel())
         *              IMPORTANT: For dynamic sequence lengths (decode), this must be
         *              set to actual_seq_len * hidden_dim, not the full buffer size.
         * @return true on success, false on error
         */
        virtual bool allreduce(TensorBase *tensor, const std::string &stage_name, size_t count = 0) override = 0;

        /**
         * @brief All-reduce across LOCAL devices (out-of-place)
         *
         * @param input Source tensor (read-only)
         * @param output Destination tensor (must be pre-allocated)
         * @return true on success, false on error
         */
        virtual bool allreduce(const TensorBase *input, TensorBase *output) = 0;

        /**
         * @brief All-gather: gather shards from all devices
         *
         * Each device contributes its local shard, result is full tensor on all devices.
         * Used after column-parallel operations to reconstruct full activations.
         *
         * @param local_shard This device's shard (may differ in size due to proportional TP)
         * @param global_tensor Pre-allocated output for full tensor
         * @return true on success, false on error
         */
        bool allgather(const TensorBase *local_shard, TensorBase *global_tensor) override = 0;

        /**
         * @brief Gather exact CPU byte spans in immutable participant order.
         * @param local_send This participant's live bytes, possibly empty.
         * @param full_receive Exact degree()*local_send.size() output span.
         * @param participant Index in devices(), never a coarse CPU DeviceId.
         * @param stage_name Common retained operation identity across participants.
         * @return True after every output is published; false after fatal rejection.
         *
         * CPU participants rendezvous through their host-owned context. The
         * operation never infers order from arrival, invents a GPU stream, or
         * sends admitted capacity. Spans remain borrowed until all readers have
         * completed. Unsupported contexts fail closed without another path.
         */
        virtual bool allgatherHostIndexed(std::span<const std::byte> local_send,
            std::span<std::byte> full_receive, int participant,
            const std::string &stage_name)
        {
            (void)local_send; (void)full_receive; (void)participant; (void)stage_name;
            return false;
        }

        /**
         * @brief All-gather raw device buffers across LOCAL devices.
         *
         * This is for graph-visible state handoffs that operate on backend-owned
         * device allocations rather than TensorBase instances. It requires a
         * non-null producer stream so callers cannot accidentally order GPU
         * state transfers through the legacy default stream. Unsupported
         * contexts must fail loudly by returning false.
         *
         * @param local_send Device buffer contributed by this participant.
         * @param full_recv Device buffer receiving all participants' slices.
         * @param send_count Elements contributed by each participant.
         * @param dtype Element type for the collective.
         * @param device_index Participant index in devices().
         * @param producer_stream Explicit stream that produced local_send.
         * @param stage_name Stage identifier for diagnostics.
         * @return true on success, false when unsupported or failed.
         */
        virtual bool allgatherRawOnStream(
            const void *local_send,
            void *full_recv,
            size_t send_count,
            CollectiveDataType dtype,
            int device_index,
            void *producer_stream,
            const std::string &stage_name)
        {
            (void)local_send;
            (void)full_recv;
            (void)send_count;
            (void)dtype;
            (void)device_index;
            (void)producer_stream;
            (void)stage_name;
            return false;
        }

        /**
         * @brief Sum rank-major partials directly into each native participant's slice.
         *
         * Every participant contributes degree()*receive_count elements and
         * receives only its communicator-indexed receive_count-element block.
         * This is the native NCCL/RCCL reduce-scatter, never allreduce plus a
         * local copy. Callers own disjoint, persistent device storage and order
         * its producer and consumers on the exact supplied stream.
         *
         * @param rank_major_send Full rank-major contribution on this device.
         * @param local_receive Disjoint output for this participant's reduced slice.
         * @param receive_count Elements received by each participant, not total input.
         * @param dtype Exact native arithmetic/transport type; no implicit conversion.
         * @param device_index Communicator participant, independent of physical ordinal.
         * @param producer_stream Non-null stream owning both input and output ordering.
         * @param stage_name Stable graph identity for failure attribution and telemetry.
         * @return Whether native enqueue succeeded; unsupported contexts fail closed.
         */
        virtual bool reduceScatterRawOnStream(
            const void *rank_major_send, void *local_receive, size_t receive_count,
            CollectiveDataType dtype, int device_index, void *producer_stream,
            const std::string &stage_name)
        {
            (void)rank_major_send; (void)local_receive; (void)receive_count;
            (void)dtype; (void)device_index; (void)producer_stream; (void)stage_name;
            return false;
        }

        /** @brief Signal the original completed-family communicator abort words without reclaiming it.
         * @return Whether every original participant received the absorbing signal.
         * Native graph/event owners still require terminal proof before definition and communicator retirement.
         */
        virtual bool signalNativeCompletionAbort() { return false; }

        /** @brief Borrow immutable original native completion provenance during cold preparation.
         * @param participant Original local communicator coordinate.
         * @return Unbound only for unsupported/uninitialized backend; callers must reject it.
         * No device state is read and no native operation/allocation is issued.
         */
        virtual NativeCompletionAuthority nativeCompletionAuthority(int participant)
        { (void)participant; return {}; }

        /**
         * @brief Record original fixed/prefix/slice bytes on a native rooted stream.
         * @param send Original root source bank (unused contribution on receivers).
         * @param receive Original participant-local destination bank.
         * @param bytes Borrowed original communication metadata and admitted bounds.
         * @param root Original communicator coordinate, never a device ordinal.
         * @param participant Calling original communicator coordinate.
         * @param stream Exact original producer/consumer stream.
         * @param stage_name Stable original graph-operation name for error attribution.
         * @return Successful native enqueue, with no host count read or fallback.
         */
        virtual bool nativeBroadcastBytesOnStream(const void* send, void* receive,
            const NativeCollectiveBytes& bytes, int root, int participant, void* stream,
            const std::string& stage_name)
        {
            (void)send; (void)receive; (void)bytes; (void)root; (void)participant; (void)stream; (void)stage_name;
            return false;
        }

        /** @return Cold original-communicator resource quotes; empty for unselected policy. */
        virtual std::vector<RankOrderedNativeResources> rankOrderedResources() const { return {}; }
        /** @return Whether the bound communicator owns a native direct-push quote, without copying its BOM. */
        virtual bool hasRankOrderedPeerPush() const noexcept { return false; }
        /** @return Live inline PeerPush channel capacity admitted by the bound communicator (0 when inactive). */
        virtual std::size_t inlinePeerPushChannels() const noexcept { return 0u; }

        /** @brief Publish the canonical ascending-rank FP32 sum in one native operation.
         * @param send Original local contribution, possibly identical to output.
         * @param banks Persistent arena bank per original rank.
         * @param output Participant-local FP32 result bank.
         * @param rows Original device live prefix or fixed complete rows.
         * @param participant Original communicator coordinate.
         * @param stream Exact producer/consumer stream; never a default stream.
         * @param stage_name Original graph stage identity for attribution.
         * @return Enqueue success; missing preparation or unsupported transport fails.
         */
        virtual bool rankOrderedFP32OnStream(const void *send, void *banks, void *output,
            const NativeCollectiveRows &rows, int participant, void *stream, const std::string &stage_name)
        { (void)send; (void)banks; (void)output; (void)rows; (void)participant; (void)stream; (void)stage_name; return false; }

        /**
         * @brief Record a native equal-prefix collective on its producer stream.
         * @copydetails ICollectiveBackend::nativeRowsOnStream
         * @param stage_name Stable graph identity used for failure attribution.
         *
         * This operation is rank-local and owns no host rendezvous or count
         * readback. The caller retains buffers/counts through graph retirement.
         */
        virtual bool nativeRowsOnStream(
            NativeRowCollective operation, const void *send, void *receive,
            const NativeCollectiveRows &rows, CollectiveDataType dtype,
            CollectiveOp reduction, int participant, void *stream,
            const std::string &stage_name, unsigned long long *payload_bytes = nullptr)
        {
            (void)operation; (void)send; (void)receive; (void)rows; (void)dtype;
            (void)reduction; (void)participant; (void)stream; (void)stage_name; (void)payload_bytes;
            return false;
        }

        /**
         * @brief Reduce raw device buffers to one LocalTP root on an explicit stream.
         *
         * This primitive is intended for graph-visible activation protocols
         * that need one deterministic root before a compact publication. It is
         * enqueue-only and must map to native NCCL/RCCL reduce; host-mediated
         * or allreduce-based emulation is forbidden.
         */
        virtual bool reduceRawOnStream(
            const void *local_send,
            void *root_recv,
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op,
            int root_device_index,
            int device_index,
            void *producer_stream,
            const std::string &stage_name)
        {
            (void)local_send;
            (void)root_recv;
            (void)count;
            (void)dtype;
            (void)op;
            (void)root_device_index;
            (void)device_index;
            (void)producer_stream;
            (void)stage_name;
            return false;
        }

        /**
         * @brief Broadcast a raw root-owned device buffer on an explicit stream.
         *
         * Every participant must enqueue the same count, datatype, and root in
         * collective order. The operation is directly graph-capturable and
         * may not synchronize or stage bytes through the host.
         */
        virtual bool broadcastRawOnStream(
            const void *root_send,
            void *local_recv,
            size_t count,
            CollectiveDataType dtype,
            int root_device_index,
            int device_index,
            void *producer_stream,
            const std::string &stage_name)
        {
            (void)root_send;
            (void)local_recv;
            (void)count;
            (void)dtype;
            (void)root_device_index;
            (void)device_index;
            (void)producer_stream;
            (void)stage_name;
            return false;
        }

        /**
         * @brief Broadcast an FP32 activation buffer over FP16 transport on an explicit stream.
         *
         * Applies identical per-element RN rounding `FP32 -> FP16 -> FP32` to @p local_recv
         * on BOTH root (even in-place) and non-root participants so every participant observes
         * bit-identical outputs and row-level batch invariance across M=1..512+. Directly
         * graph-capturable with zero host sync or allocation.
         */
        virtual bool broadcastFP32ViaFP16OnStream(
            const void *root_send,
            void *local_recv,
            size_t count,
            int root_device_index,
            int device_index,
            void *producer_stream,
            const std::string &stage_name)
        {
            (void)root_send;
            (void)local_recv;
            (void)count;
            (void)root_device_index;
            (void)device_index;
            (void)producer_stream;
            (void)stage_name;
            return false;
        }

        /** @brief Whether row-sharded PeerPush collectives (Sequence-Parallel HC) are ready on this TP group. */
        virtual bool supportsPeerPushRowShardedOnStream() const noexcept { return false; }

        /** @brief Export immutable device-resident PeerPushBinding for fused persistent megakernels. */
        virtual bool exportPeerPushBinding(int /*device_index*/, struct PeerPushBinding & /*out_binding*/) const noexcept
        {
            return false;
        }

        /**
         * @brief Tell every peer where @p device_index receives bulk partial results (PeerPushBank). Cold path, outside any capture.
         * @return False when this context has no prepared peer push of exactly PeerPushBank::participants members.
         */
        virtual bool announcePeerBank(int /*device_index*/, std::uint16_t * /*bank*/) { return false; }

        /** @brief Enqueue rank-ordered row-sharded PeerPush ReduceScatter (FP32 or FP32ViaFP16) on one stream. */
        virtual bool peerPushReduceScatterRowsOnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns, bool via_fp16,
            int device_index, void *producer_stream, const std::string &stage_name,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr)
        {
            (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
            (void)via_fp16; (void)device_index; (void)producer_stream; (void)stage_name;
            (void)payload_bytes; (void)metadata_bytes;
            return false;
        }

        /** @brief Enqueue bit-exact contiguous row-sharded PeerPush AllGatherFP32 on one stream. */
        virtual bool peerPushAllGatherRowsFP32OnStream(
            const float *send_buf, float *recv_buf, const std::int32_t *live_rows,
            std::size_t rows, std::size_t columns,
            int device_index, void *producer_stream, const std::string &stage_name,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr)
        {
            (void)send_buf; (void)recv_buf; (void)live_rows; (void)rows; (void)columns;
            (void)device_index; (void)producer_stream; (void)stage_name;
            (void)payload_bytes; (void)metadata_bytes;
            return false;
        }

        /** @brief Enqueue dynamic-owner PeerPush broadcast of global row `(live - 1)` on one stream. */
        virtual bool peerPushBroadcastLastRowFP32OnStream(
            const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
            const float *gates_shard, float *gates_row0, std::size_t gate_cols,
            const std::int32_t *live_rows, std::size_t rows,
            int device_index, void *producer_stream, const std::string &stage_name,
            unsigned long long *payload_bytes = nullptr,
            unsigned long long *metadata_bytes = nullptr)
        {
            (void)trunk_shard; (void)trunk_row0; (void)trunk_cols; (void)gates_shard;
            (void)gates_row0; (void)gate_cols; (void)live_rows; (void)rows;
            (void)device_index; (void)producer_stream; (void)stage_name;
            (void)payload_bytes; (void)metadata_bytes;
            return false;
        }

        /**
         * @brief Execute graph-visible grouped send/recv operations on one participant.
         *
         * This is the directed counterpart to allgatherRawOnStream() for
         * payloads where only a subset of participant edges carries useful
         * bytes. The caller supplies only operations involving device_index.
         * Each operation must use a non-null explicit producer stream.
         */
        virtual bool groupedP2PRawOnStream(
            const std::vector<CollectiveP2POp> &ops,
            int device_index,
            void *producer_stream,
            const std::string &stage_name)
        {
            (void)ops;
            (void)device_index;
            (void)producer_stream;
            (void)stage_name;
            return false;
        }

        /**
         * @brief Execute compact graph-visible control sidebands on an explicit stream.
         *
         * This lower-level ABI enqueues sidebands on one participant's explicit
         * graph stream. Production MoE rebalance traffic should prefer
         * allreduceWithSidebandsOnStream() when a real activation collective
         * already exists. Compact MTP outcome publication intentionally uses
         * this anchor-free form because manufacturing a dummy allreduce would
         * change both its economics and semantics. It must never use the legacy
         * default stream or a host-synchronized implementation.
         *
         * @param sidebands Compact sideband collectives for this participant.
         * @param device_index Participant index in devices().
         * @param producer_stream Explicit stream that produced the sideband buffers.
         * @param anchor_stage_name Owning graph stage, whether or not it has an
         *        activation-collective anchor.
         * @return true on success, false when unsupported or failed.
         */
        virtual bool collectiveSidebandOnStream(
            const std::vector<LocalTPCollectiveSidebandBuffer> &sidebands,
            int device_index,
            void *producer_stream,
            const std::string &anchor_stage_name)
        {
            return collectiveSidebandSpanOnStream(
                sidebands,
                device_index,
                producer_stream,
                anchor_stage_name);
        }

        /**
         * @brief Allocation-free span form for graph-stage sideband bundles.
         *
         * Capturable stages own their descriptor storage for graph lifetime and
         * pass a span here so execute() cannot allocate a temporary vector.
         */
        virtual bool collectiveSidebandSpanOnStream(
            std::span<const LocalTPCollectiveSidebandBuffer> sidebands,
            int device_index,
            void *producer_stream,
            const std::string &anchor_stage_name)
        {
            (void)sidebands;
            (void)device_index;
            (void)anchor_stage_name;
            if (!producer_stream)
                throw std::invalid_argument("ILocalTPContext::collectiveSidebandOnStream requires a non-null GPU stream");
            return sidebands.empty();
        }

        /**
         * @brief Publish one complete sideband bundle across every LocalTP stream.
         *
         * This rank-level form makes participant ownership explicit: index @c i
         * in @p participant_sidebands and @p producer_streams always belongs to
         * devices()[i]. Implementations lower the participant-local descriptors
         * into one NCCL/RCCL group launch. The call is enqueue-only; completion
         * remains ordered by each supplied stream and is never observed through a
         * host rendezvous.
         *
         * This is the required production contract for compact MTP outcome
         * publication when there is no real activation allreduce to serve as an
         * anchor. Supplying a dummy allreduce, invoking one host worker per
         * participant, or falling back to host copies would all change the
         * operation's economics and ordering and are therefore forbidden.
         *
         * @param participant_sidebands Sideband descriptors grouped by LocalTP
         *        participant in devices() order.
         * @param producer_streams Exact non-null stream for every participant.
         * @param publication_name Stable diagnostic/PerfStats operation name.
         * @return true only when the complete multi-device group was enqueued.
         */
        virtual bool collectiveSidebandsMultiOnStreams(
            const std::vector<std::vector<LocalTPCollectiveSidebandBuffer>>
                &participant_sidebands,
            const std::vector<void *> &producer_streams,
            const std::string &publication_name)
        {
            (void)participant_sidebands;
            (void)publication_name;
            for (void *stream : producer_streams)
            {
                if (!stream)
                {
                    throw std::invalid_argument(
                        "ILocalTPContext::collectiveSidebandsMultiOnStreams requires non-null GPU streams");
                }
            }
            return false;
        }

        /**
         * @brief Execute an anchor allreduce and compact control sidebands as
         *        one grouped backend launch on an explicit stream.
         *
         * Production MoE rebalance traffic uses this path for homogeneous
         * NCCL/RCCL domains. The allreduce and sidebands are lowered together,
         * allowing the backend to enqueue them inside the same group region
         * instead of issuing separate rebalance-specific collectives.
         * @param live_rows Optional device-owned anchor prefix. Empty sidebands
         * still use the ordinary precision/publication path with this extent;
         * the host never reads the row count. The count operand is the retained
         * bank stride, and must equal live_rows->bankElements().
         */
        virtual bool allreduceWithSidebandsOnStream(
            TensorBase *tensor,
            const std::string &stage_name,
            size_t count,
            void *producer_stream,
            const std::string &precision,
            const std::vector<LocalTPCollectiveSidebandBuffer> &sidebands,
            int device_index,
            const NativeCollectiveRows *live_rows = nullptr)
        {
            (void)tensor;
            (void)stage_name;
            (void)count;
            (void)precision;
            (void)sidebands;
            (void)device_index;
            (void)live_rows;
            if (!producer_stream)
                throw std::invalid_argument("ILocalTPContext::allreduceWithSidebandsOnStream requires a non-null GPU stream");
            return false;
        }

        /**
         * @brief Reduce independent live prefixes in request-major tensor banks.
         * @param tensor Already-resident activation storage containing all banks.
         * @param stage_name Common collective identity across participants.
         * @param request_rows Checked bank geometry and device count authorities.
         * @param producer_stream Exact non-null producer/consumer graph stream.
         * @param precision Graph-resolved transport precision.
         * @return True only after every bank and the final publication are enqueued.
         * @throws std::logic_error If this context lacks the native implementation.
         *
         * The existing native prefix implementation owns arithmetic and casts.
         * Empty banks exchange only protocol metadata. No count is downloaded,
         * no inactive row is sent, and publication follows the complete stage.
         */
        virtual bool allreduceRequestRowsOnStream(TensorBase *tensor,
            const std::string &stage_name, const NativeAllreduceRequestRows &request_rows,
            void *producer_stream, const std::string &precision)
        {
            (void)tensor;
            (void)stage_name;
            (void)request_rows;
            (void)precision;
            if (!producer_stream)
                throw std::invalid_argument("Request-row allreduce requires a non-null GPU stream");
            throw std::logic_error("LocalTP context has no native request-row allreduce implementation");
        }

        /**
         * @brief Enqueue a native sum on an authenticated auxiliary-stream fork.
         *
         * This uses the ordinary allreduce's precision and reserved workspace,
         * but does not publish the tensor. A paired graph join must acquire the
         * completion event before publishing on its canonical graph stream.
         * Unlike raw-stream calls, the input token proves the producer frontier
         * and fixes both storage ownership and the exact consumer stream.
         * Sidebands and heterogeneous host completion are not this operation.
         *
         * @param input TransferEngine acquisition of this participant's tensor.
         * @param stage_name Stable identity, identical across participants.
         * @param count Exact element count, positive and within the tensor.
         * @param precision Existing graph-resolved transport precision.
         * @param live_rows Optional immutable device-owned live prefix; count is its bank stride.
         * @return True only after native enqueue; no host completion is implied.
         * @throws std::logic_error When this context does not implement the contract.
         */
        virtual bool allreduceAcquiredInput(
            const AcquiredDeviceTransferInput &input,
            const std::string &stage_name, size_t count,
            const std::string &precision,
            const NativeCollectiveRows *live_rows = nullptr)
        {
            (void)input;
            (void)stage_name;
            (void)count;
            (void)precision;
            (void)live_rows;
            throw std::logic_error("LocalTP context has no acquired-input native allreduce implementation");
        }

        /**
         * @brief True when collectiveSidebandOnStream can be captured into a GPU graph.
         */
        virtual bool supportsCollectiveSidebandOnStreamGraphCapture() const { return false; }

        /**
         * @brief True when raw all-gather handoffs can be captured into a GPU graph.
         *
         * This requires a homogeneous GPU LocalTP backend that implements
         * all-gather directly on the caller's explicit stream, without host
         * synchronization or a coordinator-thread wait.
         */
        virtual bool supportsRawAllgatherOnStreamGraphCapture() const { return false; }

        /**
         * @brief Rendezvous all LocalTP participants at a GPU graph-capture boundary.
         *
         * LocalTP GPU graph capture is a domain-level lifecycle, not an
         * independent per-device detail. A participant must not start recording a
         * graph while a sibling is still draining the previous eager prefill
         * chunk, and no participant should launch an immediately captured graph
         * before every sibling has exited capture. Implementations that own a
         * multi-device LocalTP domain should use this hook as a reusable cyclic
         * barrier keyed by @p boundary_name.
         *
         * @param boundary_name Human-readable boundary identifier used for
         *        contract checks and diagnostics.
         * @param device_index Participant index in devices().
         * @param timeout_ms Maximum wait time; non-positive means wait without a
         *        timeout.
         * @return true when all participants reached the same boundary, false on
         *         timeout, mismatch, duplicate arrival, or backend abort.
         */
        virtual bool graphCaptureBoundaryRendezvous(
            const std::string &boundary_name,
            int device_index,
            int timeout_ms)
        {
            (void)boundary_name;
            (void)device_index;
            (void)timeout_ms;
            return true;
        }

        /**
         * @brief Establish a device-domain fence before a graph lifecycle transition.
         *
         * A host rendezvous alone cannot order GPU work already queued by sibling
         * participants. Homogeneous LocalTP implementations enqueue a tiny
         * NCCL/RCCL collective on each participant's exact graph stream.
         * Heterogeneous implementations publish a persistent event ticket on
         * each CUDA/ROCm stream, observe those tickets with bounded nonblocking
         * queries, and release the generation only after every ticket completes.
         * Returning true guarantees that no participant enters or leaves native
         * capture while a sibling's preceding stream generation remains live.
         * This method is a graph-materialization lifecycle boundary; ordinary
         * captured replay must not call it.
         *
         * @param boundary_name Stable lifecycle boundary identifier.
         * @param device_index Participant index in devices().
         * @param stream Exact stream that will begin capture or launch a graph.
         * @param timeout_ms Host contract timeout for matching peer arrivals.
         * @return true only when the backend fence/tickets and every contract
         *         rendezvous complete.
         */
        virtual bool graphCaptureBoundaryOnStream(
            const std::string &boundary_name,
            int device_index,
            void *stream,
            int timeout_ms)
        {
            (void)boundary_name;
            (void)device_index;
            (void)timeout_ms;
            if (!stream)
                throw std::invalid_argument(
                    "ILocalTPContext::graphCaptureBoundaryOnStream requires a non-null GPU stream");
            return false;
        }

        /**
         * @brief Gather shards from multiple devices into a single output tensor
         *
         * This is the orchestrator-friendly variant of allgather. Instead of requiring
         * each device to call allgather independently (SPMD pattern), this method
         * accepts all shards at once from a single control thread.
         *
         * Used by RankOrchestrator to gather partial logits from column-parallel
         * LM head execution across LOCAL TP devices.
         *
         * @param shards Vector of shard tensors (one per device, in device order)
         * @param output Pre-allocated output tensor for concatenated result
         * @return true on success, false on error
         *
         * @note The shards are concatenated in device order (device 0's shard first,
         *       then device 1's shard, etc.). For column-parallel LM head, this means
         *       output[0:vocab_local_0] = shard[0], output[vocab_local_0:vocab_local_0+vocab_local_1] = shard[1], etc.
         */
        virtual bool gatherFromDevices(
            const std::vector<const TensorBase *> &shards,
            TensorBase *output) = 0;

        /**
         * @brief Reduce-scatter: reduce then scatter result slices
         *
         * Reduces input across all devices, then scatters result so each device
         * gets a different portion. Useful for fused reduce-scatter operations.
         *
         * @param input Full tensor to reduce
         * @param output_shard This device's portion of the result
         * @return true on success, false on error
         */
        virtual bool reduceScatter(const TensorBase *input, TensorBase *output_shard) = 0;

        /**
         * @brief Broadcast tensor from one device to all others in the TP domain
         *
         * Replicates data from a source device to all other devices in the TP group.
         * Used when receiving PP activations that need to be available on all TP devices.
         *
         * For homogeneous backends (NCCL/RCCL), this uses the native broadcast.
         * For heterogeneous backends (HOST), this may use staged transfers.
         *
         * @param tensor Tensor to broadcast (must be valid on source device)
         * @param source_device_index Index of source device in devices() (0-based)
         * @return true on success, false on error
         */
        bool broadcast(TensorBase *tensor, int source_device_index = 0) override = 0;

        // =====================================================================
        // Synchronization
        // =====================================================================

        /**
         * @brief Synchronize all LOCAL devices
         *
         * Blocks until all devices have completed their pending operations.
         * Call after async collective operations to ensure completion.
         */
        virtual void synchronize() = 0;

        // =====================================================================
        // Stream Configuration
        // =====================================================================

        /**
         * @brief Register compute streams for event-based collective pre-synchronization
         *
         * When set, the collective backend can use lightweight event-based synchronization
         * (hipEventRecord + hipStreamWaitEvent) instead of hipDeviceSynchronize before
         * collective operations. One stream per device, in device order.
         *
         * @param compute_streams Opaque stream handles (hipStream_t* / cudaStream_t*), one per device
         */
        virtual void setComputeStreams(const std::vector<void *> &compute_streams) { (void)compute_streams; }

        // =====================================================================
        // Abort (for one-sided failure recovery)
        // =====================================================================

        /**
         * @brief Publish fatal cancellation to every LocalTP participant.
         *
         * This operation closes collective admission and wakes host-side
         * rendezvous waiters, but it must not destroy NCCL/RCCL communicators.
         * Captured CUDA/HIP graphs retain communicator references, so the
         * enclosing graph owner must unwind those graph executables before the
         * LocalTP context reaches its communicator-abort destruction boundary.
         *
         * After calling this, the context is not usable for further
         * collectives. The request is idempotent and may be published by any
         * participant that observes the fatal failure first.
         */
        virtual void requestAbort() override = 0;

        /**
         * @brief Check if abort has been requested by any device thread.
         */
        virtual bool isAbortRequested() const override = 0;

        // =====================================================================
        // Device Management
        // =====================================================================

        /**
         * @brief Get index for a device (0-based)
         * @param device Device to look up
         * @return Index in devices() vector, or -1 if not found
         */
        virtual int indexForDevice(const GlobalDeviceAddress &device) const = 0;

        /**
         * @brief Get device by index
         * @param index 0-based index
         * @return GlobalDeviceAddress at that index
         * @throws std::out_of_range if index is invalid
         */
        virtual const GlobalDeviceAddress &deviceAt(int index) const = 0;

        /**
         * @brief Get work fraction for a device
         * @param device Device to look up
         * @return Weight for this device (0.0-1.0)
         */
        virtual float weightForDevice(const GlobalDeviceAddress &device) const = 0;

        // =====================================================================
        // Weight Sharding Utilities
        // =====================================================================

        /**
         * @brief Get head count for a device (for attention sharding)
         *
         * Distributes heads proportionally according to weights.
         * Example: 28 heads with weights [0.73, 0.27] → [20, 8] heads
         *
         * @param device Device to get head count for
         * @param total_heads Total attention heads in the model
         * @return Number of heads this device should process
         */
        virtual int headsForDevice(const GlobalDeviceAddress &device, int total_heads) const = 0;

        /**
         * @brief Get row range for a device (for row-parallel matrix sharding)
         *
         * Used for row-parallel operations (e.g., down projection).
         * Returns [start, end) range - end is exclusive.
         *
         * @param device Device to get range for
         * @param total_rows Total rows in the matrix
         * @return Pair of (start_row, end_row) - end is exclusive
         */
        virtual std::pair<int, int> rowRangeForDevice(
            const GlobalDeviceAddress &device, int total_rows) const = 0;

        /**
         * @brief Get column range for a device (for column-parallel matrix sharding)
         *
         * Used for column-parallel operations (e.g., Q/K/V projections, FFN up/gate).
         * Returns [start, end) range - end is exclusive.
         *
         * @param device Device to get range for
         * @param total_cols Total columns in the matrix
         * @return Pair of (start_col, end_col) - end is exclusive
         */
        virtual std::pair<int, int> colRangeForDevice(
            const GlobalDeviceAddress &device, int total_cols) const = 0;

        // =====================================================================
        // Tensor Registry (Collective Backend)
        // =====================================================================

        /**
         * @brief Register a tensor for a stage's output
         *
         * Called during graph construction for row-parallel stages (FFN_DOWN, Wo).
         * The registered tensors are used by collective allreduce operations.
         *
         * @param stage_name Stage identifier (e.g., "layer0_wo_allreduce")
         * @param device Device that owns this tensor (must be in devices())
         * @param tensor Tensor to register
         */
        virtual void registerBARBackedOutput(
            const std::string &stage_name,
            const GlobalDeviceAddress &device,
            TensorBase *tensor) = 0;

        /**
         * @brief Check if a stage has any outputs registered
         *
         * @param stage_name Stage identifier
         * @return true if at least one device has a tensor registered
         */
        virtual bool hasBARBackedOutputs(const std::string &stage_name) const = 0;

        /**
         * @brief Clear all tensor registrations
         *
         * Called when resetting the context or changing buffer sizes.
         */
        virtual void clearBARBackedOutputs() = 0;

        /**
         * @brief Reserve every persistent buffer required by collective execution.
         *
         * This setup-only call makes the collective memory contract explicit:
         * the backend receives its transport workspace byte capacity, while the
         * LocalTP context receives the maximum logical element count needed by
         * FP16 transport. Keeping these dimensions separate prevents quantized
         * activation byte counts from accidentally under-sizing FP16 scratch.
         *
         * No collective execution method may grow either reservation. A request
         * that exceeds this setup contract is a fatal planning error, not an
         * invitation to allocate while a graph is executing or being captured.
         *
         * Call this during initialization after model dimensions are known:
         * @code
         * const size_t max_elements = max_seq_len * hidden_size;
         * const size_t transport_bytes =
         *     activationPrecisionBufferBytes(max_elements, precision);
         * tp_ctx->reserveCollectiveResources(
         *     transport_bytes_with_margin,
         *     max_elements_with_margin);
         * @endcode
         *
         * @param backend_payload_capacity_bytes Maximum logical payload the
         *        backend must accept. This is not necessarily physical memory;
         *        concrete backend allocations have their own BOM owner.
         * @param fp16_scratch_elements Exact FP16 conversion capacity, or zero for native FP32-only transport.
         * @param memory_authority Rank-local physical-memory ledger. Concrete
         *        allocating contexts require this value; allocation-free test
         *        doubles may ignore it.
         * @return true only when every participant is fully reserved.
         */
        virtual bool reserveCollectiveResources(
            size_t backend_payload_capacity_bytes,
            size_t fp16_scratch_elements,
            const std::shared_ptr<PhysicalMemoryAuthority> &memory_authority) = 0;

        /** @brief Install an admitted counted fabric once, before any graph construction.
         * @param fabric Exact ordered rank-local membership, retained through graph retirement.
         * @throws std::logic_error When the context cannot own this transport. */
        virtual void installDeviceCountedAllGather(std::shared_ptr<DeviceCountedAllGather>)
        { throw std::logic_error("This LocalTP context cannot own a counted allgather"); }
        /** @return Frozen optional counted transport, not a capability probe or live state. */
        [[nodiscard]] virtual std::shared_ptr<DeviceCountedAllGather> deviceCountedAllGather() const { return {}; }
        /**
         * @brief Carry one immutable source definition through this SAME matched cold generation.
         * @param name Original matched capture-end phase, including its existing geometry identity.
         * @param participant Original authored LocalTP membership index.
         * @param timeout_ms Original collective timeout; no separate payload deadline exists.
         * @param definition Original domain and optional source publication; receives the exact token.
         * @return True only after every original member matched and the source remained live.
         * @throws std::logic_error If this implementation cannot own the typed exchange.
         */
        virtual bool graphCaptureBoundaryRendezvous(const std::string& name,int participant,int timeout_ms,LocalTPCaptureSourceDefinition& definition)
        {
            (void)name;(void)participant;(void)timeout_ms;(void)definition;
            throw std::logic_error("LocalTP has no typed source-definition rendezvous");
        }
        /**
         * @brief Carry the definition through the original existing stream fence/rendezvous.
         * @param name Original matched capture-end phase.
         * @param participant Original authored LocalTP membership index.
         * @param stream Exact non-default original participant capture stream.
         * @param timeout_ms Original collective timeout.
         * @param definition Original domain/publication and exact returned source token.
         * @return True after the existing final fence boundary authenticates every member.
         * @throws std::logic_error If this implementation cannot own the typed exchange.
         */
        virtual bool graphCaptureBoundaryOnStream(const std::string& name,int participant,void* stream,int timeout_ms,LocalTPCaptureSourceDefinition& definition)
        {
            (void)name;(void)participant;(void)stream;(void)timeout_ms;(void)definition;
            throw std::logic_error("LocalTP has no typed source-definition stream boundary");
        }

        /** @brief Record only the named original producer/consumer byte edge.
         * @param payload Original local endpoint bank. @param bytes Borrowed count/slice authority.
         * @param edge Exact original communicator edge. @param participant Actual caller coordinate.
         * @param stream Exact non-null original endpoint stream. @param stage_name Stable diagnostic identity.
         * @return Native enqueue success; unrelated members and unsupported backends fail before mutation. */
        virtual bool nativeTransferBytesOnStream(void* payload,const NativeCollectiveBytes& bytes,
            NativeByteEdge edge,int participant,void* stream,const std::string& stage_name) {
            (void)payload;(void)bytes;(void)edge;(void)participant;(void)stream;(void)stage_name;return false;
        }

    protected:
        /** @brief Revoke every issued borrow before derived native teardown; waits only for host submission scopes. */
        void retireOriginalNativeContextBorrows()noexcept{native_lifetime_.revoke();}
    private:
        NativeLocalTPContextLifetime native_lifetime_{*this}; ///< Unique authority, independent of installed fabric ownership.
    };

    /**
     * @brief Factory function to create a LocalTPContext
     *
     * @param devices Devices participating in LOCAL TP
     * @param weights Work distribution weights (empty for equal distribution)
     * @param backend Backend type (AUTO to select based on device types)
     * @param peer_quote Cold native transport ownership admitted by the calling planner.
     * @return Unique pointer to ILocalTPContext implementation
     */
    std::unique_ptr<ILocalTPContext> createLocalTPContext(
        std::vector<GlobalDeviceAddress> devices,
        std::vector<float> weights,
        CollectiveBackendType backend, RankOrderedQuotePolicy peer_quote = RankOrderedQuotePolicy::ExplicitOnly);

} // namespace llaminar2
