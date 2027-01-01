/**
 * @file MoEOverlayActivationPacketStages.cpp
 * @brief Graph-stage implementation for mapped ExpertOverlay packet kernels.
 *
 * Every execute method validates the exact planner-selected device and obtains
 * its stream from IComputeStage::requireGPUStream(). Backend packet facades own
 * no host wait or synchronization; they enqueue fixed-shape kernels whose
 * mapped system-memory visibility is ordered by the parent timeline graph.
 * Recurrent native admissions and post-payload receipts are captured on those
 * same streams. Immutable original-slot bindings never mirror device progress.
 */

#include "MoEOverlayActivationPacketStages.h"
#include "execution/moe/MoEOverlayActivationBatchResources.h"
#include "backends/GPUCaptureDependencyRoster.h"
#include "backends/IEarlyPacketPublication.h"
#include "backends/NativeContextPreparation.h"
#ifdef HAVE_CUDA
#include "backends/cuda/CUDAGraphCapture.h"
#endif
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"

#include "../../../backends/BackendManager.h"
#include "../../../backends/GPUDeviceContextPool.h"
#include "../../../backends/IWorkerGPUContext.h"
#include "../../../kernels/IMoEKernel.h"
#include "../../../kernels/KernelFactory.h"
#include "../../../tensors/Tensors.h"
#include "../../../transfer/TransferEngine.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"
#include "planning/PhysicalMemoryAuthority.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/qwen4exp/CUDAMappedOverlayReturnFoldGate.h"
#endif

#include <algorithm>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace llaminar2
{
    using KernelFactory = llaminar::v2::kernels::KernelFactory;

    namespace
    {
        /**
         * @return Whether this immutable source projection belongs to the original
         * channel role, target and model layer. The source bitset never replaces
         * the versioned placement-bank/epoch acquisition performed on device.
         */
        bool validJointDispatchTarget(const MoEOverlayJointRouteTarget &membership,
                                      const MoEOverlayMappedActivationDeviceLane &lane,
                                      std::uint32_t experts, std::int32_t layer) noexcept
        {
            return lane.control_host &&
                   moeOverlayActivationReturnRoleValid(lane.control_host->channel.return_role) &&
                   membership.validFor(experts, lane.target_participant_id, layer) &&
                   membership.cohortTarget() == lane.control_host->channel.cohort_target &&
                   membership.enabled() ==
                       (lane.control_host->channel.return_role !=
                        static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary));
        }

        /** @return Canonical lane projection; an omitted vector means ordinary lanes only. */
        const MoEOverlayJointRouteTarget &
        jointTargetForLane(const std::vector<MoEOverlayJointRouteTarget> &memberships,
                           std::size_t lane) noexcept
        {
            static constexpr MoEOverlayJointRouteTarget ordinary;
            return memberships.empty() ? ordinary : memberships[lane];
        }

        /** @return Whether the selected execution backend supports native graphs. */
        bool isGPUBackend(ComputeBackendType backend) noexcept
        {
            return backend == ComputeBackendType::GPU_CUDA ||
                   backend == ComputeBackendType::GPU_ROCM;
        }

        /** @return Whether @p tensor can expose at least @p elements of FP32. */
        bool isFP32Capacity(
            const TensorBase *tensor,
            std::size_t elements) noexcept
        {
            return tensor && tensor->native_type() == TensorType::FP32 &&
                   tensor->numel() >= elements;
        }

        /** @return Overflow-free multiplication for small model geometry. */
        bool checkedElements(
            std::int32_t rows,
            std::int32_t width,
            std::size_t *elements) noexcept
        {
            if (!elements || rows <= 0 || width <= 0)
                return false;
            const auto lhs = static_cast<std::size_t>(rows);
            const auto rhs = static_cast<std::size_t>(width);
            if (lhs > static_cast<std::size_t>(-1) / rhs)
                return false;
            *elements = lhs * rhs;
            return true;
        }

        /** @return Overflow-free `[rows * top_k, d_model]` route-bank size. */
        bool checkedCanonicalRouteElements(
            std::int32_t rows,
            std::int32_t top_k,
            std::int32_t d_model,
            std::size_t *elements) noexcept
        {
            std::size_t route_slots = 0u;
            if (!checkedElements(rows, top_k, &route_slots) ||
                !elements || d_model <= 0)
            {
                return false;
            }
            const auto width = static_cast<std::size_t>(d_model);
            if (route_slots > static_cast<std::size_t>(-1) / width)
                return false;
            *elements = route_slots * width;
            return true;
        }

        /** @return Whether one stage exactly matches its immutable lane header. */
        bool validLaneStage(
            const MoEOverlayMappedActivationDeviceLane &lane,
            DeviceId device,
            std::int32_t physical_rows,
            std::uint32_t stage_ordinal,
            std::int32_t model_layer_index) noexcept
        {
            return lane.valid() && lane.device == device && device.is_gpu() &&
                   physical_rows > 0 && model_layer_index >= 0 &&
                   lane.control_host->channel.stage_count > stage_ordinal &&
                   (!lane.original_invocations.deviceOwned() ||
                    lane.retained_stage_count == lane.control_host->channel.stage_count) &&
                   lane.control_host->channel.target_participant_id ==
                       lane.target_participant_id;
        }

        /** @return Exact launch context for one already-bound stage stream. */
        MoEKernelLaunchContext packetLaunchContext(void *stream) noexcept
        {
            return MoEKernelLaunchContext{
                .stream = stream,
                .workspace = nullptr,
            };
        }

        /** @brief Validate exact context ownership shared by all packet stages. */
        bool validateExecutionContext(
            const IDeviceContext *ctx,
            DeviceId device,
            const char *stage_name)
        {
            if (ctx && ctx->deviceId() == device && device.is_gpu())
                return true;
            LOG_ERROR("[" << stage_name
                           << "] Exact planner-selected GPU context is required");
            return false;
        }

        /** @brief Validate exact context and stream during capture preparation. */
        bool validateCaptureContext(
            const IDeviceContext *ctx,
            DeviceId device,
            void *stream,
            const char *stage_name)
        {
            if (ctx && ctx->deviceId() == device && device.is_gpu() && stream)
                return true;
            LOG_ERROR("[" << stage_name
                           << "] Capture preparation requires the exact GPU context and non-null stream");
            return false;
        }

        /** @brief Add one tensor descriptor without duplicating stage code. */
        void addInputRequirement(
            StageBufferRequirements &requirements,
            const char *name,
            const TensorBase *tensor)
        {
            if (tensor)
            {
                requirements.addInput(
                    name,
                    tensor->shape(),
                    toBufferTensorType(tensor->native_type()));
            }
        }

        /** @brief Add one output descriptor without duplicating stage code. */
        void addOutputRequirement(
            StageBufferRequirements &requirements,
            const char *name,
            const TensorBase *tensor)
        {
            if (tensor)
            {
                requirements.addOutput(
                    name,
                    tensor->shape(),
                    toBufferTensorType(tensor->native_type()));
            }
        }

        /** @brief Add one in/out descriptor without duplicating stage code. */
        void addInoutRequirement(
            StageBufferRequirements &requirements,
            const char *name,
            const TensorBase *tensor)
        {
            if (tensor)
            {
                requirements.addInout(
                    name,
                    tensor->shape(),
                    toBufferTensorType(tensor->native_type()));
            }
        }

        /** @return Fixed matrix bytes embedded by one captured packet stage. */
        bool fixedPayloadBytes(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::int32_t physical_rows,
            std::size_t *bytes) noexcept
        {
            if (!bytes || physical_rows <= 0 || lane.dispatch.d_model <= 0)
                return false;
            const auto rows = static_cast<std::size_t>(physical_rows);
            const auto width = static_cast<std::size_t>(lane.dispatch.d_model);
            constexpr auto maximum = static_cast<std::size_t>(-1);
            if (rows > maximum / width ||
                rows * width > maximum / sizeof(float))
            {
                return false;
            }
            *bytes = rows * width * sizeof(float);
            return true;
        }

        /** @return Whether fixed geometry admits the one-node packet protocol. */
        bool useSingleRowDirectPacket(
            const MoEOverlayMappedActivationDispatchPayloadView &payload)
            noexcept
        {
            return payload.valid() &&
                   payload.selection.physical_rows == 1 &&
                   payload.selection.usesCompactRows();
        }

        /** @brief Resolve one fused system-acquire edge through TransferEngine. */
        bool bindKernelTimelineWait(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::size_t signal_offset,
            std::uint64_t value,
            MoEOverlayActivationTimelineWaitDeviceBinding *binding,
            const char *role)
        {
            if (!binding)
                return false;
            try
            {
                const auto resolved =
                    TransferEngine::instance().bindMappedTimelineKernelWait64(
                        *lane.mapped_region,
                        signal_offset,
                        value,
                        lane.device);
                *binding = {
                    .signal = resolved.deviceSignal(),
                    .value = resolved.value(),
                };
                return binding->valid();
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationPacketStages] "
                          << role << " fused timeline acquire binding failed: "
                          << error.what());
                return false;
            }
        }

        /** @brief Resolve one fused system-release edge through TransferEngine. */
        bool bindKernelTimelinePublication(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::size_t signal_offset,
            std::uint64_t value,
            MoEOverlayActivationTimelinePublishDeviceBinding *binding,
            const char *role)
        {
            if (!binding)
                return false;
            try
            {
                const auto resolved = TransferEngine::instance()
                                          .bindMappedTimelineKernelPublish64(
                                              *lane.mapped_region,
                                              signal_offset,
                                              value,
                                              lane.device);
                *binding = {
                    .signal = resolved.deviceSignal(),
                    .value = resolved.value(),
                };
                return binding->valid();
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationPacketStages] "
                          << role
                          << " fused timeline publication binding failed: "
                          << error.what());
                return false;
            }
        }

        /**
         * @brief Append one peer-publication acquire to the complete endpoint graph.
         *
         * CUDA lowers this to a batch-memory graph node and HIP lowers it to a
         * one-wave system-acquire kernel. Both backends update the active stream
         * capture frontier, so the following packet kernel or copy engine node
         * cannot issue until the peer-owned value is visible. Outside capture the
         * same call remains an asynchronous exact-stream wait; there is no host
         * polling or synchronization in either case.
         */
        bool waitForMappedTimeline(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::size_t signal_offset,
            std::uint64_t value,
            void *stream,
            const char *role)
        {
            try
            {
                TransferEngine::instance().enqueueMappedTimelineWait64(
                    *lane.mapped_region,
                    signal_offset,
                    value,
                    lane.device,
                    stream);
                return true;
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationPacketStages] "
                          << role << " timeline acquire failed: "
                          << error.what());
                return false;
            }
        }

        /**
         * @brief Append one system-release publication after packet production.
         *
         * The publication is inserted on the same exact stream as the metadata
         * kernel and optional bulk DMA. A peer can therefore use one 64-bit value
         * as the release/acquire edge for the complete packet without observing a
         * partially copied matrix or requiring an event visible to the host.
         */
        bool publishMappedTimeline(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::size_t signal_offset,
            std::uint64_t value,
            void *stream,
            const char *role)
        {
            try
            {
                TransferEngine::instance().enqueueMappedTimelinePublish64(
                    *lane.mapped_region,
                    signal_offset,
                    value,
                    lane.device,
                    stream);
                return true;
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationPacketStages] "
                          << role << " timeline publication failed: "
                          << error.what());
                return false;
            }
        }

        /** @brief Join asynchronous grant initialization before capture begins. */
        bool joinGrantInitialization(
            const MoEOverlayMappedActivationDeviceLane &lane,
            void *stream,
            const char *role)
        {
            IBackend *const backend = getBackendFor(lane.device);
            if (backend && stream && lane.grant_initialization_event &&
                backend->streamWaitEvent(
                    stream,
                    lane.grant_initialization_event,
                    lane.device.gpu_ordinal()))
            {
                return true;
            }
            LOG_ERROR("[MoEOverlayActivationPacketStages] "
                      << role
                      << " could not join asynchronous grant initialization");
            return false;
        }

        /**
         * @brief Gate the first stage of one lane on scheduler admission.
         *
         * Grant initialization must already be joined before native capture;
         * an eager diagnostic execution may establish the same edge here.
         * Admission itself remains a future device timeline wait and therefore
         * belongs inside the retained transaction.
         */
        bool waitForAdmissionIfFirstStage(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::uint32_t stage_ordinal,
            void *stream,
            bool grant_initialization_joined,
            const char *role)
        {
            if (stage_ordinal != 0u)
                return true;
            if (!grant_initialization_joined &&
                !joinGrantInitialization(lane, stream, role))
            {
                return false;
            }
            return waitForMappedTimeline(
                lane,
                lane.admission_signal_offset,
                kMoEOverlayActivationAdmissionTimeline,
                stream,
                role);
        }

        /**
         * @brief Rearm an original native lane before its first admission wait.
         * @param kernel Backend implementation already selected for this stage.
         * @param lane Immutable original channel and admitted slot roster.
         * @param physical_rows Exact retained graph row specialization.
         * @param stage_ordinal Position in the immutable family manifest.
         * @param stream Exact source stream, before any auxiliary-lane fork.
         * @param grant_initialized Whether cold preparation joined grant creation.
         * @return Whether the required device operation was accepted.
         * The device selects the next original admission and proves the prior
         * payload retirement. Host code reads neither live progress nor counts.
         */
        bool beginOriginalInvocationIfFirstStage(
            IMoEKernel &kernel,
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::int32_t physical_rows,
            std::uint32_t stage_ordinal,
            void *stream,
            bool grant_initialized)
        {
            if (stage_ordinal != 0u || !lane.original_invocations.deviceOwned())
                return true;
            if (!grant_initialized &&
                !joinGrantInitialization(lane, stream, "original native source admission"))
                return false;
            return kernel.beginOriginalMoEOverlayInvocation(
                packetLaunchContext(stream),
                MoEOverlayOriginalNativeBeginLaunch{
                    .original_invocations = lane.original_invocations,
                    .control = lane.control_device,
                    .grant = lane.grant_device,
                    .physical_rows = physical_rows,
                    .retained_stage_count = lane.retained_stage_count,
                });
        }

        /** @return Whether this immutable stage is the native lane's last payload producer. */
        bool isOriginalNativeFinalStage(
            const MoEOverlayMappedActivationDeviceLane &lane,
            std::uint32_t stage_ordinal) noexcept
        {
            return lane.original_invocations.deviceOwned() &&
                   lane.retained_stage_count != 0u &&
                   stage_ordinal == lane.retained_stage_count - 1u;
        }

        /**
         * @brief Publish one endpoint receipt after its actual final payload work.
         * @param kernel Backend implementation already selected for this stage.
         * @param lane Immutable original channel and admitted slot roster.
         * @param endpoint Actual producer of this post-payload receipt.
         * @param physical_rows Exact retained graph row specialization.
         * @param stage_ordinal Position in the immutable family manifest.
         * @param stream Exact payload/publication stream; no host fence is added.
         * @return Whether the final receipt enqueue, when required, succeeded.
         * Semantic packet Complete can precede payload materialization, so it
         * cannot replace this trailing captured node.
         */
        bool retireOriginalInvocationIfFinalStage(
            IMoEKernel &kernel,
            const MoEOverlayMappedActivationDeviceLane &lane,
            MoEOverlayActivationEndpoint endpoint,
            std::int32_t physical_rows,
            std::uint32_t stage_ordinal,
            void *stream)
        {
            if (!isOriginalNativeFinalStage(lane, stage_ordinal))
                return true;
            return kernel.retireOriginalMoEOverlayInvocation(
                packetLaunchContext(stream),
                MoEOverlayOriginalNativeRetireLaunch{
                    .original_invocations = lane.original_invocations,
                    .control = lane.control_device,
                    .grant = lane.grant_device,
                    .endpoint = endpoint,
                    .physical_rows = physical_rows,
                    .stage_ordinal = stage_ordinal,
                    .retained_stage_count = lane.retained_stage_count,
                });
        }

        /** @brief Extend the existing capture-variant key with one immutable word. */
        void mixPacketCaptureWord(std::uint64_t &signature, std::uint64_t word) noexcept
        {
            signature ^= word;
            signature *= 1099511628211ULL;
        }

        /**
         * @brief Include the immutable native owner and channel in capture identity.
         * @param signature Existing stage-local variant key.
         * @param lane Cold-resolved lane, whose original slot storage is capture-stable.
         * Only addresses and immutable geometry are included; live slot contents,
         * publication generations and endpoint progress never change graph identity.
         */
        void mixPacketLaneCaptureIdentity(
            std::uint64_t &signature,
            const MoEOverlayMappedActivationDeviceLane &lane) noexcept
        {
            const auto mix = [&](std::uint64_t word) { mixPacketCaptureWord(signature, word); };
            mix(static_cast<std::uint64_t>(lane.device.type));
            mix(static_cast<std::uint64_t>(lane.device.ordinal));
            mix(static_cast<std::uint64_t>(lane.target_participant_id));
            mix(reinterpret_cast<std::uintptr_t>(lane.mapped_region.get()));
            mix(reinterpret_cast<std::uintptr_t>(lane.control_device));
            mix(reinterpret_cast<std::uintptr_t>(lane.grant_device));
            mix(reinterpret_cast<std::uintptr_t>(lane.shared_dispatch_hidden_rows_fp32));
            mix(lane.shared_dispatch_consumer_count);
            mix(static_cast<std::uint64_t>(lane.original_invocations.policy));
            mix(reinterpret_cast<std::uintptr_t>(lane.original_invocations.original_slots));
            mix(lane.original_invocations.original_slot_count);
            mix(lane.retained_stage_count);
            mix(lane.admission_signal_offset);
            for (const auto offset : lane.dispatch_signal_offsets)
                mix(offset);
            for (const auto offset : lane.return_signal_offsets)
                mix(offset);
            if (lane.control_host)
            {
                // This header is frozen by channel admission and is never part
                // of the device-owned request state reset between invocations.
                const auto &channel = lane.control_host->channel;
                mix(channel.channel_nonce);
                mix(channel.workspace_generation);
                mix(channel.stage_manifest_digest);
                mix(channel.graph_role_mask);
                mix(channel.return_role);
                mix(channel.prefill_wire_policy);
            }
        }

        /** @return Immutable MainPrefill wire encoding declared by the lane header. */
        MoEOverlayActivationPrefillWirePolicy lanePrefillWirePolicy(
            const MoEOverlayMappedActivationDeviceLane &lane) noexcept
        {
            if (!lane.control_host)
                return MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
            const auto raw_policy = lane.control_host->channel.prefill_wire_policy;
            return moeOverlayActivationPrefillWirePolicyValid(raw_policy)
                       ? static_cast<MoEOverlayActivationPrefillWirePolicy>(raw_policy)
                       : MoEOverlayActivationPrefillWirePolicy::FP32Canonical;
        }

        /**
         * @brief Upload one immutable trivially-copyable launch array before capture.
         *
         * INT32Tensor is used only as the canonical RAII allocation owner. The
         * packet ABI remains typed at both the host construction site and kernel
         * boundary; padding is cleared so tools never inspect indeterminate
         * setup bytes.
         */
        template <typename Launch>
        bool uploadPersistentLaunchArray(
            const std::vector<Launch> &launches,
            DeviceId device,
            void *stream,
            std::shared_ptr<MoEOverlayActivationBatchStorage> *storage,
            const char *role,
            const MoEOverlayActivationLaneBatchState& transaction)
        {
            static_assert(std::is_trivially_copyable_v<Launch>);
            static_assert(sizeof(Launch) % alignof(std::int32_t) == 0u);
            if (!storage || launches.empty() || !device.is_gpu() || !stream)
                return false;
            try
            {
                const std::size_t bytes = launches.size() * sizeof(Launch);
                const std::size_t words =
                    (bytes + sizeof(std::int32_t) - 1u) /
                    sizeof(std::int32_t);
                if (!*storage)
                {
                    *storage = std::make_shared<
                        MoEOverlayActivationBatchStorage>(
                        MoEOverlayActivationBatchStorage::Config{
                            .device = device,
                            .type = MoEOverlayGraphStorageType::Int32,
                            .shape = {words},
                            .immutable_input = true,
                            .identity = role ? role : "activation_launches",
                            .physical_memory_authority = transaction.memory(),
                            .context_resources = transaction.captureDependencies(),
                        });
                }
                return (*storage)->sizeBytes() == bytes &&
                       (*storage)->publishImmutableBytes(
                           launches.data(), bytes, stream);
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationPacketStages] Failed to prepare "
                          << role << " descriptor array: " << error.what());
                return false;
            }
        }

        /** @return Whether every lane is unique and has matching captured geometry. */
        bool validLaneTransaction(
            const std::vector<MoEOverlayMappedActivationDeviceLane> &lanes,
            DeviceId device,
            std::int32_t physical_rows,
            std::uint32_t stage_ordinal,
            std::int32_t model_layer_index,
            std::int32_t *d_model,
            std::int32_t *top_k) noexcept
        {
            if (lanes.empty() || physical_rows <= 0 || !d_model || !top_k)
                return false;
            std::unordered_set<std::int32_t> participants;
            *d_model = lanes.front().dispatch.d_model;
            *top_k = lanes.front().dispatch.top_k;
            for (const auto &lane : lanes)
            {
                if (!validLaneStage(
                        lane,
                        device,
                        physical_rows,
                        stage_ordinal,
                        model_layer_index) ||
                    lane.dispatch.d_model != *d_model ||
                    lane.returned.d_model != *d_model ||
                    lane.dispatch.top_k != *top_k ||
                    !participants.insert(lane.target_participant_id).second)
                {
                    return false;
                }
            }
            return *d_model > 0 && *top_k > 0;
        }

        /** @return Whether fused decode can publish all lanes in one kernel grid. */
        bool validOneRowLaneBatch(
            const std::vector<MoEOverlayMappedActivationDeviceLane> &lanes,
            DeviceId device,
            std::uint32_t stage_ordinal,
            std::int32_t model_layer_index,
            std::int32_t *d_model,
            std::int32_t *top_k) noexcept
        {
            if (lanes.size() < 2u ||
                !validLaneTransaction(
                    lanes,
                    device,
                    /*physical_rows=*/1,
                    stage_ordinal,
                    model_layer_index,
                    d_model,
                    top_k))
            {
                return false;
            }
            return std::all_of(
                lanes.begin(),
                lanes.end(),
                [](const MoEOverlayMappedActivationDeviceLane &lane)
                {
                    const auto payload = lane.dispatchPayload(
                        /*physical_rows=*/1);
                    return payload.valid() &&
                           payload.selection.usesCompactRows();
                });
        }

    } // namespace

    MoEOverlayActivationLaneBatchState::MoEOverlayActivationLaneBatchState(
        DeviceId device,
        std::vector<MoEOverlayMappedActivationDeviceLane> lanes,
        std::int32_t physical_rows,
        std::uint32_t stage_ordinal,
        std::int32_t model_layer_index,
        std::shared_ptr<PhysicalMemoryAuthority> physical_memory_authority)
        : physical_memory_authority_(std::move(physical_memory_authority)),
          device_(device),
          lanes_(std::move(lanes)),
          physical_rows_(physical_rows),
          stage_ordinal_(stage_ordinal),
          model_layer_index_(model_layer_index)
    {
        std::int32_t d_model = 0;
        std::int32_t top_k = 0;
        if (!validLaneTransaction(
                lanes_,
                device_,
                physical_rows_,
                stage_ordinal_,
                model_layer_index_,
                &d_model,
                &top_k))
        {
            throw std::invalid_argument(
                "MoE overlay activation lane transaction has inconsistent "
                "topology or captured geometry");
        }

        if(!physical_memory_authority_)
            throw std::invalid_argument("Activation Batch requires its original physical memory authority");
        lane_shared_dispatch_payload_groups_.assign(lanes_.size(), -1);
        for (std::size_t lane_index = 0u;
             lane_index < lanes_.size();
             ++lane_index)
        {
            const auto &lane = lanes_[lane_index];
            const auto payload = lane.dispatchPayload(physical_rows_);
            if (!payload.valid())
            {
                throw std::invalid_argument(
                    "MoE overlay activation lane produced an invalid payload view");
            }
            if (!payload.selection.usesSharedPhysicalRows())
            {
                continue;
            }

            const auto found = std::find_if(
                shared_dispatch_payload_groups_.begin(),
                shared_dispatch_payload_groups_.end(),
                [&](const SharedDispatchPayloadGroup &group)
                {
                    return group.mapped_region == lane.mapped_region.get() &&
                           group.destination_offset ==
                               lane.shared_dispatch_hidden_offset;
                });
            std::size_t group_index = 0u;
            if (found == shared_dispatch_payload_groups_.end())
            {
                group_index = shared_dispatch_payload_groups_.size();
                shared_dispatch_payload_groups_.push_back({
                    .mapped_region = lane.mapped_region.get(),
                    .destination_offset =
                        lane.shared_dispatch_hidden_offset,
                    .publisher_lane_index = lane_index,
                    .lane_count = 1u,
                });
            }
            else
            {
                group_index = static_cast<std::size_t>(
                    std::distance(
                        shared_dispatch_payload_groups_.begin(), found));
                ++shared_dispatch_payload_groups_[group_index].lane_count;
            }
            if (group_index > static_cast<std::size_t>(
                                  std::numeric_limits<std::int32_t>::max()))
            {
                throw std::length_error(
                    "MoE overlay shared dispatch group count exceeds the typed lane index");
            }
            lane_shared_dispatch_payload_groups_[lane_index] =
                static_cast<std::int32_t>(group_index);
        }
    }

    MoEOverlayActivationLaneBatchState::~MoEOverlayActivationLaneBatchState()
    {
        release();
    }

    const PreparedGPUContextUsePermit& MoEOverlayActivationLaneBatchState::originalContext()const
    {
        if(!original_context_)throw std::logic_error("Activation Batch lost its original context permit");
        return *original_context_;
    }

    std::int32_t MoEOverlayActivationLaneBatchState::dModel() const noexcept
    {
        return lanes_.empty() ? 0 : lanes_.front().dispatch.d_model;
    }

    std::int32_t MoEOverlayActivationLaneBatchState::topK() const noexcept
    {
        return lanes_.empty() ? 0 : lanes_.front().dispatch.top_k;
    }

    bool MoEOverlayActivationLaneBatchState::usesAsynchronousLanes() const noexcept
    {
        /* The one-row direct packet has a purpose-built topology grid. Every
         * other geometry needs a real fork so DMA and follower work can overlap
         * continuation-local expert execution. */
        if (physical_rows_ != 1)
            return true;
        return std::any_of(
            lanes_.begin(),
            lanes_.end(),
            [](const MoEOverlayMappedActivationDeviceLane &lane)
            {
                const auto payload = lane.dispatchPayload(
                    /*physical_rows=*/1);
                return !payload.valid() ||
                       !payload.selection.usesCompactRows();
            });
    }

    bool MoEOverlayActivationLaneBatchState::materializePersistentResources()
    {
        // Construction and workspace declarations remain purely declarative.
        // Only the existing cold graph-launch preparation may borrow the
        // admitted original worker or materialize native publication resources.
        if(!original_context_){
            auto original=GPUDeviceContextPool::instance().retainExistingPreparedContext(device_,physical_memory_authority_);
            auto resources=original.worker()->prepareBatchCaptureDependencies(0,0,original);
            original_context_=std::make_unique<PreparedGPUContextUsePermit>(std::move(original));
            capture_dependencies_=std::move(resources);
        }
        if (!usesAsynchronousLanes())
            return true;
        if (persistentResourcesReady())
            return true;

        const bool partial = event_backend_ || event_device_ordinal_ >= 0 ||
                             producer_ready_event_ || !lane_streams_.empty() ||
                             !admission_ready_events_.empty() ||
                             std::any_of(
                                 shared_dispatch_payload_groups_.begin(),
                                 shared_dispatch_payload_groups_.end(),
                                 [](const SharedDispatchPayloadGroup &group)
                                 { return group.ready_event != nullptr; });
        if (partial)
        {
            LOG_ERROR("[MoEOverlayActivationLaneBatchState] Refusing to repair a partial persistent resource set"
                      << " device=" << device_.toString()
                      << " layer=" << model_layer_index_
                      << " ordinal=" << stage_ordinal_);
            return false;
        }

        event_backend_ = getBackendFor(device_);
        if (!event_backend_)
        {
            LOG_ERROR("[MoEOverlayActivationLaneBatchState] Could not resolve backend for "
                      << device_.toString());
            release();
            return false;
        }
        try
        {
            event_device_ordinal_ = device_.gpu_ordinal();
            auto &gpu_ctx = *originalContext().worker();
            capture_dependencies_=gpu_ctx.prepareBatchCaptureDependencies(
                lanes_.size(),shared_dispatch_payload_groups_.size(),originalContext());
            lane_streams_.reserve(lanes_.size());
            for (std::size_t lane_index = 0u;
                 lane_index < lanes_.size();
                 ++lane_index)
            {
                /* Lane ordinals intentionally bound stream count across layers
                 * and graph families. Only outbound publication uses these
                 * streams; the mapped return timeline remains the one
                 * cross-executable completion authority. Use LatencyCritical
                 * priority so dispatch packing and follower doorbells preempt
                 * large local MoE compute grids immediately instead of starving
                 * remote peers behind full-SM local projections. */
                void *const lane_stream =
                    gpu_ctx.getOrCreateAdmittedAuxiliaryStream(
                        "moe_overlay_activation_lane:" +
                            std::to_string(lane_index),
                        GPUAuxiliaryStreamSchedulingClass::LatencyCritical,
                        originalContext());
                if (!lane_stream)
                {
                    throw std::runtime_error(
                        "could not create outbound lane stream");
                }
                lane_streams_.push_back(lane_stream);
                if (stage_ordinal_ == 0u)
                {
                    void *const event = capture_dependencies_->admission(lane_index);
                    if (!event)
                        throw std::runtime_error(
                            "could not create lane epoch-admission event");
                    admission_ready_events_.push_back(event);
                }
            }
            producer_ready_event_ = capture_dependencies_->producer();
            if (!producer_ready_event_)
            {
                throw std::runtime_error(
                    "could not create main-to-lane fork event");
            }
            for (std::size_t index=0;index<shared_dispatch_payload_groups_.size();++index)
            {
                auto& group=shared_dispatch_payload_groups_[index];
                group.ready_event = capture_dependencies_->shared(index);
                if (!group.ready_event)
                {
                    throw std::runtime_error(
                        "could not create shared dispatch publication event");
                }
            }
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[MoEOverlayActivationLaneBatchState] Persistent resource materialization failed: "
                      << error.what());
            release();
            return false;
        }
        return persistentResourcesReady();
    }

    bool MoEOverlayActivationLaneBatchState::persistentResourcesReady() const noexcept
    {
        if (!usesAsynchronousLanes())
            return true;
        return event_backend_ && event_device_ordinal_ >= 0 &&
               producer_ready_event_ &&
               lane_streams_.size() == lanes_.size() &&
               admission_ready_events_.size() ==
                   (stage_ordinal_ == 0u ? lanes_.size() : 0u) &&
               std::all_of(admission_ready_events_.begin(),
                           admission_ready_events_.end(),
                           [](const void *event) { return event != nullptr; }) &&
               lane_shared_dispatch_payload_groups_.size() == lanes_.size() &&
               std::all_of(
                   lane_streams_.begin(),
                   lane_streams_.end(),
                   [](const void *stream) { return stream != nullptr; }) &&
               std::all_of(
                   shared_dispatch_payload_groups_.begin(),
                   shared_dispatch_payload_groups_.end(),
                   [](const SharedDispatchPayloadGroup &group)
                   { return group.ready_event != nullptr; });
    }

    void MoEOverlayActivationLaneBatchState::release()
    {
        // These are context-owned internal capture edges. Native recording
        // borrowed them only through the stage/capture interval; retained
        // parents keep their DAG, not a live event lease or creator population.
        producer_ready_event_ = nullptr;
        for (auto &group : shared_dispatch_payload_groups_)group.ready_event = nullptr;
        lane_streams_.clear();admission_ready_events_.clear();
        capture_dependencies_.reset();
        event_backend_ = nullptr;event_device_ordinal_ = -1;
    }

    void *MoEOverlayActivationLaneBatchState::laneStream(
        std::size_t index) const
    {
        if (index >= lane_streams_.size())
            throw std::out_of_range("MoE overlay activation lane stream index");
        return lane_streams_[index];
    }

    bool MoEOverlayActivationLaneBatchState::publishEpochAdmission(
        std::size_t index)
    {
        if (stage_ordinal_ != 0u)
            return true;
        if (!persistentResourcesReady() || index >= admission_ready_events_.size())
            return false;
        return GPUDeviceContextPool::instance().getContext(device_)
            .recordEventChecked(admission_ready_events_[index], laneStream(index));
    }

    bool MoEOverlayActivationLaneBatchState::joinEpochAdmissions(void *stream)
    {
        if (!stream)
            return false;
        if (stage_ordinal_ != 0u)
            return true;
        if (!persistentResourcesReady())
            return false;
        auto &context = GPUDeviceContextPool::instance().getContext(device_);
        for (void *const event : admission_ready_events_)
            if (!context.waitEventChecked(event, stream))
                return false;
        return true;
    }

    bool MoEOverlayActivationLaneBatchState::laneUsesSharedDispatchPayload(
        std::size_t index) const
    {
        if (index >= lane_shared_dispatch_payload_groups_.size())
            throw std::out_of_range("MoE overlay shared dispatch lane index");
        return lane_shared_dispatch_payload_groups_[index] >= 0;
    }

    bool MoEOverlayActivationLaneBatchState::
        lanePublishesSharedDispatchPayload(std::size_t index) const
    {
        if (!laneUsesSharedDispatchPayload(index))
            return false;
        const auto group_index = static_cast<std::size_t>(
            lane_shared_dispatch_payload_groups_[index]);
        return shared_dispatch_payload_groups_[group_index]
                   .publisher_lane_index == index;
    }

    std::size_t MoEOverlayActivationLaneBatchState::
        sharedDispatchPayloadLaneCount(std::size_t index) const
    {
        if (!laneUsesSharedDispatchPayload(index))
        {
            throw std::logic_error(
                "MoE overlay compact lane has no shared dispatch group");
        }
        return shared_dispatch_payload_groups_[static_cast<std::size_t>(
                   lane_shared_dispatch_payload_groups_[index])]
            .lane_count;
    }

    void *MoEOverlayActivationLaneBatchState::
        sharedDispatchPayloadReadyEvent(std::size_t index) const
    {
        if (!laneUsesSharedDispatchPayload(index))
        {
            throw std::logic_error(
                "MoE overlay compact lane has no shared dispatch event");
        }
        void *const event =
            shared_dispatch_payload_groups_[static_cast<std::size_t>(
                lane_shared_dispatch_payload_groups_[index])]
                .ready_event;
        if (!event)
        {
            throw std::logic_error(
                "MoE overlay shared dispatch event is not materialized");
        }
        return event;
    }

    MoEOverlayActivationDispatchPackStage::
        MoEOverlayActivationDispatchPackStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          moe_kernel_(KernelFactory::createMoEKernel(params_.device_id))
    {
    }

    MoEOverlayActivationDispatchPackStage::
        ~MoEOverlayActivationDispatchPackStage() = default;

    bool MoEOverlayActivationDispatchPackStage::hasStaticContract() const noexcept
    {
        std::size_t hidden_elements = 0u;
        std::size_t route_elements = 0u;
        return validLaneStage(params_.lane, params_.device_id, params_.physical_rows,
                              params_.stage_ordinal, params_.model_layer_index) &&
               params_.lane.target_participant_id >= 0 && params_.placement.valid() &&
               validJointDispatchTarget(params_.joint_route_target, params_.lane,
                                        params_.placement.expert_count,
                                        params_.model_layer_index) &&
               checkedElements(params_.physical_rows, params_.lane.dispatch.d_model,
                               &hidden_elements) &&
               checkedElements(params_.physical_rows, params_.lane.dispatch.top_k,
                               &route_elements) &&
               isFP32Capacity(params_.hidden, hidden_elements) &&
               isFP32Capacity(params_.routing_indices, route_elements) &&
               isFP32Capacity(params_.routing_weights, route_elements) &&
               params_.lane.dispatch.row_capacity >=
                   static_cast<std::size_t>(params_.physical_rows) &&
               params_.lane.dispatch.entry_capacity >= route_elements && moe_kernel_;
    }

    bool MoEOverlayActivationDispatchPackStage::hasFixedContract() const noexcept
    {
        return hasStaticContract() &&
               (!params_.lane.dispatchPayload(params_.physical_rows).requiresBulkPublication() ||
                params_.lane.shared_dispatch_consumer_count==1u) && params_.hidden->gpu_data_ptr() &&
               params_.routing_indices->gpu_data_ptr() &&
               params_.routing_weights->gpu_data_ptr();
    }

    bool MoEOverlayActivationDispatchPackStage::execute(IDeviceContext *ctx)
    {
        if (early_route_publication_)
            return early_route_publication_->recordConsumer(requireGPUStream(), [&] { return executePacket(ctx); });
        return executePacket(ctx);
    }

    /** @copydoc MoEOverlayActivationDispatchPackStage::bindEarlyRoutePublication */
    void MoEOverlayActivationDispatchPackStage::bindEarlyRoutePublication(
        std::shared_ptr<IEarlyPacketPublication> publication, const int32_t* live_rows)
    {
        if (!params_.device_id.is_gpu() || params_.physical_rows != 1 || !publication || early_route_publication_ ||
            (params_.active_row_count_device && params_.active_row_count_device != live_rows))
            throw std::invalid_argument("Early route publication requires the original single-row GPU activation packet");
        params_.active_row_count_device = live_rows;
        early_route_publication_ = std::move(publication);
    }

    /** @copydoc MoEOverlayActivationDispatchPackStage::executePacket */
    bool MoEOverlayActivationDispatchPackStage::executePacket(IDeviceContext *ctx)
    {
        if (!validateExecutionContext(ctx, params_.device_id, name().c_str()) ||
            !hasFixedContract())
        {
            LOG_ERROR("[MoEOverlayActivationDispatchPackStage] Invalid fixed launch contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }
        void *const stream = requireGPUStream();
        std::size_t payload_bytes = 0u;
        const auto payload =
            params_.lane.dispatchPayload(params_.physical_rows);
        if (!payload.valid())
            return false;
        if (!fixedPayloadBytes(
                params_.lane, params_.physical_rows, &payload_bytes))
        {
            return false;
        }

        if (!beginOriginalInvocationIfFirstStage(
                *moe_kernel_, params_.lane, params_.physical_rows,
                params_.stage_ordinal, stream, grant_initialization_joined_))
            return false;

        /* Transaction zero may not enter packet arithmetic until the scheduler
         * has armed this exact lane generation. This node becomes part of the
         * same full endpoint graph as every following dispatch/return edge. */
        if (!waitForAdmissionIfFirstStage(
                params_.lane,
                params_.stage_ordinal,
                stream,
                grant_initialization_joined_,
                "continuation admission"))
        {
            return false;
        }

        const MoEOverlayActivationDispatchPackLaunch launch{
            .hidden_rows_fp32 = static_cast<const float *>(params_.hidden->gpu_data_ptr()),
            .route_expert_ids_fp32 =
                static_cast<const float *>(params_.routing_indices->gpu_data_ptr()),
            .route_weights = static_cast<const float *>(params_.routing_weights->gpu_data_ptr()),
            .placement = params_.placement,
            .joint_route_target = params_.joint_route_target,
            .active_row_count_device = params_.active_row_count_device,
            .packet = payload.packet,
            .hidden_payload_layout = payload.selection.layout,
            .control = params_.lane.control_device,
            .grant = params_.lane.grant_device,
            .target_participant_id = params_.lane.target_participant_id,
            .original_invocations = params_.lane.original_invocations,
            .retained_stage_count = params_.lane.retained_stage_count,
            .physical_rows = params_.physical_rows,
            .stage_ordinal = params_.stage_ordinal,
            .model_layer_index = params_.model_layer_index,
            .shared_row_writer = payload.requiresBulkPublication(),
            .prefill_wire_policy = lanePrefillWirePolicy(params_.lane),
        };
        const std::uint32_t bank =
            moeOverlayActivationBufferIndex(params_.stage_ordinal);
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(params_.stage_ordinal));

        /* A one-row direct packet is small enough for one cooperative block.
         * Let that block perform the final system release so packet production
         * and publication become one captured graph node. */
        if (useSingleRowDirectPacket(payload))
        {
            MoEOverlayActivationTimelinePublishDeviceBinding publication;
            if (!bindKernelTimelinePublication(
                    params_.lane,
                    params_.lane.dispatch_signal_offsets[bank],
                    timeline,
                    &publication,
                    "dispatch"))
            {
                return false;
            }
            const MoEOverlayActivationSingleRowDispatchPackLaunch packet{
                .packet = launch, .publication = publication,
            };
            // Always use the fused 1-CTA direct kernel even when early_route_publication_
            // overlaps dispatch with sharedDown: it occupies only 1 SM (~4 us) vs ~33 us
            // for a CUDA Graph conditional + Copy-Engine DMA node.
            return moe_kernel_->packSingleRowMoEOverlayActivationDispatch(packetLaunchContext(stream), packet);
        }

        if (!moe_kernel_->packMoEOverlayActivationDispatch(
                packetLaunchContext(stream), launch))
        {
            return false;
        }
        /* Metadata, compact row tables, and useful shared-row GPU stores all
         * precede this one release edge on the exact capture stream. */
        return publishMappedTimeline(
            params_.lane,
            params_.lane.dispatch_signal_offsets[bank],
            timeline,
            stream,
            "dispatch");
    }

    std::uint64_t MoEOverlayActivationDispatchPackStage::graphCaptureVariantSignature() const
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(type()));
        mixPacketCaptureWord(signature, 1u); // Scalar lane launch.
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.physical_rows));
        mixPacketCaptureWord(signature, params_.stage_ordinal);
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.model_layer_index));
        mixPacketLaneCaptureIdentity(signature, params_.lane);
        return signature ? signature : 1u;
    }

    ComputeStageType MoEOverlayActivationDispatchPackStage::type() const
    {
        return ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK;
    }

    std::string MoEOverlayActivationDispatchPackStage::name() const
    {
        return "moe_overlay_activation_dispatch_pack";
    }

    bool MoEOverlayActivationDispatchPackStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return isGPUBackend(backend);
    }

    bool MoEOverlayActivationDispatchPackStage::isGraphCapturable() const
    {
        return hasFixedContract();
    }

    bool MoEOverlayActivationDispatchPackStage::
        supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchPackStage::
        supportsLazyPrefillGraphCapturePreflight() const
    {
        /* BufferArena publishes the final tensor addresses after cold
         * preflight. The lane, placement banks, and launch geometry are
         * already immutable and are the only facts needed at this boundary. */
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchPackStage::
        supportsPaddedPrefillGraphCapturePreflight() const
    {
        return hasStaticContract() &&
               supportsPaddedPrefillRealLengthContract();
    }

    bool MoEOverlayActivationDispatchPackStage::
        supportsPaddedPrefillRealLengthContract() const
    {
        return params_.active_row_count_device != nullptr;
    }

    bool MoEOverlayActivationDispatchPackStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!validateCaptureContext(
                ctx, params_.device_id, stream,
                "MoEOverlayActivationDispatchPackStage"))
        {
            return false;
        }
        setGPUStream(stream);
#ifdef HAVE_CUDA
        if (early_route_publication_)
        {
            const auto payload = params_.lane.dispatchPayload(params_.physical_rows);
            if (!useSingleRowDirectPacket(payload))
                throw std::logic_error("CUDA early route requires an admitted one-row mapped dispatch");
        }
#endif
        grant_initialization_joined_ =
            params_.stage_ordinal != 0u ||
            joinGrantInitialization(
                params_.lane,
                stream,
                "continuation capture preparation");
        return grant_initialization_joined_ && hasFixedContract();
    }

    GraphLaunchPreparationPolicy
    MoEOverlayActivationDispatchPackStage::graphLaunchPreparationPolicy() const
    {
        return supportsGraphCaptureAfterLaunchPreparation()
                   ? GraphLaunchPreparationPolicy::CaptureOnly
                   : GraphLaunchPreparationPolicy::None;
    }

    StageBufferContract
    MoEOverlayActivationDispatchPackStage::bufferContract() const
    {
        auto contract = StageBufferContract::build();
        if (params_.hidden_buffer_id)
            contract.addInput(*params_.hidden_buffer_id, "FP32");
        if (params_.routing_indices_buffer_id)
            contract.addInput(*params_.routing_indices_buffer_id, "FP32");
        if (params_.routing_weights_buffer_id)
            contract.addInput(*params_.routing_weights_buffer_id, "FP32");
        return contract;
    }

    StageBufferRequirements
    MoEOverlayActivationDispatchPackStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        addInputRequirement(requirements, "hidden", params_.hidden);
        addInputRequirement(
            requirements, "routing_indices", params_.routing_indices);
        addInputRequirement(
            requirements, "routing_weights", params_.routing_weights);
        return requirements;
    }

    std::string MoEOverlayActivationDispatchPackStage::
        graphCaptureReadinessDebugString() const
    {
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer=" << params_.model_layer_index
            << " ordinal=" << params_.stage_ordinal
            << " rows=" << params_.physical_rows
            << " lane=" << (params_.lane.valid() ? "valid" : "invalid")
            << " hidden=" << (params_.hidden ? "present" : "missing")
            << " routing_indices="
            << (params_.routing_indices ? "present" : "missing")
            << " routing_weights="
            << (params_.routing_weights ? "present" : "missing")
            << " placement_banks="
            << (params_.placement.banks[0].valid() &&
                        params_.placement.banks[1].valid()
                    ? "present"
                    : "missing")
            << " placement_ticket="
            << (params_.placement.ticket ? "present" : "missing")
            << " placement_status="
            << (params_.placement.status ? "present" : "missing")
            << " experts=" << params_.placement.expert_count
            << " device_storage="
            << (hasFixedContract() ? "ready" : "unbound");
        return out.str();
    }

    StageDumpInfo MoEOverlayActivationDispatchPackStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.hidden)
        {
            info.addInput(
                "hidden",
                params_.hidden,
                static_cast<std::size_t>(params_.physical_rows),
                static_cast<std::size_t>(params_.lane.dispatch.d_model));
        }
        if (params_.routing_weights)
        {
            info.addInput(
                "routing_weights",
                params_.routing_weights,
                static_cast<std::size_t>(params_.physical_rows),
                static_cast<std::size_t>(params_.lane.dispatch.top_k));
        }
        if (params_.routing_indices)
        {
            info.addInput(
                "routing_indices",
                params_.routing_indices,
                static_cast<std::size_t>(params_.physical_rows),
                static_cast<std::size_t>(params_.lane.dispatch.top_k));
        }
        info.addScalarInt("target_participant", params_.lane.target_participant_id)
            .addScalarInt("layer", params_.model_layer_index)
            .addScalarInt("stage_ordinal", static_cast<int>(params_.stage_ordinal));
        return info;
    }

    MoEOverlayActivationDispatchConsumeStage::
        MoEOverlayActivationDispatchConsumeStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          moe_kernel_(KernelFactory::createMoEKernel(params_.device_id))
    {
    }

    MoEOverlayActivationDispatchConsumeStage::
        ~MoEOverlayActivationDispatchConsumeStage() = default;

    bool MoEOverlayActivationDispatchConsumeStage::hasStaticContract() const noexcept
    {
        std::size_t hidden_elements = 0u;
        std::size_t route_elements = 0u;
        return validLaneStage(
                   params_.lane,
                   params_.device_id,
                   params_.physical_rows,
                   params_.stage_ordinal,
                   params_.model_layer_index) &&
               params_.placement.valid() &&
               params_.active_row_count_device &&
               checkedElements(
                   params_.physical_rows,
                   params_.lane.dispatch.d_model,
                   &hidden_elements) &&
               checkedElements(
                   params_.physical_rows,
                   params_.lane.dispatch.top_k,
                   &route_elements) &&
               isFP32Capacity(params_.hidden, hidden_elements) &&
               isFP32Capacity(params_.routing_indices, route_elements) &&
               isFP32Capacity(params_.routing_weights, route_elements) &&
               params_.lane.dispatch.row_capacity >=
                   static_cast<std::size_t>(params_.physical_rows) &&
               moe_kernel_;
    }

    bool MoEOverlayActivationDispatchConsumeStage::hasFixedContract() const noexcept
    {
        return hasStaticContract() && params_.hidden->gpu_data_ptr() &&
               params_.routing_indices->gpu_data_ptr() &&
               params_.routing_weights->gpu_data_ptr();
    }

    bool MoEOverlayActivationDispatchConsumeStage::execute(IDeviceContext *ctx)
    {
        if (!validateExecutionContext(ctx, params_.device_id, name().c_str()) ||
            !hasFixedContract())
        {
            LOG_ERROR("[MoEOverlayActivationDispatchConsumeStage] Invalid fixed launch contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }
        void *const stream = requireGPUStream();
        std::size_t payload_bytes = 0u;
        const auto payload =
            params_.lane.dispatchPayload(params_.physical_rows);
        if (!payload.valid())
            return false;
        if (!fixedPayloadBytes(
                params_.lane, params_.physical_rows, &payload_bytes))
        {
            return false;
        }

        if (!waitForAdmissionIfFirstStage(
                params_.lane,
                params_.stage_ordinal,
                stream,
                grant_initialization_joined_,
                "follower admission"))
        {
            return false;
        }
        const std::uint32_t bank =
            moeOverlayActivationBufferIndex(params_.stage_ordinal);
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(params_.stage_ordinal));
        const MoEOverlayActivationDispatchConsumeLaunch launch{
            .packet = payload.packet,
            .placement = params_.placement,
            .hidden_payload_layout = payload.selection.layout,
            .control = params_.lane.control_device,
            .grant = params_.lane.grant_device,
            .hidden_rows_fp32 =
                static_cast<float *>(params_.hidden->gpu_data_ptr()),
            .routing_indices_fp32 = static_cast<float *>(
                params_.routing_indices->gpu_data_ptr()),
            .routing_weights_fp32 = static_cast<float *>(
                params_.routing_weights->gpu_data_ptr()),
            .active_row_count_device = params_.active_row_count_device,
            .physical_rows = params_.physical_rows,
            .stage_ordinal = params_.stage_ordinal,
            .model_layer_index = params_.model_layer_index,
            .prefill_wire_policy = lanePrefillWirePolicy(params_.lane),
        };

        bool launched = false;
        if (useSingleRowDirectPacket(payload))
        {
            MoEOverlayActivationTimelineWaitDeviceBinding acquire;
            if (!bindKernelTimelineWait(
                    params_.lane,
                    params_.lane.dispatch_signal_offsets[bank],
                    timeline,
                    &acquire,
                    "dispatch"))
            {
                return false;
            }
            const bool use_shared_single_row_hidden =
                params_.lane.shared_dispatch_hidden_rows_fp32 != nullptr &&
                params_.lane.shared_dispatch_consumer_count > 1u &&
                params_.lane.shared_dispatch_consumer_count <= 32u &&
                moeOverlayWirePolicyUsesSharedSingleRowHidden(lanePrefillWirePolicy(params_.lane));
            launched =
                moe_kernel_->consumeSingleRowMoEOverlayActivationDispatch(
                    packetLaunchContext(stream),
                    MoEOverlayActivationSingleRowDispatchConsumeLaunch{
                        .packet = launch,
                        .acquire = acquire,
                        .shared_hidden_rows_fp32 =
                            use_shared_single_row_hidden
                                ? params_.lane.shared_dispatch_hidden_rows_fp32
                                : nullptr,
                    });
        }
        else
        {
            if (!waitForMappedTimeline(
                    params_.lane,
                    params_.lane.dispatch_signal_offsets[bank],
                    timeline,
                    stream,
                    "dispatch"))
            {
                return false;
            }

            /* The release/acquire edge covers the one shared physical
             * activation publication. The materializer gathers selected rows
             * directly from the registered mapping without another copy. */
            launched = moe_kernel_->consumeMoEOverlayActivationDispatch(
                packetLaunchContext(stream), launch);
        }
        if (!launched)
        {
            return false;
        }

        /* The materialization kernel is the final producer for the hidden and
         * route tensors. Publish all three exact-stream edges for the following
         * real expert stage. */
        try
        {
            const auto execution = gpuExecution();
            execution.publish(params_.hidden);
            execution.publish(params_.routing_indices);
            execution.publish(params_.routing_weights);
            return true;
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoEOverlayActivationDispatchConsumeStage] Failed to publish mapped-packet follower tensors: "
                << error.what());
            return false;
        }
    }

    std::uint64_t MoEOverlayActivationDispatchConsumeStage::graphCaptureVariantSignature() const
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(type()));
        mixPacketCaptureWord(signature, 1u); // Scalar lane launch.
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.physical_rows));
        mixPacketCaptureWord(signature, params_.stage_ordinal);
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.model_layer_index));
        mixPacketLaneCaptureIdentity(signature, params_.lane);
        return signature ? signature : 1u;
    }

    ComputeStageType MoEOverlayActivationDispatchConsumeStage::type() const
    {
        return ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_CONSUME;
    }

    std::string MoEOverlayActivationDispatchConsumeStage::name() const
    {
        return "moe_overlay_activation_dispatch_consume";
    }

    bool MoEOverlayActivationDispatchConsumeStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return isGPUBackend(backend);
    }

    bool MoEOverlayActivationDispatchConsumeStage::isGraphCapturable() const
    {
        return hasFixedContract();
    }

    bool MoEOverlayActivationDispatchConsumeStage::
        supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchConsumeStage::
        supportsLazyPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchConsumeStage::
        supportsPaddedPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchConsumeStage::
        supportsPaddedPrefillRealLengthContract() const
    {
        /* The validated descriptor writes the compact live-row count before
         * the fixed-grid payload expansion clears all remaining rows. */
        return params_.active_row_count_device != nullptr;
    }

    bool MoEOverlayActivationDispatchConsumeStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!validateCaptureContext(
                ctx, params_.device_id, stream,
                "MoEOverlayActivationDispatchConsumeStage"))
        {
            return false;
        }
        setGPUStream(stream);
        grant_initialization_joined_ =
            params_.stage_ordinal != 0u ||
            joinGrantInitialization(
                params_.lane,
                stream,
                "follower capture preparation");
        return grant_initialization_joined_ && hasFixedContract();
    }

    GraphLaunchPreparationPolicy
    MoEOverlayActivationDispatchConsumeStage::graphLaunchPreparationPolicy() const
    {
        return supportsGraphCaptureAfterLaunchPreparation()
                   ? GraphLaunchPreparationPolicy::CaptureOnly
                   : GraphLaunchPreparationPolicy::None;
    }

    StageBufferContract
    MoEOverlayActivationDispatchConsumeStage::bufferContract() const
    {
        return StageBufferContract::build()
            .addOutput(params_.hidden_buffer_id, "FP32")
            .addOutput(params_.routing_indices_buffer_id, "FP32")
            .addOutput(params_.routing_weights_buffer_id, "FP32");
    }

    StageBufferRequirements
    MoEOverlayActivationDispatchConsumeStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        addOutputRequirement(requirements, "hidden", params_.hidden);
        addOutputRequirement(
            requirements, "routing_indices", params_.routing_indices);
        addOutputRequirement(
            requirements, "routing_weights", params_.routing_weights);
        return requirements;
    }

    std::string MoEOverlayActivationDispatchConsumeStage::
        graphCaptureReadinessDebugString() const
    {
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer=" << params_.model_layer_index
            << " ordinal=" << params_.stage_ordinal
            << " rows=" << params_.physical_rows
            << " lane=" << (params_.lane.valid() ? "valid" : "invalid")
            << " placement_banks="
            << (params_.placement.banks[0].valid() &&
                        params_.placement.banks[1].valid()
                    ? "present"
                    : "missing")
            << " placement_ticket="
            << (params_.placement.ticket ? "present" : "missing")
            << " placement_status="
            << (params_.placement.status ? "present" : "missing")
            << " experts=" << params_.placement.expert_count
            << " active_rows="
            << (params_.active_row_count_device ? "present" : "missing")
            << " destinations="
            << (params_.hidden && params_.routing_indices &&
                        params_.routing_weights
                    ? "present"
                    : "missing")
            << " device_storage="
            << (hasFixedContract() ? "ready" : "unbound");
        return out.str();
    }

    StageDumpInfo MoEOverlayActivationDispatchConsumeStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.hidden)
        {
            info.addOutput(
                "hidden",
                params_.hidden,
                static_cast<std::size_t>(params_.physical_rows),
                static_cast<std::size_t>(params_.lane.dispatch.d_model));
        }
        if (params_.routing_indices)
        {
            info.addOutput(
                "routing_indices",
                params_.routing_indices,
                static_cast<std::size_t>(params_.physical_rows),
                static_cast<std::size_t>(params_.lane.dispatch.top_k));
        }
        if (params_.routing_weights)
        {
            info.addOutput(
                "routing_weights",
                params_.routing_weights,
                static_cast<std::size_t>(params_.physical_rows),
                static_cast<std::size_t>(params_.lane.dispatch.top_k));
        }
        info.addScalarInt("layer", params_.model_layer_index)
            .addScalarInt("stage_ordinal", static_cast<int>(params_.stage_ordinal));
        return info;
    }

    MoEOverlayActivationReturnPackStage::MoEOverlayActivationReturnPackStage(
        Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          moe_kernel_(KernelFactory::createMoEKernel(params_.device_id))
    {
    }

    MoEOverlayActivationReturnPackStage::~MoEOverlayActivationReturnPackStage() =
        default;

    bool MoEOverlayActivationReturnPackStage::hasStaticContract() const noexcept
    {
        std::size_t route_elements = 0u;
        return validLaneStage(
                   params_.lane,
                   params_.device_id,
                   params_.physical_rows,
                   params_.stage_ordinal,
                   params_.model_layer_index) &&
               params_.lane.dispatch.d_model == params_.lane.returned.d_model &&
               checkedCanonicalRouteElements(
                   params_.physical_rows,
                   params_.lane.dispatch.top_k,
                   params_.lane.returned.d_model,
                   &route_elements) &&
               isFP32Capacity(
                   params_.local_canonical_route_contributions,
                   route_elements) &&
               moe_kernel_;
    }

    bool MoEOverlayActivationReturnPackStage::hasFixedContract() const noexcept
    {
        return hasStaticContract() &&
               params_.local_canonical_route_contributions->gpu_data_ptr();
    }

    bool MoEOverlayActivationReturnPackStage::execute(IDeviceContext *ctx)
    {
        if (!validateExecutionContext(ctx, params_.device_id, name().c_str()) ||
            !hasFixedContract())
        {
            LOG_ERROR("[MoEOverlayActivationReturnPackStage] Invalid fixed launch contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }
        void *const stream = requireGPUStream();
        std::size_t payload_bytes = 0u;
        const auto payload =
            params_.lane.dispatchPayload(params_.physical_rows);
        if (!payload.valid())
            return false;
        if (!fixedPayloadBytes(
                params_.lane, params_.physical_rows, &payload_bytes))
            return false;

        const MoEOverlayActivationReturnPackLaunch launch{
            .local_canonical_route_contributions_fp32 =
                static_cast<const float *>(
                    params_.local_canonical_route_contributions->gpu_data_ptr()),
            .dispatch = payload.packet,
            .returned = params_.lane.returned,
            .control = params_.lane.control_device,
            .grant = params_.lane.grant_device,
            .original_invocations = params_.lane.original_invocations,
            .retained_stage_count = params_.lane.retained_stage_count,
            .physical_rows = params_.physical_rows,
            .stage_ordinal = params_.stage_ordinal,
            .model_layer_index = params_.model_layer_index,
            .prefill_wire_policy = lanePrefillWirePolicy(params_.lane),
        };
        const std::uint32_t bank =
            moeOverlayActivationBufferIndex(params_.stage_ordinal);
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(params_.stage_ordinal));
        if (useSingleRowDirectPacket(payload))
        {
            MoEOverlayActivationTimelinePublishDeviceBinding publication;
            if (!bindKernelTimelinePublication(
                    params_.lane,
                    params_.lane.return_signal_offsets[bank],
                    timeline,
                    &publication,
                    "return"))
            {
                return false;
            }
            if (!moe_kernel_->packSingleRowMoEOverlayActivationReturn(
                    packetLaunchContext(stream),
                    MoEOverlayActivationSingleRowReturnPackLaunch{
                        .packet = launch,
                        .publication = publication,
                    }))
                return false;
            return retireOriginalInvocationIfFinalStage(
                *moe_kernel_, params_.lane, MoEOverlayActivationEndpoint::Follower,
                params_.physical_rows, params_.stage_ordinal, stream);
        }

        if (!moe_kernel_->packMoEOverlayActivationReturn(
                packetLaunchContext(stream), launch))
        {
            return false;
        }

        if (!publishMappedTimeline(
                params_.lane,
                params_.lane.return_signal_offsets[bank],
                timeline,
                stream,
                "return"))
            return false;
        return retireOriginalInvocationIfFinalStage(
            *moe_kernel_, params_.lane, MoEOverlayActivationEndpoint::Follower,
            params_.physical_rows, params_.stage_ordinal, stream);
    }

    std::uint64_t MoEOverlayActivationReturnPackStage::graphCaptureVariantSignature() const
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(type()));
        mixPacketCaptureWord(signature, 1u); // Scalar lane launch.
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.physical_rows));
        mixPacketCaptureWord(signature, params_.stage_ordinal);
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.model_layer_index));
        mixPacketLaneCaptureIdentity(signature, params_.lane);
        return signature ? signature : 1u;
    }

    ComputeStageType MoEOverlayActivationReturnPackStage::type() const
    {
        return ComputeStageType::MOE_OVERLAY_ACTIVATION_RETURN_PACK;
    }

    std::string MoEOverlayActivationReturnPackStage::name() const
    {
        return "moe_overlay_activation_return_pack";
    }

    bool MoEOverlayActivationReturnPackStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return isGPUBackend(backend);
    }

    bool MoEOverlayActivationReturnPackStage::isGraphCapturable() const
    {
        return hasFixedContract();
    }

    bool MoEOverlayActivationReturnPackStage::
        supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnPackStage::
        supportsLazyPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnPackStage::
        supportsPaddedPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnPackStage::
        supportsPaddedPrefillRealLengthContract() const
    {
        /* The preceding dispatch descriptor is the sole row-count authority;
         * return metadata and payload copy exactly that compact prefix. */
        return true;
    }

    bool MoEOverlayActivationReturnPackStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!validateCaptureContext(
                ctx, params_.device_id, stream,
                "MoEOverlayActivationReturnPackStage"))
        {
            return false;
        }
        setGPUStream(stream);
        return hasFixedContract();
    }

    GraphLaunchPreparationPolicy
    MoEOverlayActivationReturnPackStage::graphLaunchPreparationPolicy() const
    {
        return supportsGraphCaptureAfterLaunchPreparation()
                   ? GraphLaunchPreparationPolicy::CaptureOnly
                   : GraphLaunchPreparationPolicy::None;
    }

    StageBufferContract
    MoEOverlayActivationReturnPackStage::bufferContract() const
    {
        return StageBufferContract::build().addInput(
            params_.local_canonical_route_contributions_buffer_id, "FP32");
    }

    StageBufferRequirements
    MoEOverlayActivationReturnPackStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        addInputRequirement(
            requirements,
            "local_canonical_route_contributions",
            params_.local_canonical_route_contributions);
        return requirements;
    }

    std::string MoEOverlayActivationReturnPackStage::
        graphCaptureReadinessDebugString() const
    {
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer=" << params_.model_layer_index
            << " ordinal=" << params_.stage_ordinal
            << " rows=" << params_.physical_rows
            << " lane=" << (params_.lane.valid() ? "valid" : "invalid")
            << " canonical_routes="
            << (params_.local_canonical_route_contributions
                    ? "present"
                    : "missing")
            << " device_storage="
            << (hasFixedContract() ? "ready" : "unbound");
        return out.str();
    }

    StageDumpInfo MoEOverlayActivationReturnPackStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.local_canonical_route_contributions)
        {
            info.addInput(
                "local_canonical_route_contributions",
                params_.local_canonical_route_contributions,
                static_cast<std::size_t>(params_.physical_rows) *
                    static_cast<std::size_t>(params_.lane.dispatch.top_k),
                static_cast<std::size_t>(params_.lane.returned.d_model));
        }
        info.addScalarInt("layer", params_.model_layer_index)
            .addScalarInt("stage_ordinal", static_cast<int>(params_.stage_ordinal));
        return info;
    }

    MoEOverlayActivationReturnConsumeStage::
        MoEOverlayActivationReturnConsumeStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          moe_kernel_(KernelFactory::createMoEKernel(params_.device_id))
    {
    }

    MoEOverlayActivationReturnConsumeStage::
        ~MoEOverlayActivationReturnConsumeStage() = default;

    bool MoEOverlayActivationReturnConsumeStage::hasStaticContract() const noexcept
    {
        std::size_t route_elements = 0u;
        return validLaneStage(
                   params_.lane,
                   params_.device_id,
                   params_.physical_rows,
                   params_.stage_ordinal,
                   params_.model_layer_index) &&
               params_.lane.dispatch.d_model == params_.lane.returned.d_model &&
               checkedCanonicalRouteElements(
                   params_.physical_rows,
                   params_.lane.dispatch.top_k,
                   params_.lane.returned.d_model,
                   &route_elements) &&
               isFP32Capacity(
                   params_.canonical_route_contributions,
                   route_elements) &&
               moe_kernel_;
    }

    bool MoEOverlayActivationReturnConsumeStage::hasFixedContract() const noexcept
    {
        return hasStaticContract() &&
               params_.canonical_route_contributions->gpu_data_ptr();
    }

    bool MoEOverlayActivationReturnConsumeStage::execute(IDeviceContext *ctx)
    {
        if (!validateExecutionContext(ctx, params_.device_id, name().c_str()) ||
            !hasFixedContract())
        {
            LOG_ERROR("[MoEOverlayActivationReturnConsumeStage] Invalid fixed launch contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }
        void *const stream = requireGPUStream();
        std::size_t payload_bytes = 0u;
        const auto payload =
            params_.lane.dispatchPayload(params_.physical_rows);
        if (!payload.valid())
            return false;
        if (!fixedPayloadBytes(
                params_.lane, params_.physical_rows, &payload_bytes))
        {
            return false;
        }

        const std::uint32_t bank =
            moeOverlayActivationBufferIndex(params_.stage_ordinal);
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(params_.stage_ordinal));
        const MoEOverlayActivationReturnConsumeLaunch launch{
            .dispatch = payload.packet,
            .returned = params_.lane.returned,
            .control = params_.lane.control_device,
            .grant = params_.lane.grant_device,
            .canonical_route_contributions_fp32 = static_cast<float *>(
                params_.canonical_route_contributions->gpu_data_ptr()),
            .original_invocations = params_.lane.original_invocations,
            .retained_stage_count = params_.lane.retained_stage_count,
            .physical_rows = params_.physical_rows,
            .stage_ordinal = params_.stage_ordinal,
            .model_layer_index = params_.model_layer_index,
            .prefill_wire_policy = lanePrefillWirePolicy(params_.lane),
        };

        bool launched = false;
        if (useSingleRowDirectPacket(payload))
        {
            MoEOverlayActivationTimelineWaitDeviceBinding acquire;
            if (!bindKernelTimelineWait(
                    params_.lane,
                    params_.lane.return_signal_offsets[bank],
                    timeline,
                    &acquire,
                    "return"))
            {
                return false;
            }
            launched =
                moe_kernel_->consumeSingleRowMoEOverlayActivationReturn(
                    packetLaunchContext(stream),
                    MoEOverlayActivationSingleRowReturnConsumeLaunch{
                        .packet = launch,
                        .acquire = acquire,
                    });
        }
        else
        {
            if (!waitForMappedTimeline(
                    params_.lane,
                    params_.lane.return_signal_offsets[bank],
                    timeline,
                    stream,
                    "return"))
            {
                return false;
            }

            launched = moe_kernel_->consumeMoEOverlayActivationReturn(
                packetLaunchContext(stream), launch);
        }
        if (!launched)
        {
            return false;
        }
        try
        {
            gpuExecution().publish(params_.canonical_route_contributions);
            return retireOriginalInvocationIfFinalStage(
                *moe_kernel_, params_.lane, MoEOverlayActivationEndpoint::Continuation,
                params_.physical_rows, params_.stage_ordinal, stream);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoEOverlayActivationReturnConsumeStage] Failed to publish canonical route materialization: "
                << error.what());
            return false;
        }
    }

    std::uint64_t MoEOverlayActivationReturnConsumeStage::graphCaptureVariantSignature() const
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(type()));
        mixPacketCaptureWord(signature, 1u); // Scalar lane launch.
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.physical_rows));
        mixPacketCaptureWord(signature, params_.stage_ordinal);
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(params_.model_layer_index));
        mixPacketLaneCaptureIdentity(signature, params_.lane);
        return signature ? signature : 1u;
    }

    ComputeStageType MoEOverlayActivationReturnConsumeStage::type() const
    {
        return ComputeStageType::MOE_OVERLAY_ACTIVATION_RETURN_CONSUME;
    }

    std::string MoEOverlayActivationReturnConsumeStage::name() const
    {
        return "moe_overlay_activation_return_consume";
    }

    bool MoEOverlayActivationReturnConsumeStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return isGPUBackend(backend);
    }

    bool MoEOverlayActivationReturnConsumeStage::isGraphCapturable() const
    {
        return hasFixedContract();
    }

    bool MoEOverlayActivationReturnConsumeStage::
        supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnConsumeStage::
        supportsLazyPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnConsumeStage::
        supportsPaddedPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnConsumeStage::
        supportsPaddedPrefillRealLengthContract() const
    {
        /* Validated return row identities address only the real root rows; no
         * padded row is eligible for the deterministic accumulation kernel. */
        return true;
    }

    bool MoEOverlayActivationReturnConsumeStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!validateCaptureContext(
                ctx, params_.device_id, stream,
                "MoEOverlayActivationReturnConsumeStage"))
        {
            return false;
        }
        setGPUStream(stream);
        return hasFixedContract();
    }

    GraphLaunchPreparationPolicy
    MoEOverlayActivationReturnConsumeStage::graphLaunchPreparationPolicy() const
    {
        return supportsGraphCaptureAfterLaunchPreparation()
                   ? GraphLaunchPreparationPolicy::CaptureOnly
                   : GraphLaunchPreparationPolicy::None;
    }

    StageBufferContract
    MoEOverlayActivationReturnConsumeStage::bufferContract() const
    {
        return StageBufferContract::build().addInOut(
            params_.canonical_route_contributions_buffer_id, "FP32");
    }

    StageBufferRequirements
    MoEOverlayActivationReturnConsumeStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        addInoutRequirement(
            requirements,
            "canonical_route_contributions",
            params_.canonical_route_contributions);
        return requirements;
    }

    std::string MoEOverlayActivationReturnConsumeStage::
        graphCaptureReadinessDebugString() const
    {
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer=" << params_.model_layer_index
            << " ordinal=" << params_.stage_ordinal
            << " rows=" << params_.physical_rows
            << " lane=" << (params_.lane.valid() ? "valid" : "invalid")
            << " canonical_routes="
            << (params_.canonical_route_contributions
                    ? "present"
                    : "missing")
            << " device_storage="
            << (hasFixedContract() ? "ready" : "unbound");
        return out.str();
    }

    StageDumpInfo MoEOverlayActivationReturnConsumeStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.canonical_route_contributions)
        {
            info.addInput(
                    "canonical_route_contributions_before",
                    params_.canonical_route_contributions,
                    static_cast<std::size_t>(params_.physical_rows) *
                        static_cast<std::size_t>(params_.lane.dispatch.top_k),
                    static_cast<std::size_t>(params_.lane.returned.d_model))
                .addOutput(
                    "canonical_route_contributions_after",
                    params_.canonical_route_contributions,
                    static_cast<std::size_t>(params_.physical_rows) *
                        static_cast<std::size_t>(params_.lane.dispatch.top_k),
                    static_cast<std::size_t>(params_.lane.returned.d_model));
        }
        info.addScalarInt("layer", params_.model_layer_index)
            .addScalarInt("stage_ordinal", static_cast<int>(params_.stage_ordinal));
        return info;
    }

    MoEOverlayActivationDispatchPackBatchStage::
        MoEOverlayActivationDispatchPackBatchStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          moe_kernel_(KernelFactory::createMoEKernel(params_.device_id))
    {
    }

    MoEOverlayActivationDispatchPackBatchStage::
        ~MoEOverlayActivationDispatchPackBatchStage() = default;

    bool MoEOverlayActivationDispatchPackBatchStage::
        hasStaticContract() const noexcept
    {
        const auto *const transaction = params_.transaction.get();
        if (!transaction || transaction->device() != params_.device_id)
            return false;

        const auto &lanes = transaction->lanes();
        if (!params_.joint_route_targets.empty() &&
            params_.joint_route_targets.size() != lanes.size())
            return false;
        for (std::size_t lane = 0u; lane < lanes.size(); ++lane)
            if (!validJointDispatchTarget(jointTargetForLane(params_.joint_route_targets, lane),
                                          lanes[lane], params_.placement.expert_count,
                                          transaction->modelLayerIndex()))
                return false;
        std::int32_t d_model = 0;
        std::int32_t top_k = 0;
        std::size_t hidden_elements = 0u;
        std::size_t route_elements = 0u;
        const bool lane_contract =
            transaction->usesAsynchronousLanes()
                ? validLaneTransaction(
                      lanes,
                      params_.device_id,
                      transaction->physicalRows(),
                      transaction->stageOrdinal(),
                      transaction->modelLayerIndex(),
                      &d_model,
                      &top_k)
                : validOneRowLaneBatch(
                      lanes,
                      params_.device_id,
                      transaction->stageOrdinal(),
                      transaction->modelLayerIndex(),
                      &d_model,
                      &top_k);
        return lane_contract &&
               params_.placement.valid() &&
               checkedElements(
                   transaction->physicalRows(),
                   d_model,
                   &hidden_elements) &&
               checkedElements(
                   transaction->physicalRows(),
                   top_k,
                   &route_elements) &&
               isFP32Capacity(params_.hidden, hidden_elements) &&
               isFP32Capacity(params_.routing_indices, route_elements) &&
               isFP32Capacity(params_.routing_weights, route_elements) &&
               moe_kernel_;
    }

    bool MoEOverlayActivationDispatchPackBatchStage::
        hasFixedContract() const noexcept
    {
        if (!hasStaticContract() || !params_.hidden->gpu_data_ptr() ||
            !params_.routing_indices->gpu_data_ptr() ||
            !params_.routing_weights->gpu_data_ptr())
        {
            return false;
        }
        if (params_.transaction->usesAsynchronousLanes())
            return params_.transaction->persistentResourcesReady() && shared_row_groups_prepared_;
        return
               params_.routing_indices->gpu_data_ptr() &&
               params_.routing_weights->gpu_data_ptr() &&
               descriptor_storage_ && descriptor_storage_->deviceData();
    }

    bool MoEOverlayActivationDispatchPackBatchStage::prepareSharedRowGroups(void* stream)
    {
        if(!stream)return false;
        const auto& lanes=params_.transaction->lanes();
        if (shared_row_groups_prepared_)
            return true;
        for(std::size_t writer=0;writer<lanes.size();++writer) {
            if(!params_.transaction->lanePublishesSharedDispatchPayload(writer))continue;
            std::vector<MoEOverlaySharedDispatchTarget> members;
            for(std::size_t member=0;member<lanes.size();++member)
                if(lanes[member].mapped_region.get()==lanes[writer].mapped_region.get() &&
                   lanes[member].shared_dispatch_hidden_offset==lanes[writer].shared_dispatch_hidden_offset)
                    members.push_back({lanes[member].target_participant_id,
                                       jointTargetForLane(params_.joint_route_targets, member)});
            if (members.size() > std::numeric_limits<std::uint32_t>::max() ||
                !validateMoEOverlaySharedDispatchGroup(params_.placement.expert_count,
                                                       params_.transaction->modelLayerIndex(),
                                                       members) ||
                !lanes[writer].shared_dispatch_controls_device ||
                members.size() != lanes[writer].shared_dispatch_consumer_count ||
                members.size() != params_.transaction->sharedDispatchPayloadLaneCount(writer))
                return false;
        }
        shared_row_groups_prepared_ = true;
        return true;
    }

    bool MoEOverlayActivationDispatchPackBatchStage::prepareDescriptors(
        void *stream)
    {
        if (!params_.transaction ||
            params_.transaction->usesAsynchronousLanes())
        {
            return false;
        }
        const auto &lanes = params_.transaction->lanes();
        if (descriptor_storage_)
        {
            return descriptor_storage_->requireInput(stream) &&
                   descriptor_storage_->deviceData() != nullptr;
        }

        std::vector<MoEOverlayActivationSingleRowDispatchPackLaunch> launches;
        launches.reserve(lanes.size());
        const std::uint32_t bank =
            moeOverlayActivationBufferIndex(
                params_.transaction->stageOrdinal());
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(
                    params_.transaction->stageOrdinal()));
        for (std::size_t lane_index = 0u; lane_index < lanes.size(); ++lane_index)
        {
            const auto &lane = lanes[lane_index];
            const auto payload = lane.dispatchPayload(
                /*physical_rows=*/1);
            if (!payload.valid() ||
                !payload.selection.usesCompactRows())
            {
                return false;
            }
            MoEOverlayActivationTimelinePublishDeviceBinding publication;
            if (!bindKernelTimelinePublication(
                    lane,
                    lane.dispatch_signal_offsets[bank],
                    timeline,
                    &publication,
                    "dispatch batch"))
            {
                return false;
            }
            MoEOverlayActivationTimelineWaitDeviceBinding admission_wait{};
            if (params_.transaction->stageOrdinal() == 0u &&
                !bindKernelTimelineWait(
                    lane,
                    lane.admission_signal_offset,
                    kMoEOverlayActivationAdmissionTimeline,
                    &admission_wait,
                    "dispatch batch admission"))
            {
                return false;
            }
            const MoEOverlayActivationDispatchPackLaunch packet{
                .hidden_rows_fp32 = static_cast<const float *>(params_.hidden->gpu_data_ptr()),
                .route_expert_ids_fp32 =
                    static_cast<const float *>(params_.routing_indices->gpu_data_ptr()),
                .route_weights =
                    static_cast<const float *>(params_.routing_weights->gpu_data_ptr()),
                .placement = params_.placement,
                .joint_route_target = jointTargetForLane(params_.joint_route_targets, lane_index),
                .active_row_count_device = params_.active_row_count_device,
                .packet = payload.packet,
                .hidden_payload_layout = payload.selection.layout,
                .control = lane.control_device,
                .grant = lane.grant_device,
                .target_participant_id = lane.target_participant_id,
                .original_invocations = lane.original_invocations,
                .retained_stage_count = lane.retained_stage_count,
                .physical_rows = 1,
                .stage_ordinal = params_.transaction->stageOrdinal(),
                .model_layer_index = params_.transaction->modelLayerIndex(),
                .prefill_wire_policy = lanePrefillWirePolicy(lane),
            };
            MoEOverlayActivationSingleRowDispatchPackLaunch launch{
                .packet = packet,
                .publication = publication,
                .admission_wait = admission_wait,
            };
            if (!launch.valid())
                return false;
            launches.push_back(launch);
        }
        return uploadPersistentLaunchArray(
            launches,
            params_.device_id,
            stream,
            &descriptor_storage_,
            "one-row dispatch batch", *params_.transaction);
    }

    bool MoEOverlayActivationDispatchPackBatchStage::execute(IDeviceContext *ctx)
    {
        if (early_route_publication_)
            return early_route_publication_->recordConsumer(requireGPUStream(), [&] { return executePacket(ctx); });
        return executePacket(ctx);
    }

    /** @copydoc MoEOverlayActivationDispatchPackBatchStage::bindEarlyRoutePublication */
    void MoEOverlayActivationDispatchPackBatchStage::bindEarlyRoutePublication(
        std::shared_ptr<IEarlyPacketPublication> publication, const int32_t* live_rows)
    {
        if (!params_.device_id.is_gpu() || !params_.transaction || params_.transaction->physicalRows() != 1 ||
            !publication || early_route_publication_ ||
            (params_.active_row_count_device && params_.active_row_count_device != live_rows))
            throw std::invalid_argument("Early route publication requires the original single-row GPU activation batch");
        params_.active_row_count_device = live_rows;
        early_route_publication_ = std::move(publication);
    }

    /** @copydoc MoEOverlayActivationDispatchPackBatchStage::executePacket */
    bool MoEOverlayActivationDispatchPackBatchStage::executePacket(
        IDeviceContext *ctx)
    {
        if (!validateExecutionContext(ctx, params_.device_id, name().c_str()) ||
            !hasFixedContract())
        {
            LOG_ERROR("[MoEOverlayActivationDispatchPackBatchStage] Invalid fixed launch contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }
        void *const stream = requireGPUStream();
        auto &transaction = *params_.transaction;
        const auto &lanes = transaction.lanes();

        // Rearm every original lane on the base stream before the input fork.
        // Shared-row cohort validation must never see a mixture of old and new
        // admissions from independently scheduled auxiliary streams.
        for (const auto &lane : lanes)
            if (!beginOriginalInvocationIfFirstStage(
                    *moe_kernel_, lane, transaction.physicalRows(),
                    transaction.stageOrdinal(), stream, grant_initialization_joined_))
                return false;

        if (transaction.usesAsynchronousLanes())
        {
            try
            {
                auto &gpu_ctx =
                    GPUDeviceContextPool::instance().getContext(
                        params_.device_id);
                auto capture_borrow=gpu_ctx.acquireProjectionSubmission(
                    stream,GPUProjectionSubmissionKind::Eager,true);
                auto dependency_borrow=transaction.captureDependencies()->borrow(
                    lanes.size(),transaction.sharedDispatchPayloadGroupCount());
                const auto input_fork =
                    TransferEngine::instance().recordDeviceInputFork(
                        params_.hidden,
                        params_.device_id,
                        stream,
                        transaction.producerReadyEvent());

                const std::uint32_t bank =
                    moeOverlayActivationBufferIndex(
                        transaction.stageOrdinal());
                const std::uint64_t timeline =
                    moeOverlayActivationLeasedTimelineValue(
                        moeOverlayActivationBufferVisit(
                            transaction.stageOrdinal()));
                std::size_t logical_lane_payload_bytes = 0u;
                std::size_t physical_return_payload_bytes = 0u;
                for (std::size_t lane_index = 0u;
                     lane_index < lanes.size();
                     ++lane_index)
                {
                    const auto &lane = lanes[lane_index];
                    void *const lane_stream =
                        transaction.laneStream(lane_index);
                    const auto acquired_input =
                        TransferEngine::instance().acquireDeviceInputFork(
                            input_fork, lane_stream);
                    if (!waitForAdmissionIfFirstStage(
                            lane,
                            transaction.stageOrdinal(),
                            lane_stream,
                            grant_initialization_joined_,
                            "continuation asynchronous lane admission"))
                    {
                        return false;
                    }

                    std::size_t payload_bytes = 0u;
                    if (!fixedPayloadBytes(
                            lane,
                            transaction.physicalRows(),
                            &payload_bytes))
                    {
                        return false;
                    }
                    logical_lane_payload_bytes += payload_bytes;
                    const auto payload = lane.dispatchPayload(
                        transaction.physicalRows());
                    if (!payload.valid())
                        return false;
                    if(!acquired_input.valid() || !acquired_input.includesSource(params_.hidden) ||
                       acquired_input.device()!=params_.device_id || acquired_input.consumerStream()!=lane_stream)return false;
                    const bool group=transaction.lanePublishesSharedDispatchPayload(lane_index);
                    const MoEOverlayActivationDispatchPackLaunch launch{
                        .hidden_rows_fp32 =
                            static_cast<const float *>(params_.hidden->gpu_data_ptr()),
                        .route_expert_ids_fp32 =
                            static_cast<const float *>(params_.routing_indices->gpu_data_ptr()),
                        .route_weights =
                            static_cast<const float *>(params_.routing_weights->gpu_data_ptr()),
                        .placement = params_.placement,
                        .joint_route_target =
                            jointTargetForLane(params_.joint_route_targets, lane_index),
                        .active_row_count_device = params_.active_row_count_device,
                        .packet = payload.packet,
                        .hidden_payload_layout = payload.selection.layout,
                        .control = lane.control_device,
                        .grant = lane.grant_device,
                        .target_participant_id = lane.target_participant_id,
                        .original_invocations = lane.original_invocations,
                        .retained_stage_count = lane.retained_stage_count,
                        .physical_rows = transaction.physicalRows(),
                        .stage_ordinal = transaction.stageOrdinal(),
                        .model_layer_index = transaction.modelLayerIndex(),
                        .shared_row_controls =
                            group ? lane.shared_dispatch_controls_device : nullptr,
                        .shared_row_target_count =
                            group ? static_cast<std::uint32_t>(
                                        transaction.sharedDispatchPayloadLaneCount(lane_index))
                                  : 0u,
                        .shared_row_writer = group,
                        .prefill_wire_policy = lanePrefillWirePolicy(lane),
                    };
                    if (!moe_kernel_->packMoEOverlayActivationDispatch(
                            packetLaunchContext(lane_stream), launch) ||
                        !transaction.publishEpochAdmission(lane_index))
                    {
                        return false;
                    }
                    if (payload.requiresBulkPublication())
                    {
                        if (transaction.lanePublishesSharedDispatchPayload(
                                lane_index))
                        {
                            if (!gpu_ctx.recordEventChecked(
                                    transaction.
                                        sharedDispatchPayloadReadyEvent(
                                            lane_index),
                                    lane_stream))
                            {
                                LOG_ERROR("[MoEOverlayActivationDispatchPackBatchStage] Failed to publish one shared physical activation payload");
                                return false;
                            }
                            // Useful union bytes are device-owned; never report captured capacity as actual traffic.
                            PerfStatsCollector::addCounter(
                                "moe_overlay_activation_epoch",
                                "shared_dispatch_payload_publications",
                                1.0,
                                "prefill",
                                params_.device_id.toString(),
                                {{"lanes", std::to_string(
                                      transaction.
                                          sharedDispatchPayloadLaneCount(
                                              lane_index))},
                                 {"rows", std::to_string(
                                      transaction.physicalRows())},
                                 {"layer", std::to_string(
                                      transaction.modelLayerIndex())}});
                        }
                        else if (!gpu_ctx.waitEventChecked(
                                     transaction.
                                         sharedDispatchPayloadReadyEvent(
                                             lane_index),
                                     lane_stream))
                        {
                            LOG_ERROR("[MoEOverlayActivationDispatchPackBatchStage] Failed to queue shared activation publication dependency");
                            return false;
                        }
                    }
                    if (!publishMappedTimeline(
                            lane,
                            lane.dispatch_signal_offsets[bank],
                            timeline,
                            lane_stream,
                            "dispatch lane batch"))
                    {
                        return false;
                    }

                    /* Stop at outbound publication. The captured continuation
                     * can now run local experts while the peer works. The
                     * consumer imports the peer-owned mapped return timeline
                     * directly, which remains valid even when a manual CPU
                     * transaction separates two native executables. */
                }
                // Return bank timelines restart for each scheduler admission.
                // Join the new private grants before the main graph can observe
                // a prior generation's still-live return. This joins metadata
                // only, once per transaction; the copies queued after these
                // events and all remote expert computation remain overlapped.
                if (!transaction.joinEpochAdmissions(stream))
                    return false;
                PerfStatsCollector::addCounter(
                    "forward_graph",
                    "moe_overlay_async_lane_forks",
                    1.0,
                    "prefill",
                    params_.device_id.toString(),
                    {{"lanes", std::to_string(lanes.size())},
                     {"rows", std::to_string(
                          transaction.physicalRows())},
                     {"captured_lane_capacity_bytes", std::to_string(
                          logical_lane_payload_bytes)},
                     {"shared_dispatch_payloads_device_counted", "true"},
                     {"physical_return_bytes", std::to_string(
                          physical_return_payload_bytes)},
                     {"shared_dispatch_groups", std::to_string(
                          transaction.sharedDispatchPayloadGroupCount())},
                     {"layer", std::to_string(
                          transaction.modelLayerIndex())}});
                return true;
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationDispatchPackBatchStage] Asynchronous lane fork failed: "
                          << error.what());
                return false;
            }
        }

        if (!descriptor_storage_->requireInput(stream))
        {
            LOG_ERROR("[MoEOverlayActivationDispatchPackBatchStage] Descriptor input join failed");
            return false;
        }
        // Stage 0 admission waits are fused in parallel inside
        // packSingleRowDispatchBatchKernel; still join asynchronous grant
        // initialization if cold capture preparation did not already do so.
        if (transaction.stageOrdinal() == 0u && !grant_initialization_joined_)
        {
            for (const auto &lane : lanes)
            {
                if (!joinGrantInitialization(
                        lane,
                        stream,
                        "continuation batch admission"))
                {
                    return false;
                }
            }
        }
        float *shared_single_row_hidden = nullptr;
        if (lanes.size() > 1u && lanes.size() <= 32u &&
            lanes.front().shared_dispatch_hidden_rows_fp32 != nullptr &&
            lanes.front().shared_dispatch_consumer_count == lanes.size() &&
            moeOverlayWirePolicyUsesSharedSingleRowHidden(lanePrefillWirePolicy(lanes.front())))
        {
            const bool uniform_shared_group = std::all_of(
                lanes.begin(), lanes.end(),
                [&](const auto &lane) {
                    return lane.shared_dispatch_hidden_rows_fp32 ==
                               lanes.front().shared_dispatch_hidden_rows_fp32 &&
                           lane.shared_dispatch_consumer_count == lanes.size() &&
                           lanePrefillWirePolicy(lane) == lanePrefillWirePolicy(lanes.front());
                });
            if (uniform_shared_group)
                shared_single_row_hidden = lanes.front().shared_dispatch_hidden_rows_fp32;
        }
        const auto launch =
            MoEOverlayActivationSingleRowDispatchBatchLaunch{
                .lanes = static_cast<const
                    MoEOverlayActivationSingleRowDispatchPackLaunch *>(
                        descriptor_storage_->deviceData()),
                .lane_count = static_cast<std::uint32_t>(
                    lanes.size()),
                .shared_hidden_rows_fp32 = shared_single_row_hidden,
            };
        const bool launched = moe_kernel_->packSingleRowMoEOverlayActivationDispatchBatch(packetLaunchContext(stream), launch);
        if (launched)
        {
            PerfStatsCollector::addCounter(
                "forward_graph",
                "moe_overlay_one_row_dispatch_batch_stages",
                1.0,
                "decode",
                params_.device_id.toString(),
                {{"lanes", std::to_string(lanes.size())},
                 {"layer", std::to_string(
                      transaction.modelLayerIndex())}});
        }
        return launched;
    }

    std::uint64_t MoEOverlayActivationDispatchPackBatchStage::graphCaptureVariantSignature() const
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(type()));
        mixPacketCaptureWord(signature, 2u); // Canonically ordered lane batch.
        if (params_.transaction)
        {
            const auto &transaction = *params_.transaction;
            mixPacketCaptureWord(signature, static_cast<std::uint64_t>(transaction.physicalRows()));
            mixPacketCaptureWord(signature, transaction.stageOrdinal());
            mixPacketCaptureWord(signature, static_cast<std::uint64_t>(transaction.modelLayerIndex()));
            mixPacketCaptureWord(signature, transaction.usesAsynchronousLanes());
            mixPacketCaptureWord(signature, transaction.lanes().size());
            for (const auto &lane : transaction.lanes())
                mixPacketLaneCaptureIdentity(signature, lane);
        }
        return signature ? signature : 1u;
    }

    ComputeStageType MoEOverlayActivationDispatchPackBatchStage::type() const
    {
        return ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK;
    }

    std::string MoEOverlayActivationDispatchPackBatchStage::name() const
    {
        return "moe_overlay_activation_dispatch_pack_batch";
    }

    bool MoEOverlayActivationDispatchPackBatchStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return isGPUBackend(backend);
    }

    bool MoEOverlayActivationDispatchPackBatchStage::isGraphCapturable() const
    {
        return hasFixedContract();
    }

    bool MoEOverlayActivationDispatchPackBatchStage::
        supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchPackBatchStage::
        supportsLazyPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationDispatchPackBatchStage::
        supportsPaddedPrefillGraphCapturePreflight() const
    {
        return params_.transaction &&
               params_.transaction->usesAsynchronousLanes() &&
               hasStaticContract();
    }

    bool MoEOverlayActivationDispatchPackBatchStage::
        supportsPaddedPrefillRealLengthContract() const
    {
        return params_.transaction &&
               params_.transaction->usesAsynchronousLanes() &&
               params_.active_row_count_device != nullptr;
    }

    bool MoEOverlayActivationDispatchPackBatchStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!validateCaptureContext(
                ctx,
                params_.device_id,
                stream,
                "MoEOverlayActivationDispatchPackBatchStage") ||
            !hasStaticContract())
        {
            return false;
        }
        setGPUStream(stream);
#ifdef HAVE_CUDA
        if (early_route_publication_ && params_.transaction->usesAsynchronousLanes())
            throw std::logic_error("CUDA early route requires an admitted one-row mapped dispatch batch");
#endif
        if(!params_.transaction->materializePersistentResources())return false;
        if (params_.transaction->usesAsynchronousLanes())
        {
            if (!params_.transaction->materializePersistentResources() || !prepareSharedRowGroups(stream))
                return false;
            grant_initialization_joined_ = true;
            if (params_.transaction->stageOrdinal() == 0u)
            {
                const auto &lanes = params_.transaction->lanes();
                for (std::size_t lane_index = 0u;
                     lane_index < lanes.size();
                     ++lane_index)
                {
                    grant_initialization_joined_ =
                        joinGrantInitialization(
                            lanes[lane_index],
                            params_.transaction->laneStream(lane_index),
                            "continuation asynchronous capture preparation") &&
                        grant_initialization_joined_;
                }
            }
            return grant_initialization_joined_ && hasFixedContract();
        }
        grant_initialization_joined_ = true;
        if (params_.transaction->stageOrdinal() == 0u)
        {
            for (const auto &lane : params_.transaction->lanes())
            {
                grant_initialization_joined_ =
                    joinGrantInitialization(
                        lane,
                        stream,
                        "continuation batch capture preparation") &&
                    grant_initialization_joined_;
            }
        }
        return grant_initialization_joined_ && prepareDescriptors(stream) &&
               hasFixedContract();
    }

    GraphLaunchPreparationPolicy
    MoEOverlayActivationDispatchPackBatchStage::
        graphLaunchPreparationPolicy() const
    {
        return supportsGraphCaptureAfterLaunchPreparation()
                   ? GraphLaunchPreparationPolicy::CaptureOnly
                   : GraphLaunchPreparationPolicy::None;
    }

    StageBufferContract
    MoEOverlayActivationDispatchPackBatchStage::bufferContract() const
    {
        auto contract = StageBufferContract::build();
        if (params_.hidden_buffer_id)
            contract.addInput(*params_.hidden_buffer_id, "FP32");
        if (params_.routing_indices_buffer_id)
            contract.addInput(*params_.routing_indices_buffer_id, "FP32");
        if (params_.routing_weights_buffer_id)
            contract.addInput(*params_.routing_weights_buffer_id, "FP32");
        return contract;
    }

    StageBufferRequirements
    MoEOverlayActivationDispatchPackBatchStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        addInputRequirement(requirements, "hidden", params_.hidden);
        addInputRequirement(
            requirements, "routing_indices", params_.routing_indices);
        addInputRequirement(
            requirements, "routing_weights", params_.routing_weights);
        return requirements;
    }

    std::string MoEOverlayActivationDispatchPackBatchStage::
        graphCaptureReadinessDebugString() const
    {
        const auto *const transaction = params_.transaction.get();
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer="
            << (transaction ? transaction->modelLayerIndex() : -1)
            << " ordinal="
            << (transaction ? transaction->stageOrdinal() : 0u)
            << " rows="
            << (transaction ? transaction->physicalRows() : 0)
            << " lanes="
            << (transaction ? transaction->lanes().size() : 0u)
            << " static=" << (hasStaticContract() ? "valid" : "invalid")
            << " placement_banks="
            << (params_.placement.banks[0].valid() &&
                        params_.placement.banks[1].valid()
                    ? "present"
                    : "missing")
            << " placement_ticket="
            << (params_.placement.ticket ? "present" : "missing")
            << " placement_status="
            << (params_.placement.status ? "present" : "missing")
            << " experts=" << params_.placement.expert_count
            << " mode="
            << (transaction && transaction->usesAsynchronousLanes()
                    ? "async_fork"
                    : "fused_decode")
            << " resources="
            << (transaction && transaction->usesAsynchronousLanes()
                    ? (transaction->persistentResourcesReady()
                           ? "ready"
                           : "unbound")
                    : (descriptor_storage_ &&
                               descriptor_storage_->deviceData()
                           ? "ready"
                           : "unbound"));
        return out.str();
    }

    StageDumpInfo
    MoEOverlayActivationDispatchPackBatchStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        const auto *const transaction = params_.transaction.get();
        if (params_.hidden && transaction && !transaction->lanes().empty())
        {
            info.addInput(
                "hidden",
                params_.hidden,
                static_cast<std::size_t>(transaction->physicalRows()),
                static_cast<std::size_t>(transaction->dModel()));
        }
        info.addScalarInt(
                "lane_count",
                transaction
                    ? static_cast<int>(transaction->lanes().size())
                    : 0)
            .addScalarInt(
                "layer",
                transaction ? transaction->modelLayerIndex() : -1)
            .addScalarInt(
                "stage_ordinal",
                transaction
                    ? static_cast<int>(transaction->stageOrdinal())
                    : 0);
        return info;
    }

    MoEOverlayActivationReturnConsumeBatchStage::
        MoEOverlayActivationReturnConsumeBatchStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params)),
          moe_kernel_(KernelFactory::createMoEKernel(params_.device_id))
    {
    }

    MoEOverlayActivationReturnConsumeBatchStage::
        ~MoEOverlayActivationReturnConsumeBatchStage() = default;

    bool MoEOverlayActivationReturnConsumeBatchStage::
        hasStaticContract() const noexcept
    {
        const auto *const transaction = params_.transaction.get();
        if (!transaction || transaction->device() != params_.device_id)
            return false;
        const auto &lanes = transaction->lanes();
        std::int32_t d_model = 0;
        std::int32_t top_k = 0;
        std::size_t route_elements = 0u;
        const bool lane_contract =
            transaction->usesAsynchronousLanes()
                ? validLaneTransaction(
                      lanes,
                      params_.device_id,
                      transaction->physicalRows(),
                      transaction->stageOrdinal(),
                      transaction->modelLayerIndex(),
                      &d_model,
                      &top_k)
                : validOneRowLaneBatch(
                      lanes,
                      params_.device_id,
                      transaction->stageOrdinal(),
                      transaction->modelLayerIndex(),
                      &d_model,
                      &top_k);
        return lane_contract &&
               checkedCanonicalRouteElements(
                   transaction->physicalRows(),
                   top_k,
                   d_model,
                   &route_elements) &&
               isFP32Capacity(
                   params_.canonical_route_contributions,
                   route_elements) &&
               moe_kernel_;
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::
        hasFixedContract() const noexcept
    {
        if (!hasStaticContract() ||
            !params_.canonical_route_contributions->gpu_data_ptr())
            return false;
        if (params_.transaction->usesAsynchronousLanes())
        {
            return params_.transaction->persistentResourcesReady() &&
                   descriptor_storage_ &&
                   descriptor_storage_->deviceData() &&
                   lane_valid_ && lane_valid_->deviceData();
        }
        return descriptor_storage_ && descriptor_storage_->deviceData() &&
               lane_valid_ && lane_valid_->deviceData();
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::prepareStorage(
        void *stream)
    {
        if (!params_.transaction)
            return false;
        const auto &lanes = params_.transaction->lanes();
        if (descriptor_storage_ && lane_valid_)
        {
            return descriptor_storage_->requireInput(stream) &&
                   lane_valid_->requireOutput(stream) &&
                   hasFixedContract();
        }

        if (params_.transaction->usesAsynchronousLanes())
        {
            std::vector<MoEOverlayActivationReturnConsumeLaunch> launches;
            launches.reserve(lanes.size());
            for (const auto &lane : lanes)
            {
                const auto payload = lane.dispatchPayload(
                    params_.transaction->physicalRows());
                if (!payload.valid())
                    return false;
                MoEOverlayActivationReturnConsumeLaunch launch{
                    .dispatch = payload.packet,
                    .returned = lane.returned,
                    .control = lane.control_device,
                    .grant = lane.grant_device,
                    .canonical_route_contributions_fp32 =
                        static_cast<float *>(
                            params_.canonical_route_contributions->
                                gpu_data_ptr()),
                    .original_invocations = lane.original_invocations,
                    .retained_stage_count = lane.retained_stage_count,
                    .physical_rows = params_.transaction->physicalRows(),
                    .stage_ordinal = params_.transaction->stageOrdinal(),
                    .model_layer_index =
                        params_.transaction->modelLayerIndex(),
                    .prefill_wire_policy = lanePrefillWirePolicy(lane),
                };
                if (!launch.valid() ||
                    launch.returned.d_model !=
                        params_.transaction->dModel())
                {
                    LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Multi-row descriptor has inconsistent lane geometry");
                    return false;
                }
                launches.push_back(launch);
            }
            if (!uploadPersistentLaunchArray(
                    launches,
                    params_.device_id,
                    stream,
                    &descriptor_storage_,
                    "multi-row return batch", *params_.transaction))
            {
                return false;
            }

            lane_valid_ = std::make_shared<
                MoEOverlayActivationBatchStorage>(
                MoEOverlayActivationBatchStorage::Config{
                    .device = params_.device_id,
                    .type = MoEOverlayGraphStorageType::Int32,
                    .shape = {lanes.size()},
                    .immutable_input = false,
                    .identity = "multi_row_return_lane_valid",
                    .physical_memory_authority = params_.transaction->memory(),
                    .context_resources = params_.transaction->captureDependencies(),
                });
            try
            {
                return lane_valid_->requireOutput(stream) &&
                       hasFixedContract();
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Multi-row validation storage preparation failed: "
                          << error.what());
                return false;
            }
        }

        std::vector<MoEOverlayActivationSingleRowReturnConsumeLaunch> launches;
        launches.reserve(lanes.size());
        const std::uint32_t bank =
            moeOverlayActivationBufferIndex(
                params_.transaction->stageOrdinal());
        const std::uint64_t timeline =
            moeOverlayActivationLeasedTimelineValue(
                moeOverlayActivationBufferVisit(
                    params_.transaction->stageOrdinal()));
        for (const auto &lane : lanes)
        {
            const auto payload = lane.dispatchPayload(
                /*physical_rows=*/1);
            if (!payload.valid() ||
                !payload.selection.usesCompactRows())
            {
                return false;
            }
            MoEOverlayActivationTimelineWaitDeviceBinding acquire;
            if (!bindKernelTimelineWait(
                    lane,
                    lane.return_signal_offsets[bank],
                    timeline,
                    &acquire,
                    "return batch"))
            {
                return false;
            }
            const MoEOverlayActivationReturnConsumeLaunch packet{
                .dispatch = payload.packet,
                .returned = lane.returned,
                .control = lane.control_device,
                .grant = lane.grant_device,
                .canonical_route_contributions_fp32 = static_cast<float *>(
                    params_.canonical_route_contributions->gpu_data_ptr()),
                .original_invocations = lane.original_invocations,
                .retained_stage_count = lane.retained_stage_count,
                .physical_rows = 1,
                .stage_ordinal = params_.transaction->stageOrdinal(),
                .model_layer_index =
                    params_.transaction->modelLayerIndex(),
                .prefill_wire_policy = lanePrefillWirePolicy(lane),
            };
            MoEOverlayActivationSingleRowReturnConsumeLaunch launch{
                .packet = packet,
                .acquire = acquire,
            };
            if (!launch.valid())
                return false;
            launches.push_back(launch);
        }
        if (!uploadPersistentLaunchArray(
                launches,
                params_.device_id,
                stream,
                &descriptor_storage_,
                "one-row return batch", *params_.transaction))
        {
            return false;
        }

        lane_valid_ = std::make_shared<
            MoEOverlayActivationBatchStorage>(
            MoEOverlayActivationBatchStorage::Config{
                .device = params_.device_id,
                .type = MoEOverlayGraphStorageType::Int32,
                .shape = {lanes.size()},
                .immutable_input = false,
                .identity = "single_row_return_lane_valid",
                .physical_memory_authority = params_.transaction->memory(),
                .context_resources = params_.transaction->captureDependencies(),
            });
        try
        {
            return lane_valid_->requireOutput(stream) &&
                   hasFixedContract();
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] One-row validation storage preparation failed: "
                      << error.what());
            return false;
        }
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::execute(
        IDeviceContext *ctx)
    {
        if (!validateExecutionContext(ctx, params_.device_id, name().c_str()) ||
            !hasFixedContract())
        {
            LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Invalid fixed launch contract: "
                      << graphCaptureReadinessDebugString());
            return false;
        }
        void *const stream = requireGPUStream();
        auto &transaction = *params_.transaction;
        const auto &lanes = transaction.lanes();

        if (transaction.usesAsynchronousLanes())
        {
            try
            {
                const std::uint32_t bank =
                    moeOverlayActivationBufferIndex(
                        transaction.stageOrdinal());
                const std::uint64_t timeline =
                    moeOverlayActivationLeasedTimelineValue(
                        moeOverlayActivationBufferVisit(
                            transaction.stageOrdinal()));

                /* Pipeline per-lane return waits and mapped materializations on
                 * each lane's LatencyCritical auxiliary stream so fast followers
                 * begin PCIe return copies immediately while slower followers are
                 * still executing. Disjoint original route slots ensure every
                 * lane writes unique elements without cross-lane ordering. */
                auto &gpu_ctx =
                    GPUDeviceContextPool::instance().getContext(
                        params_.device_id);
                auto capture_borrow = gpu_ctx.acquireProjectionSubmission(
                    stream, GPUProjectionSubmissionKind::Eager, true);
                auto dependency_borrow =
                    transaction.captureDependencies()->borrow(lanes.size(), 0u);
                if (!gpu_ctx.recordEventChecked(
                        transaction.producerReadyEvent(), stream))
                {
                    LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Failed to record return fork event");
                    return false;
                }
                for (std::size_t lane_index = 0u;
                     lane_index < lanes.size();
                     ++lane_index)
                {
                    const auto &lane = lanes[lane_index];
                    void *const lane_stream = transaction.laneStream(lane_index);
                    if (!gpu_ctx.waitEventChecked(
                            transaction.producerReadyEvent(), lane_stream))
                    {
                        LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Failed to fork lane return stream");
                        return false;
                    }
                    if (!waitForMappedTimeline(
                            lane,
                            lane.return_signal_offsets[bank],
                            timeline,
                            lane_stream,
                            "return consumer lane"))
                    {
                        LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Failed to acquire one mapped lane return");
                        return false;
                    }
                    const auto payload =
                        lane.dispatchPayload(transaction.physicalRows());
                    if (!payload.valid())
                        return false;
                    const MoEOverlayActivationReturnConsumeLaunch lane_launch{
                        .dispatch = payload.packet,
                        .returned = lane.returned,
                        .control = lane.control_device,
                        .grant = lane.grant_device,
                        .canonical_route_contributions_fp32 =
                            static_cast<float *>(
                                params_.canonical_route_contributions->
                                    gpu_data_ptr()),
                        .original_invocations = lane.original_invocations,
                        .retained_stage_count = lane.retained_stage_count,
                        .physical_rows = transaction.physicalRows(),
                        .stage_ordinal = transaction.stageOrdinal(),
                        .model_layer_index = transaction.modelLayerIndex(),
                        .prefill_wire_policy = lanePrefillWirePolicy(lane),
                    };
                    if (!moe_kernel_->consumeMoEOverlayActivationReturn(
                            packetLaunchContext(lane_stream), lane_launch))
                    {
                        LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Per-lane return materialization failed");
                        return false;
                    }
                    if (!gpu_ctx.recordEventChecked(
                            transaction.captureDependencies()->admission(lane_index),
                            lane_stream))
                    {
                        LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Failed to record lane return join event");
                        return false;
                    }
                }
                for (std::size_t lane_index = 0u;
                     lane_index < lanes.size();
                     ++lane_index)
                {
                    if (!gpu_ctx.waitEventChecked(
                            transaction.captureDependencies()->admission(lane_index),
                            stream))
                    {
                        LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Failed to join lane return stream");
                        return false;
                    }
                }

                if (!descriptor_storage_->requireInput(stream) ||
                    !lane_valid_->requireOutput(stream))
                {
                    return false;
                }
                const MoEOverlayActivationMultiRowReturnBatchLaunch launch{
                    .lanes = static_cast<const
                        MoEOverlayActivationReturnConsumeLaunch *>(
                            descriptor_storage_->deviceData()),
                    .lane_valid = static_cast<std::int32_t *>(
                        lane_valid_->deviceData()),
                    .canonical_route_contributions_fp32 =
                        static_cast<float *>(
                            params_.canonical_route_contributions->
                                gpu_data_ptr()),
                    .lane_count = static_cast<std::uint32_t>(lanes.size()),
                    .physical_rows = transaction.physicalRows(),
                    .d_model = transaction.dModel(),
                    .top_k = transaction.topK(),
                };
                gpuExecution().publish(
                    params_.canonical_route_contributions);
                if (std::any_of(lanes.begin(), lanes.end(), [&](const auto &lane) {
                        return isOriginalNativeFinalStage(lane, transaction.stageOrdinal());
                    }) &&
                    !moe_kernel_->retireOriginalMoEOverlayInvocationBatch(
                        packetLaunchContext(stream), launch))
                    return false;
                PerfStatsCollector::addCounter(
                    "forward_graph",
                    "moe_overlay_async_lane_joins",
                    1.0,
                    "prefill",
                    params_.device_id.toString(),
                    {{"lanes", std::to_string(lanes.size())},
                     {"rows", std::to_string(
                          transaction.physicalRows())},
                     {"canonical_materialization", "true"},
                     {"pipelined_per_lane", "true"},
                     {"layer", std::to_string(
                          transaction.modelLayerIndex())}});
                return true;
            }
            catch (const std::exception &error)
            {
                LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Asynchronous lane join failed: "
                          << error.what());
                return false;
            }
        }

        if (!descriptor_storage_->requireInput(stream) ||
            !lane_valid_->requireOutput(stream))
        {
            LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Persistent input/output validation failed");
            return false;
        }

        const auto launch = MoEOverlayActivationSingleRowReturnBatchLaunch{
            .lanes = static_cast<const
                MoEOverlayActivationSingleRowReturnConsumeLaunch *>(
                    descriptor_storage_->deviceData()),
            .lane_valid = static_cast<std::int32_t *>(
                lane_valid_->deviceData()),
            .canonical_route_contributions_fp32 = static_cast<float *>(
                params_.canonical_route_contributions->gpu_data_ptr()),
            .lane_count = static_cast<std::uint32_t>(lanes.size()),
            .d_model = lanes.front().returned.d_model,
            .top_k = lanes.front().dispatch.top_k,
        };
        if (!moe_kernel_->consumeSingleRowMoEOverlayActivationReturnBatch(
                packetLaunchContext(stream), launch))
        {
            return false;
        }
        try
        {
            gpuExecution().publish(params_.canonical_route_contributions);
            if (std::any_of(lanes.begin(), lanes.end(), [&](const auto &lane) {
                    return isOriginalNativeFinalStage(lane, transaction.stageOrdinal());
                }) &&
                !moe_kernel_->retireOriginalMoEOverlayInvocationBatch(
                    packetLaunchContext(stream), launch))
                return false;
            PerfStatsCollector::addCounter(
                "forward_graph",
                "moe_overlay_one_row_return_batch_stages",
                1.0,
                "decode",
                params_.device_id.toString(),
                {{"lanes", std::to_string(lanes.size())},
                 {"layer", std::to_string(
                      transaction.modelLayerIndex())}});
            return true;
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[MoEOverlayActivationReturnConsumeBatchStage] Failed to publish canonical route batch materialization: "
                      << error.what());
            return false;
        }
    }

    std::uint64_t MoEOverlayActivationReturnConsumeBatchStage::graphCaptureVariantSignature() const
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketCaptureWord(signature, static_cast<std::uint64_t>(type()));
        mixPacketCaptureWord(signature, 2u); // Canonically ordered lane batch.
        if (params_.transaction)
        {
            const auto &transaction = *params_.transaction;
            mixPacketCaptureWord(signature, static_cast<std::uint64_t>(transaction.physicalRows()));
            mixPacketCaptureWord(signature, transaction.stageOrdinal());
            mixPacketCaptureWord(signature, static_cast<std::uint64_t>(transaction.modelLayerIndex()));
            mixPacketCaptureWord(signature, transaction.usesAsynchronousLanes());
            mixPacketCaptureWord(signature, transaction.lanes().size());
            for (const auto &lane : transaction.lanes())
                mixPacketLaneCaptureIdentity(signature, lane);
        }
        return signature ? signature : 1u;
    }

    ComputeStageType MoEOverlayActivationReturnConsumeBatchStage::type() const
    {
        return ComputeStageType::MOE_OVERLAY_ACTIVATION_RETURN_CONSUME;
    }

    std::string MoEOverlayActivationReturnConsumeBatchStage::name() const
    {
        return "moe_overlay_activation_return_consume_batch";
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return isGPUBackend(backend);
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::isGraphCapturable() const
    {
        return hasFixedContract();
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::
        supportsGraphCaptureAfterLaunchPreparation() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::
        supportsLazyPrefillGraphCapturePreflight() const
    {
        return hasStaticContract();
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::
        supportsPaddedPrefillGraphCapturePreflight() const
    {
        return params_.transaction &&
               params_.transaction->usesAsynchronousLanes() &&
               hasStaticContract();
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::
        supportsPaddedPrefillRealLengthContract() const
    {
        return params_.transaction &&
               params_.transaction->usesAsynchronousLanes();
    }

    bool MoEOverlayActivationReturnConsumeBatchStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        if (!validateCaptureContext(
                ctx,
                params_.device_id,
                stream,
                "MoEOverlayActivationReturnConsumeBatchStage") ||
            !hasStaticContract())
        {
            return false;
        }
        setGPUStream(stream);
        if(!params_.transaction->materializePersistentResources())return false;
        if (params_.transaction->usesAsynchronousLanes())
        {
            return params_.transaction->materializePersistentResources() &&
                   prepareStorage(stream) && hasFixedContract();
        }
        return prepareStorage(stream) && hasFixedContract();
    }

    GraphLaunchPreparationPolicy
    MoEOverlayActivationReturnConsumeBatchStage::
        graphLaunchPreparationPolicy() const
    {
        return supportsGraphCaptureAfterLaunchPreparation()
                   ? GraphLaunchPreparationPolicy::CaptureOnly
                   : GraphLaunchPreparationPolicy::None;
    }

    StageBufferContract
    MoEOverlayActivationReturnConsumeBatchStage::bufferContract() const
    {
        return StageBufferContract::build().addInOut(
            params_.canonical_route_contributions_buffer_id, "FP32");
    }

    StageBufferRequirements
    MoEOverlayActivationReturnConsumeBatchStage::getBufferRequirements() const
    {
        StageBufferRequirements requirements;
        addInoutRequirement(
            requirements,
            "canonical_route_contributions",
            params_.canonical_route_contributions);
        return requirements;
    }

    std::string MoEOverlayActivationReturnConsumeBatchStage::
        graphCaptureReadinessDebugString() const
    {
        const auto *const transaction = params_.transaction.get();
        std::ostringstream out;
        out << "device=" << params_.device_id.toString()
            << " layer="
            << (transaction ? transaction->modelLayerIndex() : -1)
            << " ordinal="
            << (transaction ? transaction->stageOrdinal() : 0u)
            << " rows="
            << (transaction ? transaction->physicalRows() : 0)
            << " lanes="
            << (transaction ? transaction->lanes().size() : 0u)
            << " static=" << (hasStaticContract() ? "valid" : "invalid")
            << " mode="
            << (transaction && transaction->usesAsynchronousLanes()
                    ? "async_join"
                    : "fused_decode")
            << " resources=";
        if (transaction && transaction->usesAsynchronousLanes())
        {
            out << (transaction->persistentResourcesReady() &&
                             descriptor_storage_ &&
                             descriptor_storage_->deviceData() &&
                             lane_valid_ && lane_valid_->deviceData()
                        ? "ready"
                        : "unbound");
        }
        else
        {
            out << ((descriptor_storage_ &&
                         descriptor_storage_->deviceData() &&
                     lane_valid_ && lane_valid_->deviceData())
                        ? "ready"
                        : "unbound");
        }
        return out.str();
    }

    StageDumpInfo
    MoEOverlayActivationReturnConsumeBatchStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        const auto *const transaction = params_.transaction.get();
        if (params_.canonical_route_contributions && transaction &&
            !transaction->lanes().empty())
        {
            info.addInput(
                    "canonical_route_contributions_before",
                    params_.canonical_route_contributions,
                    static_cast<std::size_t>(transaction->physicalRows()) *
                        static_cast<std::size_t>(transaction->topK()),
                    static_cast<std::size_t>(transaction->dModel()))
                .addOutput(
                    "canonical_route_contributions_after",
                    params_.canonical_route_contributions,
                    static_cast<std::size_t>(transaction->physicalRows()) *
                        static_cast<std::size_t>(transaction->topK()),
                    static_cast<std::size_t>(transaction->dModel()));
        }
        info.addScalarInt(
                "lane_count",
                transaction
                    ? static_cast<int>(transaction->lanes().size())
                    : 0)
            .addScalarInt(
                "layer",
                transaction ? transaction->modelLayerIndex() : -1)
            .addScalarInt(
                "stage_ordinal",
                transaction
                    ? static_cast<int>(transaction->stageOrdinal())
                    : 0);
        return info;
    }

    MoEOverlayActivationGridLanes::MoEOverlayActivationGridLanes(DeviceId device, std::vector<MoEOverlayMappedActivationDeviceLane> lanes,
        MoEOverlayRoutePlacementDeviceBinding placement, std::int32_t physical_rows, std::int32_t first_model_layer,
        std::shared_ptr<PhysicalMemoryAuthority> memory)
        : device_(device), lanes_(std::move(lanes)), placement_(placement), physical_rows_(physical_rows), first_model_layer_(first_model_layer),
          memory_(std::move(memory)), kernel_(KernelFactory::createMoEKernel(device))
    {
        std::int32_t width = 0, routes = 0;
        if (!memory_ || !placement_.valid() || !validLaneTransaction(lanes_, device_, physical_rows_, 0u, first_model_layer_, &width, &routes))
            throw std::invalid_argument("Resident grids need admitted follower lanes of one shape");
    }

    MoEOverlayActivationGridLanes::~MoEOverlayActivationGridLanes() = default;

    MoEOverlayActivationGridLane MoEOverlayActivationGridLanes::bind(const MoEOverlayMappedActivationDeviceLane &lane,
        const MoEOverlayRoutePlacementDeviceBinding &placement, std::int32_t physical_rows, std::uint32_t stage_ordinal, std::int32_t model_layer_index)
    {
        const auto payload = lane.dispatchPayload(physical_rows);
        if (!validLaneStage(lane, lane.device, physical_rows, stage_ordinal, model_layer_index) || !payload.valid() || !placement.valid())
            throw std::invalid_argument("A resident grid received an incomplete follower lane");
        const auto bank = moeOverlayActivationBufferIndex(stage_ordinal);
        const auto timeline = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(stage_ordinal));
        MoEOverlayActivationGridLane ends{
            .dispatch = {.placement = placement, .packet = payload.packet, .hidden_payload_layout = payload.selection.layout, .control = lane.control_device,
                         .grant = lane.grant_device, .target_participant_id = lane.target_participant_id, .original_invocations = lane.original_invocations,
                         .retained_stage_count = lane.retained_stage_count, .physical_rows = physical_rows, .stage_ordinal = stage_ordinal,
                         .model_layer_index = model_layer_index, .shared_row_writer = payload.requiresBulkPublication(), .prefill_wire_policy = lanePrefillWirePolicy(lane)},
            .returned = {.dispatch = payload.packet, .returned = lane.returned, .control = lane.control_device, .grant = lane.grant_device,
                         .original_invocations = lane.original_invocations, .retained_stage_count = lane.retained_stage_count, .physical_rows = physical_rows,
                         .stage_ordinal = stage_ordinal, .model_layer_index = model_layer_index, .prefill_wire_policy = lanePrefillWirePolicy(lane)}};
        if (!bindKernelTimelinePublication(lane, lane.dispatch_signal_offsets[bank], timeline, &ends.release, "grid dispatch") ||
            !bindKernelTimelineWait(lane, lane.return_signal_offsets[bank], timeline, &ends.arrival, "grid return"))
            throw std::runtime_error("A resident grid could not bind the timeline of a follower lane");
        return ends;
    }

    std::uint64_t MoEOverlayActivationGridLanes::captureIdentity(const MoEOverlayMappedActivationDeviceLane &lane)
    {
        std::uint64_t signature = 1469598103934665603ULL;
        mixPacketLaneCaptureIdentity(signature, lane);
        return signature;
    }

    bool MoEOverlayActivationGridLanes::deviceScheduled() const noexcept
    {
        return std::ranges::any_of(lanes_, [](const auto &lane) { return lane.original_invocations.deviceOwned(); });
    }

    std::size_t MoEOverlayActivationGridLanes::imageBytes([[maybe_unused]] std::size_t lanes) noexcept
    {
#ifdef HAVE_CUDA
        return lanes * sizeof(cuda::mapped_overlay_return_fold_gate::MappedOverlayStage0Lane);
#else
        return 0;
#endif
    }

    bool MoEOverlayActivationGridLanes::prepare(void *stream)
    {
#ifdef HAVE_CUDA
        namespace gate = cuda::mapped_overlay_return_fold_gate;
        if (!device_.is_cuda() || !stream) return false;
        for (const auto &lane : lanes_)
            if (!joinGrantInitialization(lane, stream, "resident grids")) return false;
        if (images_) return true;
        std::vector<gate::MappedOverlayStage0Lane> images;
        for (const auto &lane : lanes_)
        {
            auto &image = images.emplace_back();
            image.pack = bind(lane, placement_, physical_rows_, 0u, first_model_layer_).dispatch;
            image.begin = {.original_invocations = lane.original_invocations, .control = lane.control_device, .grant = lane.grant_device,
                           .physical_rows = physical_rows_, .retained_stage_count = lane.retained_stage_count};
            if (!bindKernelTimelineWait(lane, lane.admission_signal_offset, kMoEOverlayActivationAdmissionTimeline, &image.admission_wait, "grid admission")) return false;
        }
        const auto bytes = images.size() * sizeof(images.front());
        lease_ = std::make_unique<PhysicalMemoryAllocationLease>(memory_->claimNewAllocation(device_, PhysicalMemoryOwner::ExecutionWorkspace, bytes));
        auto &transfer = TransferEngine::instance();
        auto storage = transfer.allocateDeviceTransferBuffer(bytes, device_);
        const auto copied = transfer.execute({.source = {.host_ptr = images.data(), .device = DeviceId::cpu(), .size_bytes = bytes},
            .target_device = device_, .method = TransferMethod::HOST_TO_DEVICE, .target_ptr = storage->mutableDeviceData()});
        if (!copied.success) return false;
        images_ = std::move(storage);
        return true;
#else
        (void)stream;
        return false;
#endif
    }

    bool MoEOverlayActivationGridLanes::begin(void *stream) const
    {
#ifdef HAVE_CUDA
        namespace gate = cuda::mapped_overlay_return_fold_gate;
        return images_ && gate::launchCUDAMappedOverlayStage0BeginAndAcquireBatch(device_, static_cast<const gate::MappedOverlayStage0Lane *>(images_->mutableDeviceData()),
                                                                                static_cast<std::uint32_t>(lanes_.size()), stream);
#else
        (void)stream;
        return false;
#endif
    }

    bool MoEOverlayActivationGridLanes::end(void *stream, std::uint32_t last_stage) const
    {
        return std::ranges::all_of(lanes_, [&](const auto &lane) {
            return retireOriginalInvocationIfFinalStage(*kernel_, lane, MoEOverlayActivationEndpoint::Continuation, physical_rows_, last_stage, stream);
        });
    }
} // namespace llaminar2
