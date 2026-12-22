/**
 * @file MoEOverlayNodeLocalRankBatchTransport.cpp
 * @brief In-place shared-row implementation of the node-local MoE channel.
 *
 * Same-node participants publish authenticated live rows in shared pages;
 * topology-bounded telemetry observes those exchanges without retaining a
 * per-token trace. Protocol state and publication ordering remain transport-owned.
 */

#include "MoEOverlayNodeLocalRankBatchTransport.h"
#include "MoEOverlayActivationBatchResources.h"
#include "transfer/TransferEngine.h"
#include "MoECPUExpertShardReturnRole.h"
#include "MoEOverlaySharedBackingStartup.h"
#include "MoEOverlayRankBatchTelemetry.h"

#include "backends/BackendManager.h"
#include "backends/NativeContextPreparation.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "collective/CollectiveTimeoutPolicy.h"
#include "interfaces/IMPIContext.h"
#include "interfaces/IMPITopology.h"
#include "tensors/Tensors.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace llaminar2
{
    namespace
    {
        constexpr uint64_t kSharedChannelMagic = 0x5a43574f454d4c4cULL;
        constexpr uint32_t kSharedChannelVersion = 7;
        constexpr size_t kCacheLine = 64;

        enum class PublicationState : uint32_t
        {
            Empty = 0,
            Ready = 1,
            Aborted = 2,
        };

        static_assert(std::atomic<uint32_t>::is_always_lock_free);
        static_assert(std::is_trivially_copyable_v<MoEOverlayRankBatchKey>);

        /** @brief Immutable mapping identity followed by two isolated states. */
        struct alignas(kCacheLine) SharedChannelHeader
        {
            uint64_t magic = 0;
            uint32_t version = 0;
            uint32_t participant_count = 0;
            uint32_t activation_family_count = 0;
            uint32_t reserved0 = 0;
            uint64_t mapping_bytes = 0;
            uint64_t channel_hash = 0;
            uint64_t max_rows_per_participant = 0;
            uint64_t max_entries_per_participant = 0;
            int32_t d_model = 0;
            int32_t top_k = 0;
            std::atomic<uint32_t> initialized{0};
            uint32_t reserved1 = 0;
            /** Source rank has first-touched every return-consumer page. */
            alignas(kCacheLine) std::atomic<uint32_t>
                source_payload_pages_ready{0};
            /** Target rank has first-touched every dispatch-consumer page. */
            alignas(kCacheLine) std::atomic<uint32_t>
                target_payload_pages_ready{0};
        };

        /** @brief One producer/consumer publication state on its own line. */
        struct alignas(kCacheLine) SharedPublication
        {
            std::atomic<uint32_t> state{0};
            uint32_t reserved = 0;
            MoEOverlayRankBatchKey key{};
        };

        /** @brief Scalar metadata for one participant's in-place arrays. */
        struct alignas(kCacheLine) SharedParticipantControl
        {
            int32_t participant_id = -1;
            int32_t dispatch_source_participant = -1;
            int32_t dispatch_target_participant = -1;
            int32_t dispatch_d_model = 0;
            int32_t dispatch_top_k = 0;
            uint32_t reserved0 = 0;
            uint64_t dispatch_residency_epoch = 0;
            uint64_t dispatch_live_rows = 0;
            uint64_t dispatch_live_entries = 0;

            int32_t return_source_participant = -1;
            int32_t return_target_participant = -1;
            int32_t return_d_model = 0;
            MoEOverlayReturnLayout return_layout = MoEOverlayReturnLayout::ParticipantTokenPartials;
            uint64_t return_residency_epoch = 0;
            uint64_t return_live_rows = 0;
        };

        size_t alignUp(size_t value, size_t alignment)
        {
            if (alignment == 0 || value >
                                      std::numeric_limits<size_t>::max() -
                                          (alignment - 1u))
            {
                throw std::overflow_error(
                    "MoE shared activation channel alignment overflow");
            }
            return (value + alignment - 1u) & ~(alignment - 1u);
        }

        size_t checkedAdd(size_t lhs, size_t rhs, const char *what)
        {
            if (rhs > std::numeric_limits<size_t>::max() - lhs)
                throw std::overflow_error(
                    std::string("MoE shared activation channel overflow: ") + what);
            return lhs + rhs;
        }

        size_t checkedMultiply(size_t lhs, size_t rhs, const char *what)
        {
            if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs)
                throw std::overflow_error(
                    std::string("MoE shared activation channel overflow: ") + what);
            return lhs * rhs;
        }

        uint64_t fnv1a(uint64_t hash, const void *data, size_t bytes) noexcept
        {
            const auto *cursor = static_cast<const unsigned char *>(data);
            for (size_t index = 0; index < bytes; ++index)
            {
                hash ^= cursor[index];
                hash *= 1099511628211ULL;
            }
            return hash;
        }

        uint64_t channelHash(
            uint64_t node_namespace,
            const MoEOverlayRankBatchTransportConfig &config) noexcept
        {
            uint64_t hash = 1469598103934665603ULL;
            const auto mix = [&](const auto &value)
            {
                hash = fnv1a(hash, &value, sizeof(value));
            };
            mix(node_namespace);
            mix(config.source_world_rank);
            mix(config.target_world_rank);
            mix(config.tier_index);
            mix(config.domain_ordinal);
            mix(config.max_rows_per_participant);
            mix(config.max_entries_per_participant);
            mix(config.activation_layout.geometry.return_layout);
            mix(config.d_model);
            mix(config.top_k);
            mix(config.transaction_topology.workspace_generation);
            mix(config.transaction_topology.topology_fingerprint_low);
            mix(config.transaction_topology.topology_fingerprint_high);
            mix(config.source_endpoint.world_rank);
            mix(config.source_endpoint.participant_id);
            mix(config.source_endpoint.tier_priority);
            mix(config.source_endpoint.domain_ordinal);
            mix(config.target_tier_priority);
            for (const int participant : config.workspace->participantIds())
                mix(participant);
            const size_t family_count =
                config.activation_graph_families.size();
            mix(family_count);
            for (const auto &family : config.activation_graph_families)
            {
                mix(family.graph_role_mask);
                const size_t stage_count = family.model_layer_indices.size();
                mix(stage_count);
                for (const std::int32_t layer : family.model_layer_indices)
                    mix(layer);
            }
            if(config.activation_layout.geometry.original_native_slots)
            {
                // Capture/mapping identity includes the SAME immutable original
                // roster geometry; host-ordered channels keep their old identity.
                mix(config.activation_layout.geometry.original_native_slots->slotCount());
                mix(config.activation_layout.geometry.original_native_slots->retainedDraftCapacity());
            }
            hash = fnv1a(
                hash,
                config.channel_identity.data(),
                config.channel_identity.size());
            return hash == 0 ? 1 : hash;
        }

        std::string sharedMemoryName(
            uint64_t node_namespace,
            uint64_t channel_hash)
        {
            std::ostringstream stream;
            stream << "llaminar_moe_zc_" << std::hex
                   << node_namespace << '_' << channel_hash;
            return stream.str();
        }

        void cpuRelax() noexcept
        {
#if defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#else
            std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
        }

        bool sameRoundTrip(
            const MoEOverlayRankBatchKey &dispatch,
            const MoEOverlayRankBatchKey &returned) noexcept
        {
            return dispatch.generation_id == returned.generation_id &&
                   dispatch.step_id == returned.step_id &&
                   dispatch.key_namespace == returned.key_namespace &&
                   dispatch.histogram_source == returned.histogram_source &&
                   dispatch.mtp_depth == returned.mtp_depth &&
                   dispatch.layer_idx == returned.layer_idx &&
                   dispatch.tier_idx == returned.tier_idx &&
                   dispatch.domain_ordinal == returned.domain_ordinal &&
                   dispatch.source_world_rank == returned.source_world_rank &&
                   dispatch.target_world_rank == returned.target_world_rank &&
                   dispatch.direction ==
                       MoEOverlayCollectiveDirection::Dispatch &&
                   returned.direction ==
                       MoEOverlayCollectiveDirection::ReturnReduce;
        }

        /** @brief Guard one process-local transport object against concurrent use. */
        class InFlightGuard final
        {
        public:
            explicit InFlightGuard(std::atomic_flag &flag) noexcept
                : flag_(flag),
                  acquired_(!flag_.test_and_set(std::memory_order_acquire))
            {
            }
            ~InFlightGuard()
            {
                if (acquired_)
                    flag_.clear(std::memory_order_release);
            }
            bool acquired() const noexcept { return acquired_; }

        private:
            std::atomic_flag &flag_;
            bool acquired_ = false;
        };

    } // namespace

    std::size_t
    MoEOverlayNodeLocalActivationLayout::sourceOwnedBytes() const noexcept
    {
        std::size_t result = metadata_pages.bytes +
                             shared_return_pages.bytes;
        for (const auto &participant : participants)
            result += participant.return_pages.bytes;
        return result;
    }

    std::size_t
    MoEOverlayNodeLocalActivationLayout::targetOwnedBytes() const noexcept
    {
        std::size_t result = shared_dispatch_pages.bytes;
        for (const auto &participant : participants)
            result += participant.dispatch_pages.bytes;
        return result;
    }

    bool MoEOverlayNodeLocalActivationLayout::valid() const noexcept
    {
        if (!geometry.valid() || page_size == 0u ||
            (page_size & (page_size - 1u)) != 0u ||
            mapping_bytes == 0u || mapping_bytes % page_size != 0u ||
            participants.size() != geometry.participant_count ||
            !metadata_pages.validFor(mapping_bytes) ||
            metadata_pages.offset != 0u ||
            !shared_dispatch_pages.validFor(mapping_bytes) ||
            !shared_return_pages.validFor(mapping_bytes))
        {
            return false;
        }
        const auto pageAligned = [this](const auto &range)
        {
            return range.offset % page_size == 0u &&
                   range.bytes % page_size == 0u;
        };
        const auto offsetInside = [](std::size_t offset, const auto &range)
        {
            return offset >= range.offset && offset < range.end();
        };
        if (!pageAligned(metadata_pages) ||
            !pageAligned(shared_dispatch_pages) ||
            !pageAligned(shared_return_pages) ||
            metadata_pages.end() != shared_dispatch_pages.offset ||
            !offsetInside(dispatch_publication, metadata_pages) ||
            !offsetInside(return_publication, metadata_pages) ||
            !offsetInside(participant_controls, metadata_pages) ||
            !offsetInside(activation_controls, metadata_pages) ||
            !offsetInside(
                shared_dispatch_hidden_rows, shared_dispatch_pages) ||
            !offsetInside(
                shared_return_route_rows, shared_return_pages))
        {
            return false;
        }

        if (geometry.original_native_slots)
        {
            const auto count=geometry.original_native_slots->slotCount();
            constexpr auto maximum=std::numeric_limits<std::size_t>::max();
            if (geometry.participant_count>maximum/geometry.activation_graph_family_count ||
                geometry.participant_count*geometry.activation_graph_family_count>maximum/sizeof(MoEOverlayActivationEpochControl) ||
                activation_controls>maximum-geometry.participant_count*geometry.activation_graph_family_count*sizeof(MoEOverlayActivationEpochControl) ||
                geometry.participant_count>maximum/count ||
                geometry.participant_count*count>maximum/sizeof(MoEOverlayNativeInvocationSlot) ||
                original_native_slots.bytes!=geometry.participant_count*count*sizeof(MoEOverlayNativeInvocationSlot) ||
                !original_native_slots.validFor(mapping_bytes) ||
                original_native_slots.offset<activation_controls+
                    geometry.participant_count*geometry.activation_graph_family_count*sizeof(MoEOverlayActivationEpochControl) ||
                original_native_slots.offset%alignof(MoEOverlayNativeInvocationSlot)!=0u ||
                original_native_slots.end()>metadata_pages.end())
                return false;
        }
        else if (original_native_slots.offset!=0u || original_native_slots.bytes!=0u)
            return false;

        std::size_t cursor = shared_dispatch_pages.end();
        for (const auto &participant : participants)
        {
            if (!participant.dispatch_pages.validFor(mapping_bytes) ||
                !participant.return_pages.validFor(mapping_bytes) ||
                !pageAligned(participant.dispatch_pages) ||
                !pageAligned(participant.return_pages) ||
                participant.dispatch_pages.offset != cursor ||
                participant.dispatch_pages.end() !=
                    participant.return_pages.offset ||
                !offsetInside(participant.row_ids,
                              participant.dispatch_pages) ||
                !offsetInside(participant.entry_offsets,
                              participant.dispatch_pages) ||
                !offsetInside(participant.expert_ids,
                              participant.dispatch_pages) ||
                !offsetInside(participant.route_weights,
                              participant.dispatch_pages) ||
                !offsetInside(participant.original_route_slots,
                              participant.dispatch_pages) ||
                !offsetInside(participant.compact_route_slots,
                              participant.dispatch_pages) ||
                !offsetInside(participant.hidden_rows,
                              participant.dispatch_pages) ||
                !offsetInside(participant.return_row_ids,
                              participant.return_pages) ||
                !offsetInside(participant.output_rows,
                              participant.return_pages))
            {
                return false;
            }
            cursor = participant.return_pages.end();
        }
        return cursor == shared_return_pages.offset &&
               shared_return_pages.end() == mapping_bytes &&
               sourceOwnedBytes() + targetOwnedBytes() == mapping_bytes;
    }

    MoEOverlayNodeLocalActivationLayout
    planMoEOverlayNodeLocalActivationLayout(
        const MoEOverlayNodeLocalActivationLayoutGeometry &geometry)
    {
        if (!geometry.valid())
        {
            throw std::invalid_argument(
                "MoE shared activation layout requires complete positive geometry");
        }
        const long raw_page_size = ::sysconf(_SC_PAGESIZE);
        if (raw_page_size <= 0 ||
            (static_cast<size_t>(raw_page_size) &
             (static_cast<size_t>(raw_page_size) - 1u)) != 0u)
        {
            throw std::invalid_argument(
                "MoE shared activation layout requires a power-of-two system page size");
        }

        MoEOverlayNodeLocalActivationLayout result;
        result.geometry = geometry;
        result.page_size = static_cast<size_t>(raw_page_size);
        size_t cursor = sizeof(SharedChannelHeader);
        const auto appendRegion = [&](size_t bytes,
                                      size_t alignment = kCacheLine)
        {
            const size_t offset = alignUp(cursor, alignment);
            cursor = checkedAdd(offset, bytes, "payload region");
            return offset;
        };

        result.dispatch_publication = appendRegion(sizeof(SharedPublication));
        result.return_publication = appendRegion(sizeof(SharedPublication));
        result.participant_controls = appendRegion(
            checkedMultiply(
                geometry.participant_count,
                sizeof(SharedParticipantControl),
                "participant controls"));
        result.activation_controls = appendRegion(
            checkedMultiply(
                checkedMultiply(
                    geometry.participant_count,
                    geometry.activation_graph_family_count,
                    "activation lane count"),
                sizeof(MoEOverlayActivationEpochControl),
                "activation epoch controls"));

        if (geometry.original_native_slots)
        {
            // Original K is declared once per actual participant, not once per
            // learned graph family. Payload banks retain their original owner.
            const auto bytes=checkedMultiply(
                checkedMultiply(geometry.participant_count,geometry.original_native_slots->slotCount(),
                    "original native invocation slots"),
                sizeof(MoEOverlayNativeInvocationSlot),"original native invocation metadata");
            result.original_native_slots={appendRegion(bytes,alignof(MoEOverlayNativeInvocationSlot)),bytes};
        }

        const size_t row_id_bytes = checkedMultiply(
            geometry.max_rows_per_participant,
            sizeof(int32_t),
            "row ids");
        const size_t entry_offset_bytes = checkedMultiply(
            checkedAdd(
                geometry.max_rows_per_participant,
                1u,
                "entry offset count"),
            sizeof(int32_t),
            "entry offsets");
        const size_t expert_bytes = checkedMultiply(
            geometry.max_entries_per_participant,
            sizeof(int32_t),
            "expert ids");
        const size_t weight_bytes = checkedMultiply(
            geometry.max_entries_per_participant,
            sizeof(float),
            "route weights");
        const size_t route_slot_bytes = checkedMultiply(
            geometry.max_entries_per_participant,
            sizeof(int32_t),
            "route slot identities");
        const size_t activation_bytes = checkedMultiply(
            checkedMultiply(
                geometry.max_rows_per_participant,
                static_cast<size_t>(geometry.d_model),
                "activation elements"),
            sizeof(float),
            "activation bytes");

        cursor = alignUp(cursor, result.page_size);
        result.metadata_pages = {0u, cursor};
        const size_t shared_dispatch_begin = cursor;
        result.shared_dispatch_hidden_rows =
            appendRegion(activation_bytes);
        cursor = alignUp(cursor, result.page_size);
        result.shared_dispatch_pages = {
            shared_dispatch_begin,
            cursor - shared_dispatch_begin,
        };

        result.participants.resize(geometry.participant_count);
        for (auto &participant : result.participants)
        {
            cursor = alignUp(cursor, result.page_size);
            const size_t dispatch_begin = cursor;
            participant.row_ids = appendRegion(row_id_bytes);
            participant.entry_offsets = appendRegion(entry_offset_bytes);
            participant.expert_ids = appendRegion(expert_bytes);
            participant.route_weights = appendRegion(weight_bytes);
            participant.original_route_slots = appendRegion(route_slot_bytes);
            participant.compact_route_slots = appendRegion(route_slot_bytes);
            participant.hidden_rows = appendRegion(activation_bytes);
            cursor = alignUp(cursor, result.page_size);
            participant.dispatch_pages = {
                dispatch_begin,
                cursor - dispatch_begin,
            };

            const size_t return_begin = cursor;
            participant.return_row_ids = appendRegion(checkedMultiply(
                geometry.returnRowCapacity(), sizeof(int32_t), "return row identities"));
            participant.output_rows = appendRegion(checkedMultiply(
                checkedMultiply(geometry.returnRowCapacity(), static_cast<size_t>(geometry.d_model), "return elements"),
                sizeof(float), "return bytes"));
            cursor = alignUp(cursor, result.page_size);
            participant.return_pages = {
                return_begin,
                cursor - return_begin,
            };
        }

        cursor = alignUp(cursor, result.page_size);
        const size_t shared_return_begin = cursor;
        const size_t canonical_return_bytes = checkedMultiply(
            checkedMultiply(
                geometry.max_entries_per_participant,
                static_cast<size_t>(geometry.d_model),
                "canonical return elements"),
            sizeof(float),
            "canonical return bytes");
        result.shared_return_route_rows =
            appendRegion(canonical_return_bytes);
        cursor = alignUp(cursor, result.page_size);
        result.shared_return_pages = {
            shared_return_begin,
            cursor - shared_return_begin,
        };
        result.mapping_bytes = cursor;
        if (!result.valid())
        {
            throw std::logic_error(
                "MoE shared activation layout planner produced an invalid page partition");
        }
        return result;
    }

    WorkspaceRequirements MoEOverlayActivationBatchStorage::workspaceRequirements(std::size_t bytes)
    {
        if(!bytes)throw std::invalid_argument("Batch workspace requires positive actual storage");
        WorkspaceRequirements result;
        result.buffers.emplace_back("activation_batch_storage",bytes,256,true,
            WorkspaceExecutionRegime::Any,WorkspaceContentLifetime::SerialGraphFamily);
        return result;
    }
    CPUTensorStorageDeclaration MoEOverlayActivationBatchStorage::uploadDeclaration(std::size_t bytes)
    {
        if(!bytes || bytes%sizeof(std::int32_t))throw std::invalid_argument("Batch upload requires whole native INT32 words");
        return {1,bytes/sizeof(std::int32_t),BufferTensorType::INT32,PhysicalMemoryOwner::ActivationTransportStaging,DeviceId::cpu()};
    }
    MoEOverlayActivationBatchStorage::MoEOverlayActivationBatchStorage(Config config):config_(std::move(config))
    {
        if(!config_.physical_memory_authority || !config_.context_resources || !config_.device.is_gpu() ||
           config_.identity.empty() || config_.shape.empty() || isGraphCaptureActive())
            throw std::invalid_argument("Batch storage requires original cold PMA/context/geometry");
        config_.context_resources->requireOriginalMemory(config_.physical_memory_authority);
        std::size_t words=1;
        for(const auto extent:config_.shape){
            if(!extent || extent>std::numeric_limits<std::size_t>::max()/words)throw std::overflow_error("Batch storage shape overflow");
            words*=extent;
        }
        if(words>std::numeric_limits<std::size_t>::max()/sizeof(std::int32_t))throw std::overflow_error("Batch storage byte overflow");
        bytes_=words*sizeof(std::int32_t);
        const auto declaration=workspaceRequirements(bytes_);
        workspace_=std::make_unique<DeviceWorkspaceManager>(config_.device,declaration.total_bytes_with_alignment(),
            config_.physical_memory_authority,PhysicalMemoryOwner::ActivationTransportStaging);
        if(!workspace_->allocate(declaration))throw std::runtime_error("Batch workspace materialization failed");
        lease_=workspace_->retainBuffer("activation_batch_storage",0,bytes_);
        if(config_.immutable_input)upload_=uploadDeclaration(bytes_).materialize(config_.physical_memory_authority);
    }
    MoEOverlayActivationBatchStorage::~MoEOverlayActivationBatchStorage()=default;
    bool MoEOverlayActivationBatchStorage::publishImmutableBytes(const void* source,std::size_t bytes,void* stream)
    {
        if(!config_.immutable_input || !source || bytes!=bytes_ || !upload_ || reinterpret_cast<std::uintptr_t>(stream)<=2)return false;
        if(published_)return std::memcmp(upload_->raw_data(),source,bytes)==0;
        std::memcpy(upload_->raw_mutable_data(),source,bytes);
        TransferEngine::instance().initializeWorkspaceMetadata(*lease_,
            std::span(static_cast<const std::byte*>(upload_->raw_data()),bytes),stream,*config_.context_resources);
        published_=true;return true;
    }
    bool MoEOverlayActivationBatchStorage::requireInput(void* stream)const
    {return config_.immutable_input && published_ && lease_ && reinterpret_cast<std::uintptr_t>(stream)>2;}
    bool MoEOverlayActivationBatchStorage::requireOutput(void* stream)const
    {return !config_.immutable_input && lease_ && reinterpret_cast<std::uintptr_t>(stream)>2;}

    MoEOverlayPersistentGraphStorage::MoEOverlayPersistentGraphStorage(
        Config config)
        : config_(std::move(config))
    {
        if (!config_.device.is_gpu() || config_.shape.empty() ||
            config_.identity.empty() ||
            std::any_of(
                config_.shape.begin(),
                config_.shape.end(),
                [](std::size_t extent) { return extent == 0u; }))
        {
            throw std::invalid_argument(
                "ExpertOverlay graph storage requires an exact GPU, positive shape, and identity");
        }

        switch (config_.type)
        {
        case MoEOverlayGraphStorageType::Int32:
            tensor_ = std::make_unique<INT32Tensor>(config_.shape);
            break;
        case MoEOverlayGraphStorageType::FP32:
            tensor_ = std::make_unique<FP32Tensor>(config_.shape);
            break;
        }
        if (!tensor_)
        {
            throw std::runtime_error(
                "ExpertOverlay graph storage could not construct its tensor owner");
        }

        TransferEngine::allocateDeviceStorage(tensor_.get(), config_.device);
        if (!tensor_->gpu_data_ptr())
        {
            throw std::runtime_error(
                "ExpertOverlay graph storage has no capture-stable device address for " +
                config_.identity);
        }
    }

    MoEOverlayPersistentGraphStorage::~MoEOverlayPersistentGraphStorage() =
        default;

    bool MoEOverlayPersistentGraphStorage::publishImmutableBytes(
        const void *bytes,
        std::size_t byte_count,
        void *stream)
    {
        if (!config_.immutable_input || !tensor_ || !bytes || !stream ||
            byte_count != tensor_->size_bytes())
        {
            LOG_ERROR(
                "[MoEOverlayPersistentGraphStorage] Invalid immutable publication"
                << " identity=" << config_.identity
                << " bytes=" << byte_count
                << " capacity=" << (tensor_ ? tensor_->size_bytes() : 0u)
                << " stream=" << stream);
            return false;
        }

        try
        {
            if (published_)
            {
                if (std::memcmp(tensor_->raw_data(), bytes, byte_count) != 0)
                {
                    LOG_ERROR(
                        "[MoEOverlayPersistentGraphStorage] Immutable graph metadata changed after publication"
                        << " identity=" << config_.identity);
                    return false;
                }
                TransferEngine::requireDeviceInput(
                    tensor_.get(), config_.device, stream);
                return true;
            }

            std::memcpy(tensor_->raw_mutable_data(), bytes, byte_count);
            TransferEngine::prepareDeviceInput(
                tensor_.get(), config_.device, stream);
            TransferEngine::requireDeviceInput(
                tensor_.get(), config_.device, stream);
            published_ = true;
            return true;
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoEOverlayPersistentGraphStorage] Immutable publication failed"
                << " identity=" << config_.identity
                << " error=" << error.what());
            return false;
        }
    }

    bool MoEOverlayPersistentGraphStorage::requireInput(void *stream) const
    {
        if (!config_.immutable_input || !published_ || !tensor_ || !stream)
            return false;
        try
        {
            TransferEngine::requireDeviceInput(
                tensor_.get(), config_.device, stream);
            return true;
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoEOverlayPersistentGraphStorage] Input stream validation failed"
                << " identity=" << config_.identity
                << " error=" << error.what());
            return false;
        }
    }

    bool MoEOverlayPersistentGraphStorage::requireOutput(void *stream) const
    {
        if (config_.immutable_input || !tensor_ || !stream)
            return false;
        try
        {
            TransferEngine::requireDeviceOutput(
                tensor_.get(), config_.device, stream);
            return true;
        }
        catch (const std::exception &error)
        {
            LOG_ERROR(
                "[MoEOverlayPersistentGraphStorage] Output stream validation failed"
                << " identity=" << config_.identity
                << " error=" << error.what());
            return false;
        }
    }

    void *MoEOverlayPersistentGraphStorage::deviceData() const noexcept
    {
        return tensor_ ? tensor_->gpu_data_ptr() : nullptr;
    }

    std::size_t MoEOverlayPersistentGraphStorage::sizeBytes() const noexcept
    {
        return tensor_ ? tensor_->size_bytes() : 0u;
    }

    bool MoEOverlayPersistentGraphStorage::allocated() const noexcept
    {
        return deviceData() != nullptr;
    }

    /**
     * @brief Own one endpoint-private grant at a stable CPU or GPU address.
     *
     * Construction is setup-only. TransferEngine completes zero initialization
     * on the actual original worker setup stream using its separate admitted
     * cold-publication event. Every grant keeps a distinct stable workspace
     * lease and exact CPU upload root. No per-family queues are created and no
     * inference-time reset uses this cold publication stream/event.
     */
    class MoEOverlayNodeLocalRankBatchTransport::DeviceGrantStorage final
    {
    public:
        /** @brief Allocate one exact lane/family grant under the original authority. */
        DeviceGrantStorage(DeviceId device,int participant_id,size_t family,
            const std::shared_ptr<PhysicalMemoryAuthority>& memory)
            :device_(device),participant_id_(participant_id),graph_family_ordinal_(family)
        {
            if(!memory || !device.is_valid() || participant_id<0)
                throw std::invalid_argument("Activation grant requires its original physical authority and exact lane identity");
            upload_=MoEOverlayActivationBatchResources::grantUploadDeclaration().materialize(memory);
            if(device.is_gpu()){
                original_=std::make_unique<PreparedGPUContextUsePermit>(
                    GPUDeviceContextPool::instance().retainExistingPreparedContext(device,memory));
                resources_=original_->worker()->prepareBatchCaptureDependencies(0,0,*original_);
                const auto declaration=MoEOverlayActivationBatchStorage::workspaceRequirements(sizeof(MoEOverlayActivationDeviceEpochGrant));
                workspace_=std::make_unique<DeviceWorkspaceManager>(device,declaration.total_bytes_with_alignment(),memory,
                    PhysicalMemoryOwner::ActivationTransportStaging);
                if(!workspace_->allocate(declaration))throw std::runtime_error("Activation grant original workspace materialization failed");
                lease_=workspace_->retainBuffer("activation_batch_storage",0,sizeof(MoEOverlayActivationDeviceEpochGrant));
                // This stream has no runtime/reset user: only the original
                // constructor zeroed the grant. Use the actual prepared setup
                // stream and retain the separate context publication event.
                // Its exact copy completes before any graph can embed a grant;
                // no per-family queue/event creator or hot synchronization is introduced.
                original_->worker()->submitAndWait([&]{
                    auto* stream=original_->worker()->defaultStream();
                    TransferEngine::instance().initializeWorkspaceMetadata(*lease_,
                        std::span(static_cast<const std::byte*>(upload_->raw_data()),sizeof(MoEOverlayActivationDeviceEpochGrant)),
                        stream,*resources_);
                });
                grant_=static_cast<MoEOverlayActivationDeviceEpochGrant*>(lease_->data());
            }else grant_=reinterpret_cast<MoEOverlayActivationDeviceEpochGrant*>(upload_->raw_mutable_data());
            if(!grant_)throw std::runtime_error("Activation grant materialized no original address");
        }
        /** @brief Workspace/CPU roots retire only after all graph users are gone. */
        ~DeviceGrantStorage()=default;
        /** @return Whether this is the exact originally declared lane/family. */
        bool matches(DeviceId device,int participant,size_t family)const noexcept{
            return device==device_ && participant==participant_id_ && family==graph_family_ordinal_;
        }
        /** @return Exact backend-local mutable request authority. */
        MoEOverlayActivationDeviceEpochGrant* grant()const noexcept{return grant_;}
        /** @return Completed cold publication event; CPU participants have no GPU edge. */
        void* initializationEvent()const noexcept{return resources_?resources_->coldPublicationEvent():nullptr;}
    private:
        DeviceId device_;int participant_id_;size_t graph_family_ordinal_;
        std::unique_ptr<PreparedGPUContextUsePermit> original_;
        std::shared_ptr<GPUCaptureDependencyRoster> resources_;
        std::unique_ptr<DeviceWorkspaceManager> workspace_;
        std::shared_ptr<const WorkspaceBufferLease> lease_;
        std::unique_ptr<TensorBase> upload_;
        MoEOverlayActivationDeviceEpochGrant* grant_=nullptr;
    };

    std::vector<MoEOverlayActivationGraphFamilyManifest>
    makeMoEOverlayActivationGraphFamilyManifests(
        const MoEOverlayInferenceGraphFamilyIdentity &graph_family)
    {
        if (!graph_family.valid())
        {
            throw std::invalid_argument(
                "MoE activation channel requires a valid retained graph family");
        }
        const auto role_bit = [](MoEOverlayInferenceGraphRole role)
        {
            return std::uint32_t{1}
                   << static_cast<std::uint32_t>(role);
        };

        std::vector<MoEOverlayActivationGraphFamilyManifest> manifests;
        manifests.reserve(1u + graph_family.mtp_source_layers.size());
        MoEOverlayActivationGraphFamilyManifest main;
        main.graph_role_mask =
            role_bit(MoEOverlayInferenceGraphRole::MainPrefill) |
            role_bit(MoEOverlayInferenceGraphRole::MainDecode) |
            role_bit(MoEOverlayInferenceGraphRole::MTPGroupedVerifier);
        main.model_layer_indices.reserve(
            static_cast<size_t>(graph_family.main_layer_count));
        for (int row = 0; row < graph_family.main_layer_count; ++row)
            main.model_layer_indices.push_back(graph_family.first_model_layer + row);
        manifests.push_back(std::move(main));

        for (const int source_layer : graph_family.mtp_source_layers)
        {
            manifests.push_back({
                .graph_role_mask =
                    role_bit(MoEOverlayInferenceGraphRole::MTPDraft),
                .model_layer_indices = {source_layer},
            });
        }
        return manifests;
    }

    class MoEOverlayNodeLocalRankBatchTransport::Mapping final
    {
    public:
        /** @return Exact original shared-matrix membership, never a caller count. */
        std::size_t participantCount() const noexcept { return participants_.size(); }
        /** @return Original first control row for this immutable family. */
        const MoEOverlayActivationEpochControl* familyControls(std::size_t family) const {
            if(family>=activation_family_count_)throw std::out_of_range("Original shared family controls are absent");
            return activation_controls_+family*participants_.size();
        }
        /** @return Actual mapped original roster for this target, shared across learned families. */
        std::span<MoEOverlayNativeInvocationSlot> originalNativeSlots(int participant_id) const
        {
            if(!layout_.geometry.original_native_slots)
                throw std::logic_error("Original native metadata requested from a host-ordered channel");
            const auto count=layout_.geometry.original_native_slots->slotCount();
            auto* first=at<MoEOverlayNativeInvocationSlot>(layout_.original_native_slots.offset);
            return {first+participantIndex(participant_id)*count,count};
        }
        explicit Mapping(const MoEOverlayRankBatchTransportConfig &config)
            : participants_(config.workspace->participantIds()),
              max_rows_(config.max_rows_per_participant),
              max_entries_(config.max_entries_per_participant),
              d_model_(config.d_model),
              top_k_(config.top_k),
              activation_family_count_(
                  config.activation_graph_families.size())
        {
            const auto *const topology = config.mpi_ctx->topology();
            if (!topology ||
                topology->node_shared_memory_namespace() == 0)
            {
                throw std::runtime_error(
                    "Node-local MoE channel requires a fresh physical-topology namespace");
            }
            channel_hash_ = channelHash(
                topology->node_shared_memory_namespace(), config);
            shm_name_ = sharedMemoryName(
                topology->node_shared_memory_namespace(), channel_hash_);
            const auto expected_layout =
                planMoEOverlayNodeLocalActivationLayout({
                    .participant_count = participants_.size(),
                    .max_rows_per_participant = max_rows_,
                    .max_entries_per_participant = max_entries_,
                    .d_model = d_model_,
                    .activation_graph_family_count =
                        activation_family_count_,
                    .return_layout = config.activation_layout.geometry.return_layout,
                    .original_native_slots = config.activation_layout.geometry.original_native_slots,
                });
            if (!config.activation_layout.valid() ||
                config.activation_layout != expected_layout)
            {
                throw std::invalid_argument(
                    "Node-local MoE channel runtime geometry disagrees with its admitted mapping layout");
            }
            layout_ = config.activation_layout;
            const auto rank=config.mpi_ctx->rank();
            std::size_t owned=rank==config.source_world_rank?layout_.sourceOwnedBytes():0;
            if(rank==config.target_world_rank){
                if(layout_.targetOwnedBytes()>std::numeric_limits<std::size_t>::max()-owned)
                    throw std::overflow_error("Activation mapping first-touch bytes overflow");
                owned+=layout_.targetOwnedBytes();
            }
            if(!config.physical_memory_authority || !owned)
                throw std::invalid_argument("Activation mapping requires original first-touch memory ownership");
            owned_mapping_claim_.emplace(config.physical_memory_authority->claimNewAllocation(
                DeviceId::cpu(),PhysicalMemoryOwner::ActivationTransportStaging,owned));
            try { mapOrCreate(config); }
            catch(...) {
                if(base_) { ::munmap(base_,layout_.mapping_bytes);base_=nullptr; }
                throw;
            }
        }

        ~Mapping()
        {
            if (base_)
            {
                ::munmap(base_, layout_.mapping_bytes);
                base_ = nullptr;
            }
        }

        Mapping(const Mapping &) = delete;
        Mapping &operator=(const Mapping &) = delete;

        size_t bytes() const noexcept { return layout_.mapping_bytes; }
        void *baseAddress() const noexcept { return base_; }
        const std::string &name() const { return file_.path(); }
        SharedPublication &dispatchPublication() const noexcept
        {
            return *dispatch_publication_;
        }
        SharedPublication &returnPublication() const noexcept
        {
            return *return_publication_;
        }

        bool waitFor(
            SharedPublication &publication,
            PublicationState expected,
            const char *operation,
            uint64_t *wait_ns,
            std::string *error) const
        {
            const auto begin = std::chrono::steady_clock::now();
            const auto deadline =
                begin + std::chrono::milliseconds(
                            collective_timeout_policy::
                                kDefaultCollectiveTimeoutMs);
            uint64_t spins = 0;
            while (true)
            {
                const auto state = static_cast<PublicationState>(
                    publication.state.load(std::memory_order_acquire));
                if (state == expected)
                {
                    if (wait_ns)
                    {
                        *wait_ns = static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - begin)
                                .count());
                    }
                    return true;
                }
                if (state == PublicationState::Aborted)
                {
                    if (error)
                        *error = std::string(operation) +
                                 " observed an aborted shared channel";
                    return false;
                }
                if ((++spins & 0x3fffU) == 0 &&
                    std::chrono::steady_clock::now() >= deadline)
                {
                    if (error)
                    {
                        *error = std::string(operation) +
                                 " timed out after " +
                                 std::to_string(
                                     collective_timeout_policy::
                                         kDefaultCollectiveTimeoutMs) +
                                 "ms";
                    }
                    return false;
                }
                cpuRelax();
            }
        }

        MoEOverlaySparseRows dispatchRows(int participant_id) const
        {
            const size_t index = participantIndex(participant_id);
            const auto &layout = layout_.participants[index];
            MoEOverlaySparseRows rows;
            rows.target_participant = participant_id;
            rows.d_model = d_model_;
            rows.top_k = top_k_;
            rows.row_capacity = max_rows_;
            rows.entry_capacity = max_entries_;
            rows.hidden_row_capacity = max_rows_;
            rows.hidden_payload_layout =
                MoEOverlayActivationHiddenPayloadLayout::CompactRows;
            rows.row_ids_host = at<int32_t>(layout.row_ids);
            rows.entry_offsets_host = at<int32_t>(layout.entry_offsets);
            rows.expert_ids_host = at<int32_t>(layout.expert_ids);
            rows.route_weights_host = at<float>(layout.route_weights);
            rows.original_route_slots_host =
                at<int32_t>(layout.original_route_slots);
            rows.compact_route_slots_host =
                at<int32_t>(layout.compact_route_slots);
            rows.hidden_rows_fp32 = at<float>(layout.hidden_rows);
            return rows;
        }

        MoEOverlayReturnRows returnRows(int participant_id) const
        {
            const size_t index = participantIndex(participant_id);
            const auto &layout = layout_.participants[index];
            MoEOverlayReturnRows rows;
            rows.source_participant = participant_id;
            rows.d_model = d_model_;
            rows.row_capacity = layout_.geometry.returnRowCapacity();
            rows.layout = layout_.geometry.return_layout;
            rows.row_ids_host = at<int32_t>(layout.return_row_ids);
            rows.output_rows_fp32 = at<float>(layout.output_rows);
            return rows;
        }

        /** @return Shared activation-only physical-row matrix. */
        float *sharedActivationHiddenRows() const noexcept
        {
            return at<float>(layout_.shared_dispatch_hidden_rows);
        }

        /** @return Original route-slot identities for one participant lane. */
        std::int32_t *originalRouteSlots(int participant_id) const
        {
            return at<std::int32_t>(
                layout_.participants[participantIndex(participant_id)]
                    .original_route_slots);
        }

        /** @return Follower-local compact route-slot identities for one lane. */
        std::int32_t *compactRouteSlots(int participant_id) const
        {
            return at<std::int32_t>(
                layout_.participants[participantIndex(participant_id)]
                    .compact_route_slots);
        }

        /** @return Shared original-route contribution matrix for this rank pair. */
        float *sharedCanonicalReturnRoutes() const noexcept
        {
            return at<float>(layout_.shared_return_route_rows);
        }

        SharedParticipantControl &control(size_t index) const
        {
            return controls_[index];
        }

        MoEOverlayActivationEpochControl &activationControl(
            int participant_id,
            size_t graph_family_ordinal) const
        {
            if (graph_family_ordinal >= activation_family_count_)
            {
                throw std::out_of_range(
                    "MoE shared activation graph-family ordinal is outside immutable topology");
            }
            const size_t participant_index = participantIndex(participant_id);
            return activation_controls_[
                graph_family_ordinal * participants_.size() +
                participant_index];
        }

        size_t activationFamilyCount() const noexcept
        {
            return activation_family_count_;
        }

        size_t offsetOf(const void *address, size_t bytes) const
        {
            if (!base_ || !address)
            {
                throw std::out_of_range(
                    "MoE shared activation alias requires a live mapped address");
            }
            const auto base = reinterpret_cast<std::uintptr_t>(base_);
            const auto value = reinterpret_cast<std::uintptr_t>(address);
            if (value < base)
            {
                throw std::out_of_range(
                    "MoE shared activation alias precedes the mapped region");
            }
            const size_t offset = static_cast<size_t>(value - base);
            if (offset > layout_.mapping_bytes ||
                bytes > layout_.mapping_bytes - offset)
            {
                throw std::out_of_range(
                    "MoE shared activation alias range exceeds the mapped region");
            }
            return offset;
        }

        size_t participantIndex(int participant_id) const
        {
            const auto found = std::lower_bound(
                participants_.begin(), participants_.end(), participant_id);
            if (found == participants_.end() || *found != participant_id)
                throw std::out_of_range(
                    "MoE shared channel participant is outside immutable topology");
            return static_cast<size_t>(found - participants_.begin());
        }

        bool dispatchPointersMatch(
            int participant_id,
            const MoEOverlaySparseRows &rows) const
        {
            const auto expected = dispatchRows(participant_id);
            return rows.row_capacity == expected.row_capacity &&
                   rows.entry_capacity == expected.entry_capacity &&
                   rows.row_ids_host == expected.row_ids_host &&
                   rows.entry_offsets_host == expected.entry_offsets_host &&
                   rows.expert_ids_host == expected.expert_ids_host &&
                   rows.route_weights_host == expected.route_weights_host &&
                   rows.original_route_slots_host ==
                       expected.original_route_slots_host &&
                   rows.compact_route_slots_host ==
                       expected.compact_route_slots_host &&
                   rows.hidden_rows_fp32 == expected.hidden_rows_fp32;
        }

        bool returnPointersMatch(
            int participant_id,
            const MoEOverlayReturnRows &rows) const
        {
            const auto expected = returnRows(participant_id);
            return rows.row_capacity == expected.row_capacity &&
                   rows.row_ids_host == expected.row_ids_host &&
                   rows.output_rows_fp32 == expected.output_rows_fp32;
        }

        void unlinkName() noexcept
        {
            try { if(file_.descriptor()>=0)file_.unlink(); }
            catch(const std::exception &error) {
                LOG_WARN("MoE owned shared activation name retained for ancestor cleanup: "<<error.what());
            }
        }

    private:
        /*
         * The transport exposes the exact initialization recipe through its
         * typed mapped-activation capability. Keep nonce derivation private to
         * Mapping while allowing that owning transport to return the recipe.
         */
        friend class MoEOverlayNodeLocalRankBatchTransport;

        template <typename T>
        T *at(size_t offset) const noexcept
        {
            return reinterpret_cast<T *>(
                static_cast<std::byte *>(base_) + offset);
        }

        /**
         * @brief First-touch one direction on its synchronous consumer socket.
         *
         * CUDA/HIP host registration pins the complete mapping and may fault
         * every sparse payload page from whichever rank registers first. That
         * defeats ordinary producer first-touch and was observed to place the
         * entire CUDA-to-ROCm channel on NUMA node zero. Both ranks therefore
         * touch disjoint page-aligned directions before either constructor may
         * register the mapping with a GPU driver. The rank launcher/topology
         * owns the current memory policy; no backend or socket number is
         * hard-coded here.
         *
         * @param config Immutable rank-pair topology and local-rank authority.
         * @throws std::runtime_error if the peer does not complete placement
         *         within the standard collective timeout.
         */
        void placeDirectionalPayloadPages(
            const MoEOverlayRankBatchTransportConfig &config)
        {
            const bool source =
                config.mpi_ctx->rank() == config.source_world_rank;
            const bool target =
                config.mpi_ctx->rank() == config.target_world_rank;
            const bool rank_local = config.endpoint_scope ==
                MoEOverlayActivationEndpointScope::RankLocalGPU;
            if (source == target && !(rank_local && source))
            {
                throw std::logic_error(
                    "MoE shared activation payload placement requires exactly one local endpoint role");
            }

            /* The designated source creator already first-touched the metadata
             * page family before publishing the initialized header. Include it
             * in this ownership total without writing live control words again. */
            size_t touched_bytes =
                source ? layout_.metadata_pages.bytes : 0u;
            if (target)
            {
                std::memset(
                    static_cast<std::byte *>(base_) +
                        layout_.shared_dispatch_pages.offset,
                    0,
                    layout_.shared_dispatch_pages.bytes);
                touched_bytes = checkedAdd(
                    touched_bytes,
                    layout_.shared_dispatch_pages.bytes,
                    "shared dispatch first-touch bytes");
            }
            for (const auto &participant : layout_.participants)
            {
                const auto touch = [&](const auto &range)
                {
                    std::memset(static_cast<std::byte *>(base_) + range.offset, 0, range.bytes);
                    touched_bytes = checkedAdd(touched_bytes, range.bytes,
                                               "directional first-touch bytes");
                };
                if (source)
                    touch(participant.return_pages);
                if (target)
                    touch(participant.dispatch_pages);
            }
            if (source)
            {
                std::memset(
                    static_cast<std::byte *>(base_) +
                        layout_.shared_return_pages.offset,
                    0,
                    layout_.shared_return_pages.bytes);
                touched_bytes = checkedAdd(
                    touched_bytes,
                    layout_.shared_return_pages.bytes,
                    "canonical return first-touch bytes");
            }

            const size_t expected_touched = rank_local
                ? checkedAdd(layout_.sourceOwnedBytes(), layout_.targetOwnedBytes(),
                             "rank-local original mapping pages")
                : (source ? layout_.sourceOwnedBytes() : layout_.targetOwnedBytes());
            if (touched_bytes != expected_touched)
            {
                throw std::logic_error(
                    "MoE shared activation first-touch work diverged from the admitted page ownership plan");
            }

            auto &local_ready =
                source ? header_->source_payload_pages_ready
                       : header_->target_payload_pages_ready;
            auto &peer_ready =
                source ? header_->target_payload_pages_ready
                       : header_->source_payload_pages_ready;
            local_ready.store(1u, std::memory_order_release);
            if (rank_local)
                peer_ready.store(1u, std::memory_order_release);

            const auto deadline =
                std::chrono::steady_clock::now() +
                std::chrono::milliseconds(
                    collective_timeout_policy::kDefaultCollectiveTimeoutMs);
            while (peer_ready.load(std::memory_order_acquire) == 0u)
            {
                if (std::chrono::steady_clock::now() >= deadline)
                {
                    throw std::runtime_error(
                        "MoE shared activation channel timed out waiting for peer directional NUMA placement");
                }
                cpuRelax();
            }

            PerfStatsCollector::addCounter(
                "memory",
                "moe_overlay_directional_first_touch_bytes",
                static_cast<double>(touched_bytes),
                "model_setup",
                "cpu",
                {{"consumer_role", source ? "continuation" : "follower"},
                 {"numa_node",
                  std::to_string(
                      config.mpi_ctx->topology()->placement().numa_node)},
                 {"world_rank", std::to_string(config.mpi_ctx->rank())}});
        }

        /** @brief Derive one exact participant/family channel contract. */
        MoEOverlayActivationEpochConfig activationConfig(
            const MoEOverlayRankBatchTransportConfig &config,
            size_t participant_index,
            size_t graph_family_ordinal) const
        {
            if (participant_index >= participants_.size() ||
                graph_family_ordinal >=
                    config.activation_graph_families.size())
            {
                throw std::out_of_range(
                    "MoE activation channel configuration index is outside immutable topology");
            }
            const size_t lane_index =
                graph_family_ordinal * participants_.size() +
                participant_index;
            if (lane_index >
                static_cast<size_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                throw std::overflow_error(
                    "MoE activation lane ordinal exceeds the shared ABI");
            }

            std::uint64_t nonce = channel_hash_;
            nonce = fnv1a(
                nonce,
                &participants_[participant_index],
                sizeof(participants_[participant_index]));
            nonce = fnv1a(
                nonce,
                &graph_family_ordinal,
                sizeof(graph_family_ordinal));
            if (nonce == 0u)
                nonce = 0x9e3779b97f4a7c15ull;

            const auto &family =
                config.activation_graph_families[graph_family_ordinal];
            const MoEOverlayActivationLaneEndpoint target{
                .world_rank=config.target_world_rank,.participant_id=participants_[participant_index],
                .tier_priority=config.target_tier_priority,.domain_ordinal=config.domain_ordinal};
            const auto return_role=originalCPUExpertShardReturnRole(config.original_cpu_joint_owners.get(),target,family.model_layer_indices);
            const auto cohort_target = originalCPUExpertShardCohortTarget(
                config.original_cpu_joint_owners.get(), target, family.model_layer_indices);
            nonce = fnv1a(nonce, &cohort_target, sizeof(cohort_target));
            if(return_role!=MoEOverlayActivationReturnRole::Ordinary)nonce=fnv1a(nonce,&return_role,sizeof(return_role));
            const auto prefill_wire_policy =
                (config.enable_gpu_prefill_fp16_wire &&
                 return_role == MoEOverlayActivationReturnRole::Ordinary)
                    ? (config.enable_gpu_decode_fixed_point_return
                           ? MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles
                           : MoEOverlayActivationPrefillWirePolicy::ExactQ8DecodeDispatch)
                    : ((config.enable_cpu_prefill_exact_q8_wire &&
                        (config.d_model % 32) == 0)
                           ? MoEOverlayActivationPrefillWirePolicy::ExactQ8DispatchAllRoles
                           : MoEOverlayActivationPrefillWirePolicy::FP32Canonical);
            if (prefill_wire_policy != MoEOverlayActivationPrefillWirePolicy::FP32Canonical)
                nonce = fnv1a(nonce, &prefill_wire_policy, sizeof(prefill_wire_policy));
            return {
                .channel_nonce = nonce,
                .topology_fingerprint_low = config.transaction_topology.topology_fingerprint_low,
                .topology_fingerprint_high = config.transaction_topology.topology_fingerprint_high,
                .workspace_generation = config.transaction_topology.workspace_generation,
                .source = config.source_endpoint,
                .target =
                    {
                        .world_rank = config.target_world_rank,
                        .participant_id = participants_[participant_index],
                        .tier_priority = config.target_tier_priority,
                        .domain_ordinal = config.domain_ordinal,
                    },
                .lane_ordinal = static_cast<std::uint32_t>(lane_index),
                .graph_role_mask = family.graph_role_mask,
                .model_layer_indices = family.model_layer_indices,
                .return_role = return_role,
                .cohort_target = cohort_target,
                .prefill_wire_policy = prefill_wire_policy,
            };
        }

        /** @brief Create/map and validate the exact sealed shared-channel ABI. */
        void mapOrCreate(const MoEOverlayRankBatchTransportConfig &config)
        {
            const bool creator=config.mpi_ctx->rank()==config.source_world_rank;
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(
                collective_timeout_policy::kDefaultCollectiveTimeoutMs);
            const std::array<int,2> participants{std::min(config.source_world_rank,config.target_world_rank),
                std::max(config.source_world_rank,config.target_world_rank)};
            file_=establishMoEOverlaySharedBacking(*config.mpi_ctx,{
                .kind=MoEOverlaySharedBackingKind::SealedActivationRows,
                .node_namespace=config.mpi_ctx->topology()->node_shared_memory_namespace(),
                .generation=config.transaction_topology.workspace_generation,
                .fingerprint_low=config.transaction_topology.topology_fingerprint_low,
                .fingerprint_high=config.transaction_topology.topology_fingerprint_high},
                config.source_world_rank,
                std::span<const int>(participants.data(),
                    config.endpoint_scope == MoEOverlayActivationEndpointScope::RankLocalGPU ? 1u : 2u),
                shm_name_,layout_.mapping_bytes);
            file_.requireExtent(layout_.mapping_bytes);
            base_ = ::mmap(
                nullptr,
                layout_.mapping_bytes,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                file_.descriptor(),
                0);
            if (base_ == MAP_FAILED)
            {
                base_ = nullptr;
                throw std::runtime_error(
                    "MoE shared activation channel mmap failed: " +
                    std::string(std::strerror(errno)));
            }
            header_ = static_cast<SharedChannelHeader *>(base_);
            dispatch_publication_ =
                at<SharedPublication>(layout_.dispatch_publication);
            return_publication_ =
                at<SharedPublication>(layout_.return_publication);
            controls_ =
                at<SharedParticipantControl>(layout_.participant_controls);
            activation_controls_ =
                at<MoEOverlayActivationEpochControl>(
                    layout_.activation_controls);

            if (creator)
            {
                /*
                 * Initialize metadata only. Payload pages are deliberately
                 * first-touched by their actual producer socket during setup
                 * or first use, avoiding one-sided NUMA placement.
                 */
                std::memset(base_, 0, layout_.metadata_pages.bytes);
                header_->magic = kSharedChannelMagic;
                header_->version = kSharedChannelVersion;
                header_->participant_count =
                    static_cast<uint32_t>(participants_.size());
                header_->activation_family_count = static_cast<uint32_t>(
                    activation_family_count_);
                header_->mapping_bytes = layout_.mapping_bytes;
                header_->channel_hash = channel_hash_;
                header_->max_rows_per_participant = max_rows_;
                header_->max_entries_per_participant = max_entries_;
                header_->d_model = d_model_;
                header_->top_k = top_k_;
                for (size_t index = 0; index < participants_.size(); ++index)
                    controls_[index].participant_id = participants_[index];
                for (size_t family = 0;
                     family < activation_family_count_;
                     ++family)
                {
                    for (size_t participant = 0;
                         participant < participants_.size();
                         ++participant)
                    {
                        MoEOverlayActivationEpochProtocol::initialize(
                            activation_controls_[
                                family * participants_.size() + participant],
                            activationConfig(config, participant, family));
                    }
                }
                header_->initialized.store(1, std::memory_order_release);
            }
            else
            {
                while (header_->initialized.load(std::memory_order_acquire) == 0)
                {
                    if (std::chrono::steady_clock::now() >= deadline)
                        throw std::runtime_error(
                            "MoE shared activation channel initialization timed out");
                    cpuRelax();
                }
            }

            if (header_->magic != kSharedChannelMagic ||
                header_->version != kSharedChannelVersion ||
                header_->participant_count != participants_.size() ||
                header_->activation_family_count !=
                    activation_family_count_ ||
                header_->mapping_bytes != layout_.mapping_bytes ||
                header_->channel_hash != channel_hash_ ||
                header_->max_rows_per_participant != max_rows_ ||
                header_->max_entries_per_participant != max_entries_ ||
                header_->d_model != d_model_ || header_->top_k != top_k_)
            {
                throw std::runtime_error(
                    "MoE shared activation channel ABI/geometry mismatch");
            }
            for (size_t index = 0; index < participants_.size(); ++index)
            {
                if (controls_[index].participant_id != participants_[index])
                    throw std::runtime_error(
                        "MoE shared activation channel participant topology mismatch");
            }
            for (size_t family = 0;
                 family < activation_family_count_;
                 ++family)
            {
                for (size_t participant = 0;
                     participant < participants_.size();
                     ++participant)
                {
                    const MoEOverlayActivationEpochProtocol validator(
                        activation_controls_[
                            family * participants_.size() + participant],
                        activationConfig(config, participant, family));
                    (void)validator;
                }
            }

            /* Complete both disjoint first-touch operations before the owning
             * transport returns and registers the whole mapping with CUDA/HIP.
             * Registration is the point at which drivers are allowed to pin
             * and fault pages, so this shared barrier is part of setup rather
             * than a hot-path synchronization. */
            placeDirectionalPayloadPages(config);

            PerfStatsCollector::addCounter(
                "memory",
                "moe_overlay_node_local_shared_channel_bytes",
                static_cast<double>(layout_.mapping_bytes),
                "model_setup",
                "cpu",
                {{"channel_hash", std::to_string(channel_hash_)},
                 {"activation_families",
                  std::to_string(activation_family_count_)},
                 {"participants", std::to_string(participants_.size())},
                 {"world_rank", std::to_string(config.mpi_ctx->rank())}});
        }

        std::vector<int> participants_;
        size_t max_rows_ = 0;
        size_t max_entries_ = 0;
        int d_model_ = 0;
        int top_k_ = 0;
        size_t activation_family_count_ = 0;
        /** Planner-owned mapping offsets and NUMA page partition. */
        MoEOverlayNodeLocalActivationLayout layout_;
        uint64_t channel_hash_ = 0;
        std::string shm_name_;
        std::optional<PhysicalMemoryAllocationLease> owned_mapping_claim_; ///< Original physical pages, released after munmap.
        MPISessionOwner::SharedFile file_;
        void *base_ = nullptr;
        SharedChannelHeader *header_ = nullptr;
        SharedPublication *dispatch_publication_ = nullptr;
        SharedPublication *return_publication_ = nullptr;
        SharedParticipantControl *controls_ = nullptr;
        MoEOverlayActivationEpochControl *activation_controls_ = nullptr;
    };

    namespace
    {
        /** @brief Validate both exact GPU roles before any original channel allocation. */
        void requireRankLocalGPUConfig(const MoEOverlayRankBatchTransportConfig &config)
        {
        if (!config.mpi_ctx || config.source_world_rank < 0 ||
            config.source_world_rank != config.target_world_rank ||
            config.mpi_ctx->rank() != config.source_world_rank ||
            config.local_lanes.empty() || !config.workspace ||
            !config.rank_local_source_device.is_gpu())
        {
            throw std::invalid_argument(
                "Rank-local GPU activation requires original same-rank endpoint membership");
        }
        for (const int participant : config.workspace->participantIds())
        {
            std::vector<DeviceId> devices;
            for (const auto &lane : config.local_lanes)
                if (lane.participant_id == participant)
                    devices.push_back(lane.device);
            if (devices.size() != 2u || !devices[0].is_gpu() || !devices[1].is_gpu() ||
                devices[0] == devices[1] ||
                std::count(devices.begin(), devices.end(), config.rank_local_source_device) != 1)
            {
                throw std::invalid_argument(
                    "Rank-local activation requires both distinct original GPU grants for every target");
            }
        }
        }
    } // namespace

    MoEOverlayNodeLocalRankBatchTransport::
        MoEOverlayNodeLocalRankBatchTransport(
            MoEOverlayRankBatchTransportConfig config)
        : config_(std::move(config))
    {
        switch (config_.endpoint_scope)
        {
        case MoEOverlayActivationEndpointScope::RankLocalGPU:
            requireRankLocalGPUConfig(config_);
            break;
        case MoEOverlayActivationEndpointScope::DistinctRanks:
            break;
        default:
            throw std::invalid_argument("Invalid ExpertOverlay endpoint ownership scope");
        }
        if (!config_.mpi_ctx || !config_.workspace ||
            config_.source_world_rank < 0 ||
            config_.target_world_rank < 0 ||
            ((config_.source_world_rank == config_.target_world_rank) !=
             (config_.endpoint_scope == MoEOverlayActivationEndpointScope::RankLocalGPU)) ||
            config_.source_world_rank >= config_.mpi_ctx->world_size() ||
            config_.target_world_rank >= config_.mpi_ctx->world_size() ||
            (config_.mpi_ctx->rank() != config_.source_world_rank &&
             config_.mpi_ctx->rank() != config_.target_world_rank) ||
            config_.max_rows_per_participant == 0 ||
            config_.max_entries_per_participant == 0 ||
            config_.d_model <= 0 || config_.top_k <= 0 ||
            config_.tier_index < 0 || config_.domain_ordinal < 0 ||
            config_.channel_identity.empty() ||
            config_.transaction_slot_count == 0 ||
            !config_.transaction_topology.valid() ||
            config_.transaction_topology.source_world_rank !=
                config_.source_world_rank ||
            config_.transaction_topology.target_world_rank !=
                config_.target_world_rank ||
            !config_.source_endpoint.valid() ||
            config_.source_endpoint.world_rank !=
                config_.source_world_rank ||
            config_.activation_graph_families.empty() ||
            config_.activation_graph_families.size() >
                static_cast<size_t>(
                    std::numeric_limits<std::uint32_t>::max()) ||
            !config_.activation_layout.valid() ||
            config_.local_lanes.empty() || !config_.physical_memory_authority ||
            config_.physical_memory_authority->worldRank()!=config_.mpi_ctx->rank())
        {
            throw std::invalid_argument(
                "Node-local MoE rank-batch transport requires a complete rank, topology, and geometry contract");
        }
        if (std::any_of(
                config_.activation_graph_families.begin(),
                config_.activation_graph_families.end(),
                [](const auto &family) { return !family.valid(); }))
        {
            throw std::invalid_argument(
                "Node-local MoE activation channel requires valid retained graph-family manifests");
        }
        std::vector<DeviceId> local_devices;
        std::set<std::pair<int, DeviceId>> unique_local_lanes;
        for (const auto &lane : config_.local_lanes)
        {
            if (!lane.valid() ||
                std::find(
                    config_.workspace->participantIds().begin(),
                    config_.workspace->participantIds().end(),
                    lane.participant_id) ==
                    config_.workspace->participantIds().end() ||
                !unique_local_lanes.emplace(
                    lane.participant_id, lane.device).second)
            {
                throw std::invalid_argument(
                    "Node-local MoE activation channel requires unique planner-declared participant/device lanes");
            }
            if (std::find(
                    local_devices.begin(), local_devices.end(), lane.device) ==
                local_devices.end())
            {
                local_devices.push_back(lane.device);
            }
        }
        const auto *const topology = config_.mpi_ctx->topology();
        if (!topology ||
            !topology->same_node(
                config_.source_world_rank,
                config_.target_world_rank))
        {
            throw std::runtime_error(
                "Node-local MoE shared activation channel cannot bind ranks on different physical nodes");
        }
        mapping_ = std::make_shared<Mapping>(config_);
        try
        {
            mapped_region_ = transfer_engine_.registerExternalMappedHostRegion(
                mapping_->baseAddress(),
                mapping_->bytes(),
                local_devices,
                mapping_);
        }
        catch (...)
        {
            if (config_.mpi_ctx->rank() == config_.source_world_rank)
                mapping_->unlinkName();
            throw;
        }

        /*
         * Materialize every planner-declared grant before any model graph can
         * request a lane. Migration may make an initially empty participant
         * active, so every declared lane and main/MTP retained family needs its
         * own serially reusable endpoint state at a capture-stable address.
         * The lane planner deliberately forbids a device-by-participant
         * Cartesian product: such grants could allocate staging that admission
         * never priced and that no production graph can legally request.
         */
        device_grants_.reserve(
            config_.local_lanes.size() *
            config_.activation_graph_families.size());
        for (const auto &lane : config_.local_lanes)
        {
            for (size_t family = 0u;
                 family < config_.activation_graph_families.size();
                 ++family)
            {
                device_grants_.push_back(
                    std::make_unique<DeviceGrantStorage>(
                        lane.device,
                        lane.participant_id,
                        family,
                        config_.physical_memory_authority));
            }
        }
        dispatch_ledger_.resize(config_.transaction_slot_count);
        return_ledger_.resize(config_.transaction_slot_count);
    }

    MoEOverlayNodeLocalRankBatchTransport::~MoEOverlayNodeLocalRankBatchTransport()
    {
        if (config_.mpi_ctx &&
            config_.mpi_ctx->rank() == config_.source_world_rank && mapping_)
        {
            mapping_->unlinkName();
        }
    }

    int MoEOverlayNodeLocalRankBatchTransport::sourceWorldRank() const noexcept
    {
        return config_.source_world_rank;
    }

    int MoEOverlayNodeLocalRankBatchTransport::targetWorldRank() const noexcept
    {
        return config_.target_world_rank;
    }

    int MoEOverlayNodeLocalRankBatchTransport::localWorldRank() const noexcept
    {
        return config_.mpi_ctx ? config_.mpi_ctx->rank() : -1;
    }

    const std::vector<int> &
    MoEOverlayNodeLocalRankBatchTransport::participantIds() const noexcept
    {
        return config_.workspace->participantIds();
    }

    MoEOverlaySparseRows
    MoEOverlayNodeLocalRankBatchTransport::sharedDispatchRows(
        int participant_id) const
    {
        return mapping_->dispatchRows(participant_id);
    }

    MoEOverlayReturnRows
    MoEOverlayNodeLocalRankBatchTransport::sharedReturnRows(
        int participant_id) const
    {
        return mapping_->returnRows(participant_id);
    }

    size_t MoEOverlayNodeLocalRankBatchTransport::mappedBytes() const noexcept
    {
        return mapping_ ? mapping_->bytes() : 0;
    }

    size_t MoEOverlayNodeLocalRankBatchTransport::
        activationGraphFamilyCount() const noexcept
    {
        return mapping_ ? mapping_->activationFamilyCount() : 0u;
    }

    std::uint32_t MoEOverlayNodeLocalRankBatchTransport::
        activationStageOrdinal(
            size_t graph_family_ordinal,
            std::int32_t model_layer_index) const
    {
        if (graph_family_ordinal >=
            config_.activation_graph_families.size())
        {
            throw std::out_of_range(
                "ExpertOverlay activation graph-family ordinal is outside the channel manifest");
        }
        const auto &layers =
            config_.activation_graph_families[graph_family_ordinal]
                .model_layer_indices;
        const auto found = std::find(
            layers.begin(), layers.end(), model_layer_index);
        if (found == layers.end())
        {
            throw std::out_of_range(
                "ExpertOverlay model layer is absent from the selected activation graph family");
        }
        return static_cast<std::uint32_t>(
            std::distance(layers.begin(), found));
    }

    MoEOverlayActivationEpochControl &
    MoEOverlayNodeLocalRankBatchTransport::activationEpochControl(
        int target_participant_id,
        size_t graph_family_ordinal) const
    {
        if (!mapping_)
        {
            throw std::logic_error(
                "MoE activation epoch control requested from an unmapped transport");
        }
        return mapping_->activationControl(
            target_participant_id, graph_family_ordinal);
    }

    MoEOverlayActivationEpochConfig
    MoEOverlayNodeLocalRankBatchTransport::activationEpochConfig(
        int target_participant_id,
        size_t graph_family_ordinal) const
    {
        const auto found = std::find(
            config_.workspace->participantIds().begin(),
            config_.workspace->participantIds().end(),
            target_participant_id);
        if (found == config_.workspace->participantIds().end())
        {
            throw std::out_of_range(
                "ExpertOverlay activation scheduler requested an unknown participant");
        }
        if (!mapping_)
        {
            throw std::logic_error(
                "ExpertOverlay activation scheduler requested an unmapped channel");
        }
        return mapping_->activationConfig(
            config_,
            static_cast<size_t>(std::distance(
                config_.workspace->participantIds().begin(), found)),
            graph_family_ordinal);
    }

    std::shared_ptr<const MappedHostTransferRegion>
    MoEOverlayNodeLocalRankBatchTransport::mappedTransferRegion() const noexcept
    {
        return mapped_region_;
    }

    size_t MoEOverlayNodeLocalRankBatchTransport::mappedOffset(
        const void *shared_host_address,
        size_t bytes) const
    {
        if (!mapping_)
        {
            throw std::logic_error(
                "MoE shared activation offset requested from an unmapped transport");
        }
        return mapping_->offsetOf(shared_host_address, bytes);
    }

    void *MoEOverlayNodeLocalRankBatchTransport::mappedDeviceAlias(
        DeviceId device,
        const void *shared_host_address,
        size_t bytes) const
    {
        if (!mapped_region_)
        {
            throw std::logic_error(
                "MoE shared activation alias requested before device registration");
        }
        const size_t offset = mappedOffset(shared_host_address, bytes);
        if (!mapped_region_->contains(offset, bytes))
        {
            throw std::out_of_range(
                "MoE shared activation alias range exceeds registered pages");
        }
        return mapped_region_->deviceAlias(device, offset);
    }

    const std::optional<MoEOverlayInferenceOriginalSlotGeometry>&
    MoEOverlayNodeLocalRankBatchTransport::originalNativeSlotGeometry() const noexcept
    { return config_.activation_layout.geometry.original_native_slots; }

    void MoEOverlayNodeLocalRankBatchTransport::bindOriginalNativeSlots(
        std::shared_ptr<const MoEOverlayInferenceOriginalSlotDomain> domain)
    {
        const auto& geometry=originalNativeSlotGeometry();
        if(!geometry || !domain || domain->geometry()!=*geometry ||
            domain->topologyIdentity()!=config_.transaction_topology ||
            config_.endpoint_scope!=MoEOverlayActivationEndpointScope::RankLocalGPU ||
            !config_.mpi_ctx || config_.mpi_ctx->world_size()!=1 ||
            std::any_of(config_.local_lanes.begin(),config_.local_lanes.end(),
                [](const auto& lane){return !lane.device.is_gpu();}))
            throw std::logic_error("Original native channel binding differs from its planned rank-local GPU roster/authority");
        if(original_slot_domain_ && (original_slot_domain_.get()!=domain.get() ||
            original_slot_domain_.owner_before(domain) || domain.owner_before(original_slot_domain_)))
            throw std::logic_error("Original native channel cannot replace its retained original protocol domain");
        original_slot_domain_=std::move(domain);
    }

    MoEOverlayNativeInvocationSlot& MoEOverlayNodeLocalRankBatchTransport::originalNativeRecord(
        const MoEOverlayInferenceOriginalSlot& original,int target_participant_id) const
    {
        if(!original_slot_domain_ || original.domain().get()!=original_slot_domain_.get() ||
            original.domain().owner_before(original_slot_domain_) || original_slot_domain_.owner_before(original.domain()))
            throw std::logic_error("Original native invocation has a foreign or absent bound protocol authority");
        original_slot_domain_->requireCurrent(original);
        auto slots=mapping_->originalNativeSlots(target_participant_id);
        if(original.index()>=slots.size())throw std::logic_error("Original native invocation index exceeds its admitted physical roster");
        return slots[original.index()];
    }

    void MoEOverlayNodeLocalRankBatchTransport::requireOriginalNativeIdentity(
        const MoEOverlayInferenceOriginalSlot& original,const MoEOverlayNativeInvocationSlot& record,
        int target_participant_id,const MoEOverlayActivationEpochIdentity& identity) const
    {
        const auto published=std::atomic_ref(const_cast<std::uint64_t&>(record.published_generation)).load(std::memory_order_acquire);
        if(record.abi_version!=kMoEOverlayNativeInvocationABIVersion ||
            record.original_slot_index!=original.index() || identity.original_slot_index!=original.index() ||
            published!=identity.epoch_generation || record.identity!=identity ||
            identity.target_participant_id!=target_participant_id ||
            identity.request_generation!=original.ticket().request_generation || identity.command_id!=original.ticket().command_id ||
            identity.transaction_ordinal!=original.ticket().transaction_ordinal)
            throw std::logic_error("Original native invocation immutable identity is stale, partial or relabelled");
    }

    MoEOverlayActivationEpochIdentity MoEOverlayNodeLocalRankBatchTransport::publishOriginalNativeInvocation(
        const MoEOverlayInferenceOriginalSlot& original,int target_participant_id,std::size_t graph_family_ordinal,
        std::uint64_t epoch_generation,std::uint64_t timeout_not_before_ns)
    {
        if(!timeout_not_before_ns)throw std::logic_error("Original native admission requires its original watchdog lower bound");
        auto& record=originalNativeRecord(original,target_participant_id);
        MoEOverlayActivationEpochProtocol immutable(activationEpochControl(target_participant_id,graph_family_ordinal),
            activationEpochConfig(target_participant_id,graph_family_ordinal));
        const auto identity=immutable.describeOriginalNativeSubmission(original,epoch_generation);
        // Original Abort/retire cannot race the release publication. Only CPU
        // immutable metadata writes occur under this original protocol lock.
        original_slot_domain_->withActiveAdmission(original,[&] {
            if(std::atomic_ref(record.published_generation).load(std::memory_order_acquire)!=0u)
                throw std::logic_error("Original native invocation reused metadata before aggregate physical retirement");
            record={};record.identity=identity;record.original_slot_index=original.index();
            record.timeout_not_before_ns=timeout_not_before_ns;
            std::atomic_ref(record.published_generation).store(epoch_generation,std::memory_order_release);
        });
        return identity;
    }

    void MoEOverlayNodeLocalRankBatchTransport::cancelOriginalNativeInvocation(
        const MoEOverlayInferenceOriginalSlot& original,int target_participant_id,
        const MoEOverlayActivationEpochIdentity& identity)
    {
        auto& record=originalNativeRecord(original,target_participant_id);
        requireOriginalNativeIdentity(original,record,target_participant_id,identity);
        std::atomic_ref(record.cancelled_generation).store(identity.epoch_generation,std::memory_order_release);
        const auto family=identity.lane_ordinal/participantIds().size();
        auto& control=activationEpochControl(target_participant_id,family);
        if(control.channel.channel_nonce!=identity.channel_nonce)
            throw std::logic_error("Original native cancellation changed its actual frozen channel");
        // Failure is absorbing for every already issued invocation in this lane.
        // It never clears state or manufactures successful packet completion.
        std::atomic_ref(control.admission.code).store(static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::ExplicitAbort),std::memory_order_relaxed);
        std::atomic_ref(control.admission.state).store(static_cast<std::uint32_t>(MoEOverlayActivationAdmissionState::Failed),std::memory_order_release);
        for(auto& bank:control.buffers) {
            std::atomic_ref(bank.dispatch_signal.value).store(kMoEOverlayActivationAbortTimeline,std::memory_order_release);
            std::atomic_ref(bank.return_signal.value).store(kMoEOverlayActivationAbortTimeline,std::memory_order_release);
        }
        std::atomic_ref(control.admission.ready_signal).store(kMoEOverlayActivationAbortTimeline,std::memory_order_release);
    }

    MoEOverlayActivationEpochTraffic MoEOverlayNodeLocalRankBatchTransport::completedOriginalNativeInvocation(
        const MoEOverlayInferenceOriginalSlot& original,int target_participant_id,
        const MoEOverlayActivationEpochIdentity& identity) const
    {
        const auto& record=originalNativeRecord(original,target_participant_id);
        requireOriginalNativeIdentity(original,record,target_participant_id,identity);
        if(std::atomic_ref(const_cast<std::uint64_t&>(record.cancelled_generation)).load(std::memory_order_acquire)!=0u ||
            std::atomic_ref(const_cast<std::uint64_t&>(record.continuation.retired_generation)).load(std::memory_order_acquire)!=identity.epoch_generation ||
            std::atomic_ref(const_cast<std::uint64_t&>(record.follower.retired_generation)).load(std::memory_order_acquire)!=identity.epoch_generation ||
            !moeOverlayNativeInvocationEndpointRetired(record.continuation,identity) ||
            !moeOverlayNativeInvocationEndpointRetired(record.follower,identity))
            throw std::logic_error("Original native traffic requires two successful exact post-payload receipts");
        std::string error;
        const auto traffic=MoEOverlayActivationEpochProtocol::completedSnapshotTraffic(identity,identity.return_role,
            record.continuation.status,record.follower.status,&error);
        if(!traffic)throw std::logic_error("Original native traffic rejected immutable terminal snapshots: "+error);
        return *traffic;
    }

    void MoEOverlayNodeLocalRankBatchTransport::clearOriginalNativeInvocation(
        const MoEOverlayOriginalNativeInvocationRetirement& retired,int target_participant_id,
        const MoEOverlayActivationEpochIdentity& identity)
    {
        const auto& original=retired.originalSlot();
        auto& record=originalNativeRecord(original,target_participant_id);
        requireOriginalNativeIdentity(original,record,target_participant_id,identity);
        (void)completedOriginalNativeInvocation(original,target_participant_id,identity);
        // The unforgeable runner permit follows ALL actual native observations.
        // Current lane post-payload markers are separate and intentionally persist.
        record={};
    }

    MoEOverlayMappedActivationDeviceLane
    MoEOverlayNodeLocalRankBatchTransport::activationDeviceLane(
        int target_participant_id,
        size_t graph_family_ordinal,
        DeviceId device) const
    {
        if (!device.is_valid() || !mapped_region_ ||
            !mapped_region_->hasDevice(device))
        {
            throw std::invalid_argument(
                "MoE activation device lane requires one planner-declared local endpoint");
        }

        auto &control = activationEpochControl(
            target_participant_id, graph_family_ordinal);
        const MoEOverlaySparseRows dispatch_rows =
            sharedDispatchRows(target_participant_id);
        const MoEOverlayReturnRows return_rows =
            sharedReturnRows(target_participant_id);

        const auto alias = [&](const void *host_address, size_t bytes)
        {
            return mappedDeviceAlias(device, host_address, bytes);
        };
        const auto dispatch_row_bytes =
            dispatch_rows.row_capacity * sizeof(std::int32_t);
        const auto dispatch_offset_bytes =
            (dispatch_rows.row_capacity + 1u) * sizeof(std::int32_t);
        const auto entry_id_bytes =
            dispatch_rows.entry_capacity * sizeof(std::int32_t);
        const auto entry_weight_bytes =
            dispatch_rows.entry_capacity * sizeof(float);
        const auto entry_route_slot_bytes =
            dispatch_rows.entry_capacity * sizeof(std::int32_t);
        const auto activation_bytes =
            dispatch_rows.row_capacity *
            static_cast<size_t>(dispatch_rows.d_model) * sizeof(float);
        const auto return_route_activation_bytes =
            dispatch_rows.entry_capacity *
            static_cast<size_t>(return_rows.d_model) * sizeof(float);
        float *const shared_activation_rows =
            mapping_->sharedActivationHiddenRows();
        float *const shared_canonical_return_routes =
            mapping_->sharedCanonicalReturnRoutes();

        const auto grant_owner = std::find_if(
            device_grants_.begin(),
            device_grants_.end(),
            [&](const auto &candidate)
            {
                return candidate && candidate->matches(
                                        device,
                                        target_participant_id,
                                        graph_family_ordinal);
            });
        if (grant_owner == device_grants_.end())
        {
            throw std::logic_error(
                "MoE activation lane has no endpoint-private device grant");
        }

        MoEOverlayNativeInvocationDeviceBinding native;
        if(originalNativeSlotGeometry()) {
            const auto slots=mapping_->originalNativeSlots(target_participant_id);
            if(slots.size()>std::numeric_limits<std::uint32_t>::max())
                throw std::logic_error("Original native mapped roster exceeds its fixed-width capture ABI");
            native={.policy=MoEOverlayActivationAdmissionPolicy::OriginalNativeSlots,
                .original_slots=static_cast<MoEOverlayNativeInvocationSlot*>(alias(slots.data(),slots.size_bytes())),
                .original_slot_count=static_cast<std::uint32_t>(slots.size())};
        }

        MoEOverlayMappedActivationDeviceLane lane{
            .device = device,
            .target_participant_id = target_participant_id,
            .graph_family_ordinal = graph_family_ordinal,
            .mapped_region = mapped_region_,
            .shared_dispatch_consumer_count = mapping_->participantCount(),
            .shared_dispatch_controls_device = static_cast<const MoEOverlayActivationEpochControl*>(alias(
                mapping_->familyControls(graph_family_ordinal),mapping_->participantCount()*sizeof(MoEOverlayActivationEpochControl))),
            .shared_dispatch_hidden_rows_fp32 =
                static_cast<float *>(alias(
                    shared_activation_rows, activation_bytes)),
            .control_host = &control,
            .control_device = static_cast<MoEOverlayActivationEpochControl *>(
                alias(&control, sizeof(control))),
            .grant_device = (*grant_owner)->grant(),
            .original_invocations = native,
            .retained_stage_count = control.channel.stage_count,
            .grant_initialization_event =
                (*grant_owner)->initializationEvent(),
            .dispatch = {
                .row_ids = static_cast<std::int32_t *>(alias(
                    dispatch_rows.row_ids_host, dispatch_row_bytes)),
                .entry_offsets = static_cast<std::int32_t *>(alias(
                    dispatch_rows.entry_offsets_host,
                    dispatch_offset_bytes)),
                .expert_ids = static_cast<std::int32_t *>(alias(
                    dispatch_rows.expert_ids_host, entry_id_bytes)),
                .route_weights = static_cast<float *>(alias(
                    dispatch_rows.route_weights_host,
                    entry_weight_bytes)),
                .original_route_slots = static_cast<std::int32_t *>(alias(
                    dispatch_rows.original_route_slots_host,
                    entry_route_slot_bytes)),
                .compact_route_slots = static_cast<std::int32_t *>(alias(
                    dispatch_rows.compact_route_slots_host,
                    entry_route_slot_bytes)),
                .hidden_rows_fp32 = static_cast<float *>(alias(
                    dispatch_rows.hidden_rows_fp32, activation_bytes)),
                .row_capacity = dispatch_rows.row_capacity,
                .entry_capacity = dispatch_rows.entry_capacity,
                .d_model = dispatch_rows.d_model,
                .top_k = dispatch_rows.top_k,
            },
            .returned = {
                .canonical_route_contributions_fp32 =
                    static_cast<float *>(alias(
                        shared_canonical_return_routes,
                        return_route_activation_bytes)),
                .route_slot_capacity = dispatch_rows.entry_capacity,
                .d_model = return_rows.d_model,
                .row_wide_flags =
                    return_rows.row_ids_host && return_rows.row_capacity > 0u
                        ? static_cast<std::int32_t *>(alias(
                              return_rows.row_ids_host,
                              return_rows.row_capacity * sizeof(std::int32_t)))
                        : nullptr,
            },
            .dispatch_hidden_offset = mappedOffset(
                dispatch_rows.hidden_rows_fp32, activation_bytes),
            .shared_dispatch_hidden_offset = mappedOffset(
                shared_activation_rows, activation_bytes),
            .return_output_offset = mappedOffset(
                shared_canonical_return_routes,
                return_route_activation_bytes),
            .admission_signal_offset = mappedOffset(
                &control.admission.ready_signal,
                sizeof(control.admission.ready_signal)),
        };

        for (std::uint32_t bank = 0u;
             bank < kMoEOverlayActivationBufferCount;
             ++bank)
        {
            lane.dispatch_signal_offsets[bank] = mappedOffset(
                &control.buffers[bank].dispatch_signal.value,
                sizeof(control.buffers[bank].dispatch_signal.value));
            lane.return_signal_offsets[bank] = mappedOffset(
                &control.buffers[bank].return_signal.value,
                sizeof(control.buffers[bank].return_signal.value));
        }
        if (!lane.valid())
        {
            throw std::logic_error(
                "MoE activation device lane resolved an incomplete mapped graph identity");
        }
        return lane;
    }

    bool MoEOverlayNodeLocalRankBatchTransport::claimTransaction(
        const MoEOverlayRankBatchKey &key,
        std::vector<std::optional<MoEOverlayRankBatchKey>> &ledger,
        std::string *error)
    {
        if (!key.isValid() || ledger.empty())
        {
            if (error)
                *error = "shared rank-batch transaction key or ledger is invalid";
            return false;
        }
        const size_t first = static_cast<size_t>(key.sequence % ledger.size());
        for (size_t probe = 0; probe < ledger.size(); ++probe)
        {
            auto &slot = ledger[(first + probe) % ledger.size()];
            if (!slot)
            {
                slot = key;
                return true;
            }
            if (slot->sequence != key.sequence)
                continue;
            if (*slot == key)
            {
                if (error)
                    *error = "stale shared rank-batch transaction key reuse rejected";
                return false;
            }
            slot = key;
            return true;
        }
        if (error)
            *error = "shared rank-batch ledger has no graph-sequence slot";
        return false;
    }

    MoEOverlayCollectiveResult
    MoEOverlayNodeLocalRankBatchTransport::exchangeDispatch(
        const MoEOverlayRankBatchKey &key,
        std::span<const MoEOverlaySparseRows *const> outbound,
        std::span<MoEOverlaySparseRows *const> inbound)
    {
        MoEOverlayCollectiveResult result;
        if (config_.endpoint_scope == MoEOverlayActivationEndpointScope::RankLocalGPU)
        {
            result.ok = false;
            result.error = "Rank-local GPU activation requires its exact device endpoint protocol";
            return result;
        }
        InFlightGuard guard(in_flight_);
        if (!guard.acquired())
        {
            result.ok = false;
            result.error_code = 1;
            result.error = "concurrent reuse of one shared rank-batch channel object is forbidden";
            return result;
        }
        if (key.direction != MoEOverlayCollectiveDirection::Dispatch ||
            key.source_world_rank != config_.source_world_rank ||
            key.target_world_rank != config_.target_world_rank ||
            !claimTransaction(key, dispatch_ledger_, &result.error))
        {
            result.ok = false;
            result.error_code = 2;
            if (result.error.empty())
                result.error = "dispatch key does not match shared channel topology";
            return result;
        }

        using Clock = std::chrono::steady_clock;
        const bool timing = PerfStatsCollector::isDomainEnabled(
            "moe_overlay_transport");
        const auto begin = timing ? Clock::now() : Clock::time_point{};
        uint64_t wait_ns = 0;
        size_t logical_bytes = 0;
        auto &publication = mapping_->dispatchPublication();
        const bool source = localWorldRank() == sourceWorldRank();
        if (source)
        {
            if (!inbound.empty() ||
                outbound.size() != participantIds().size() ||
                pending_return_dispatch_key_)
            {
                result.ok = false;
                result.error_code = 3;
                result.error = "shared dispatch source has invalid row roles or an unmatched return";
                return result;
            }
            if (publication.state.load(std::memory_order_acquire) !=
                static_cast<uint32_t>(PublicationState::Empty))
            {
                result.ok = false;
                result.error_code = 3;
                result.error = "shared dispatch producer reached a non-empty slot before writing";
                return result;
            }
            for (size_t index = 0; index < outbound.size(); ++index)
            {
                const auto *rows = outbound[index];
                const int participant = participantIds()[index];
                if (!rows ||
                    !mapping_->dispatchPointersMatch(participant, *rows) ||
                    rows->target_participant != participant ||
                    rows->d_model != config_.d_model ||
                    rows->top_k != config_.top_k ||
                    rows->live_row_count > rows->row_capacity ||
                    rows->live_entry_count > rows->entry_capacity ||
                    ((rows->live_row_count != 0 ||
                      rows->live_entry_count != 0) &&
                     rows->residency_epoch == 0))
                {
                    result.ok = false;
                    result.error_code = 4;
                    result.error = "shared dispatch source row view violates immutable storage or geometry";
                    return result;
                }
                auto &control = mapping_->control(index);
                control.dispatch_source_participant = rows->source_participant;
                control.dispatch_target_participant = rows->target_participant;
                control.dispatch_d_model = rows->d_model;
                control.dispatch_top_k = rows->top_k;
                control.dispatch_residency_epoch = rows->residency_epoch;
                control.dispatch_live_rows = rows->live_row_count;
                control.dispatch_live_entries = rows->live_entry_count;
                logical_bytes = checkedAdd(
                    logical_bytes,
                    compactMoEOverlayDispatchBytes(*rows),
                    "dispatch accounting");
            }
            publication.key = key;
            publication.state.store(
                static_cast<uint32_t>(PublicationState::Ready),
                std::memory_order_release);
            pending_return_dispatch_key_ = key;
        }
        else
        {
            if (!outbound.empty() ||
                inbound.size() != participantIds().size() ||
                !mapping_->waitFor(
                    publication,
                    PublicationState::Ready,
                    "shared rank-batch dispatch",
                    timing ? &wait_ns : nullptr,
                    &result.error))
            {
                result.ok = false;
                result.error_code = 5;
                if (result.error.empty())
                    result.error = "shared dispatch target has invalid row roles";
                return result;
            }
            if (publication.key != key)
            {
                publication.state.store(
                    static_cast<uint32_t>(PublicationState::Aborted),
                    std::memory_order_release);
                result.ok = false;
                result.error_code = 6;
                result.error = "shared dispatch publication key mismatch";
                return result;
            }
            for (size_t index = 0; index < inbound.size(); ++index)
            {
                auto *rows = inbound[index];
                const int participant = participantIds()[index];
                const auto &control = mapping_->control(index);
                if (!rows ||
                    !mapping_->dispatchPointersMatch(participant, *rows) ||
                    control.dispatch_target_participant != participant ||
                    control.dispatch_d_model != config_.d_model ||
                    control.dispatch_top_k != config_.top_k ||
                    control.dispatch_live_rows > rows->row_capacity ||
                    control.dispatch_live_entries > rows->entry_capacity ||
                    ((control.dispatch_live_rows != 0 ||
                      control.dispatch_live_entries != 0) &&
                     control.dispatch_residency_epoch == 0))
                {
                    publication.state.store(
                        static_cast<uint32_t>(PublicationState::Aborted),
                        std::memory_order_release);
                    result.ok = false;
                    result.error_code = 7;
                    result.error = "shared dispatch metadata violates target capacity or topology";
                    return result;
                }
                rows->key = key.key_namespace ==
                                    MoEOverlayCollectiveNamespace::MTP
                                ? makeMTPMoEOverlayCollectiveKey(
                                      key.generation_id,
                                      key.step_id,
                                      key.mtp_depth,
                                      key.layer_idx,
                                      key.tier_idx,
                                      participant,
                                      participant,
                                      key.direction)
                                : makeMoEOverlayCollectiveKey(
                                      key.generation_id,
                                      key.step_id,
                                      key.layer_idx,
                                      key.tier_idx,
                                      participant,
                                      participant,
                                      key.direction);
                rows->key.histogram_source = key.histogram_source;
                rows->residency_epoch = control.dispatch_residency_epoch;
                rows->source_participant =
                    control.dispatch_source_participant;
                rows->target_participant =
                    control.dispatch_target_participant;
                rows->d_model = control.dispatch_d_model;
                rows->top_k = control.dispatch_top_k;
                rows->live_row_count = control.dispatch_live_rows;
                rows->live_entry_count = control.dispatch_live_entries;
                logical_bytes = checkedAdd(
                    logical_bytes,
                    compactMoEOverlayDispatchBytes(*rows),
                    "dispatch accounting");
            }
            publication.state.store(
                static_cast<uint32_t>(PublicationState::Empty),
                std::memory_order_release);
        }
        const uint64_t total_ns = timing
                                      ? static_cast<uint64_t>(
                                            std::chrono::duration_cast<
                                                std::chrono::nanoseconds>(
                                                Clock::now() - begin)
                                                .count())
                                      : 0;
        const MoEOverlayRankBatchTelemetry telemetry(
            key, MoEOverlayRankBatchTransportKind::NodeLocalSharedRows,
            source ? MoEOverlayRankBatchEndpoint::Source : MoEOverlayRankBatchEndpoint::Target);
        telemetry.recordTransaction(logical_bytes, config_.workspace->participantIds().size());
        telemetry.recordTimings(0u, wait_ns, total_ns);
        result.collective_complete = true;
        return result;
    }

    MoEOverlayCollectiveResult
    MoEOverlayNodeLocalRankBatchTransport::exchangeReturn(
        const MoEOverlayRankBatchKey &key,
        std::span<const MoEOverlayReturnRows *const> outbound,
        std::span<MoEOverlayReturnRows *const> inbound)
    {
        MoEOverlayCollectiveResult result;
        if (config_.endpoint_scope == MoEOverlayActivationEndpointScope::RankLocalGPU)
        {
            result.ok = false;
            result.error = "Rank-local GPU activation requires its exact device endpoint protocol";
            return result;
        }
        InFlightGuard guard(in_flight_);
        if (!guard.acquired())
        {
            result.ok = false;
            result.error_code = 1;
            result.error = "concurrent reuse of one shared rank-batch channel object is forbidden";
            return result;
        }
        if (key.direction != MoEOverlayCollectiveDirection::ReturnReduce ||
            key.source_world_rank != config_.source_world_rank ||
            key.target_world_rank != config_.target_world_rank ||
            !claimTransaction(key, return_ledger_, &result.error))
        {
            result.ok = false;
            result.error_code = 2;
            if (result.error.empty())
                result.error = "return key does not match shared channel topology";
            return result;
        }

        using Clock = std::chrono::steady_clock;
        const bool timing = PerfStatsCollector::isDomainEnabled(
            "moe_overlay_transport");
        const auto begin = timing ? Clock::now() : Clock::time_point{};
        uint64_t wait_ns = 0;
        size_t logical_bytes = 0;
        auto &publication = mapping_->returnPublication();
        const bool target = localWorldRank() == targetWorldRank();
        if (target)
        {
            if (!inbound.empty() ||
                outbound.size() != participantIds().size() ||
                publication.state.load(std::memory_order_acquire) !=
                    static_cast<uint32_t>(PublicationState::Empty))
            {
                result.ok = false;
                result.error_code = 3;
                result.error = "shared return producer has invalid roles or a non-empty slot";
                return result;
            }
            for (size_t index = 0; index < outbound.size(); ++index)
            {
                const auto *rows = outbound[index];
                const int participant = participantIds()[index];
                if (!rows ||
                    !mapping_->returnPointersMatch(participant, *rows) ||
                    rows->source_participant != participant ||
                    rows->d_model != config_.d_model ||
                    rows->live_row_count > rows->row_capacity ||
                    !isValidMoEOverlayReturnLayout(rows->layout) ||
                    (rows->live_row_count != 0 &&
                     rows->residency_epoch == 0))
                {
                    result.ok = false;
                    result.error_code = 4;
                    result.error = "shared return source row view violates immutable storage or geometry";
                    return result;
                }
                auto &control = mapping_->control(index);
                control.return_source_participant = rows->source_participant;
                control.return_target_participant = rows->target_participant;
                control.return_d_model = rows->d_model;
                control.return_layout = rows->layout;
                control.return_residency_epoch = rows->residency_epoch;
                control.return_live_rows = rows->live_row_count;
                logical_bytes = checkedAdd(
                    logical_bytes,
                    compactMoEOverlayReturnBytes(*rows),
                    "return accounting");
            }
            publication.key = key;
            publication.state.store(
                static_cast<uint32_t>(PublicationState::Ready),
                std::memory_order_release);
        }
        else
        {
            if (!outbound.empty() ||
                inbound.size() != participantIds().size() ||
                !pending_return_dispatch_key_ ||
                !sameRoundTrip(*pending_return_dispatch_key_, key) ||
                !mapping_->waitFor(
                    publication,
                    PublicationState::Ready,
                    "shared rank-batch return",
                    timing ? &wait_ns : nullptr,
                    &result.error))
            {
                result.ok = false;
                result.error_code = 5;
                if (result.error.empty())
                    result.error = "shared return source has no matching dispatch or row roles";
                return result;
            }
            if (publication.key != key)
            {
                publication.state.store(
                    static_cast<uint32_t>(PublicationState::Aborted),
                    std::memory_order_release);
                result.ok = false;
                result.error_code = 6;
                result.error = "shared return publication key mismatch";
                return result;
            }
            for (size_t index = 0; index < inbound.size(); ++index)
            {
                auto *rows = inbound[index];
                const int participant = participantIds()[index];
                const auto &control = mapping_->control(index);
                if (!rows ||
                    !mapping_->returnPointersMatch(participant, *rows) ||
                    control.return_source_participant != participant ||
                    control.return_d_model != config_.d_model ||
                    !isValidMoEOverlayReturnLayout(control.return_layout) ||
                    control.return_live_rows > rows->row_capacity ||
                    (control.return_live_rows != 0 &&
                     control.return_residency_epoch == 0))
                {
                    publication.state.store(
                        static_cast<uint32_t>(PublicationState::Aborted),
                        std::memory_order_release);
                    result.ok = false;
                    result.error_code = 7;
                    result.error = "shared return metadata violates source capacity or topology";
                    return result;
                }
                rows->key = key.key_namespace ==
                                    MoEOverlayCollectiveNamespace::MTP
                                ? makeMTPMoEOverlayCollectiveKey(
                                      key.generation_id,
                                      key.step_id,
                                      key.mtp_depth,
                                      key.layer_idx,
                                      key.tier_idx,
                                      participant,
                                      participant,
                                      key.direction)
                                : makeMoEOverlayCollectiveKey(
                                      key.generation_id,
                                      key.step_id,
                                      key.layer_idx,
                                      key.tier_idx,
                                      participant,
                                      participant,
                                      key.direction);
                rows->key.histogram_source = key.histogram_source;
                rows->residency_epoch = control.return_residency_epoch;
                rows->layout = control.return_layout;
                rows->source_participant =
                    control.return_source_participant;
                rows->target_participant =
                    control.return_target_participant;
                rows->d_model = control.return_d_model;
                rows->live_row_count = control.return_live_rows;
                logical_bytes = checkedAdd(
                    logical_bytes,
                    compactMoEOverlayReturnBytes(*rows),
                    "return accounting");
            }
            publication.state.store(
                static_cast<uint32_t>(PublicationState::Empty),
                std::memory_order_release);
            pending_return_dispatch_key_.reset();
        }
        const uint64_t total_ns = timing
                                      ? static_cast<uint64_t>(
                                            std::chrono::duration_cast<
                                                std::chrono::nanoseconds>(
                                                Clock::now() - begin)
                                                .count())
                                      : 0;
        const MoEOverlayRankBatchTelemetry telemetry(
            key, MoEOverlayRankBatchTransportKind::NodeLocalSharedRows,
            target ? MoEOverlayRankBatchEndpoint::Target : MoEOverlayRankBatchEndpoint::Source);
        telemetry.recordTransaction(logical_bytes, config_.workspace->participantIds().size());
        telemetry.recordTimings(0u, wait_ns, total_ns);
        result.collective_complete = true;
        return result;
    }

    MoEOverlayRankBatchTransportKind
    resolveMoEOverlayRankBatchTransportKind(
        const IMPIContext &mpi_ctx,
        int source_world_rank,
        int target_world_rank)
    {
        if (source_world_rank < 0 || target_world_rank < 0 ||
            source_world_rank == target_world_rank ||
            source_world_rank >= mpi_ctx.world_size() ||
            target_world_rank >= mpi_ctx.world_size())
        {
            throw std::invalid_argument(
                "MoE rank-batch transport selection requires two valid world ranks");
        }
        const auto *const topology = mpi_ctx.topology();
        if (!topology)
        {
            throw std::runtime_error(
                "MoE rank-batch transport selection requires authoritative physical topology");
        }
        return topology->same_node(source_world_rank, target_world_rank)
                   ? MoEOverlayRankBatchTransportKind::NodeLocalSharedRows
                   : MoEOverlayRankBatchTransportKind::MPI;
    }

    std::shared_ptr<IMoEOverlayRankBatchTransport>
    createMoEOverlayRankBatchTransport(
        MoEOverlayRankBatchTransportConfig config)
    {
        if (!config.mpi_ctx)
            throw std::invalid_argument(
                "MoE rank-batch transport factory requires an MPI context");
        if (config.endpoint_scope != MoEOverlayActivationEndpointScope::DistinctRanks)
            throw std::invalid_argument("Distributed activation construction requires distinct rank ownership");
        const auto kind = resolveMoEOverlayRankBatchTransportKind(
            *config.mpi_ctx,
            config.source_world_rank,
            config.target_world_rank);
        if (kind == MoEOverlayRankBatchTransportKind::NodeLocalSharedRows)
        {
            return std::make_shared<MoEOverlayNodeLocalRankBatchTransport>(
                std::move(config));
        }
        return std::make_shared<MoEOverlayMPIRankBatchTransport>(
            MoEOverlayMPIRankBatchTransport::Config{
                .mpi_ctx = std::move(config.mpi_ctx),
                .source_world_rank = config.source_world_rank,
                .target_world_rank = config.target_world_rank,
                .workspace = std::move(config.workspace),
                .transaction_slot_count = config.transaction_slot_count,
                .asynchronous_send_slot_count =
                    config.asynchronous_send_slot_count,
            });
    }

    std::shared_ptr<IMoEOverlayRankBatchTransport>
    createMoEOverlayRankLocalGPUActivationTransport(
        MoEOverlayRankBatchTransportConfig config)
    {
        config.endpoint_scope = MoEOverlayActivationEndpointScope::RankLocalGPU;
        return std::make_shared<MoEOverlayNodeLocalRankBatchTransport>(std::move(config));
    }

} // namespace llaminar2
