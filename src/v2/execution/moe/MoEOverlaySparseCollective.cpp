/**
 * @file MoEOverlaySparseCollective.cpp
 * @brief Compact sparse payload transport for graph-native MoE overlay collectives.
 *
 * Every transport preserves the packet's epoch and typed row arithmetic.
 * Canonical expert records retain original router slots; transporting them
 * must never collapse them into participant-local token sums. Fixed-capacity
 * views carry only their live prefix, independently of allocation capacity.
 */

#include "execution/moe/MoEOverlaySparseCollective.h"
#include "execution/moe/CanonicalMoERouteRecord.h"
#include "execution/moe/MoEOverlayHostRowWork.h"
#include "../../utils/CPUFeatures.h"
#include "../../utils/OpenMPUtils.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/moe/DeviceMoEOverlayEpochABI.h"

#include "kernels/cpu/moe/CPUCanonicalShardRouteRecords.h"
#include "backends/BackendManager.h"
#include "backends/IBackend.h"
#include "collective/CollectiveTimeoutPolicy.h"
#include "interfaces/IMPIContext.h"
#include "transfer/TransferEngine.h"
#include "MoEOverlayHostedDispatchArena.h"
#include "tensors/Tensors.h"
#include "utils/DebugEnv.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <omp.h>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2
{
    bool MoEOverlayDispatchTicketHeader::isValid() const noexcept
    {
        if (magic != kMagic || abi_version != kABIVersion ||
            workspace_generation == 0 || layer_idx < 0 ||
            bucket_row_capacity <= 0 || top_k <= 0 || d_model <= 0 ||
            logical_row_count < 0 ||
            logical_row_count > bucket_row_capacity ||
            // A released empty dispatch is an epoch-bound metadata-only
            // transaction. It is not the producer's negative-row failure.
            (logical_row_count == 0 && residency_epoch == 0u) ||
            return_logical_row_count < 0 ||
            return_logical_row_count > bucket_row_capacity)
        {
            return false;
        }

        const uint64_t expected_routes =
            static_cast<uint64_t>(bucket_row_capacity) *
            static_cast<uint64_t>(top_k);
        return expected_routes <=
                   static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
               route_capacity == static_cast<int32_t>(expected_routes) &&
               source_device_kind >=
                   static_cast<int32_t>(DeviceType::CPU) &&
               source_device_kind <=
                   static_cast<int32_t>(DeviceType::ROCm) &&
               source_device_ordinal >= 0 &&
               hidden_wire_encoding <= 1u;
    }

    bool MoEOverlayDispatchTicket::isValid() const noexcept
    {
        return header && header->isValid() && routing_indices_fp32 &&
               routing_weights_fp32 && hidden_rows_fp32 && return_rows_fp32;
    }

    bool MoEOverlayDispatchTicket::returnPayloadReady() const noexcept
    {
        // Zero cannot prove dense payload completion: the CPU resets this
        // word to zero before it begins. Empty hosted transactions retire
        // through their sequenced canonical metadata receipt instead.
        return isValid() && header->logical_row_count > 0 &&
               header->return_logical_row_count ==
                   header->logical_row_count;
    }

    namespace
    {
        size_t checkedTicketProduct(
            size_t lhs,
            size_t rhs,
            const char *description)
        {
            if (lhs != 0 &&
                rhs > std::numeric_limits<size_t>::max() / lhs)
            {
                throw std::overflow_error(
                    std::string("MoE overlay ticket ") + description +
                    " size overflow");
            }
            return lhs * rhs;
        }

        size_t checkedTicketAdd(
            size_t lhs,
            size_t rhs,
            const char *description)
        {
            if (rhs > std::numeric_limits<size_t>::max() - lhs)
            {
                throw std::overflow_error(
                    std::string("MoE overlay ticket ") + description +
                    " size overflow");
            }
            return lhs + rhs;
        }

        size_t alignTicketOffset(size_t offset, size_t alignment)
        {
            const size_t remainder = offset % alignment;
            return remainder == 0
                       ? offset
                       : checkedTicketAdd(
                             offset,
                             alignment - remainder,
                             "alignment");
        }
        /** @brief Capacity accounting for the original mapped ticket ABI, never a transfer extent. */
        struct OriginalDispatchTicketLayout
        {
            size_t routes, indices, weights, hidden, returned, bytes;
        };

        /** @brief Prove every mapped ticket plane and derive its stable aligned address. */
        OriginalDispatchTicketLayout originalDispatchTicketLayout(int rows, int top_k, int width)
        {
            if (rows <= 0 || top_k <= 0 || width <= 0)
                throw std::invalid_argument("MoE overlay ticket requires positive row/slot/column capacity");
            const auto routes = checkedTicketProduct(rows, top_k, "route capacity");
            if (routes > static_cast<size_t>(std::numeric_limits<std::int32_t>::max()))
                throw std::invalid_argument("MoE overlay dispatch ticket route capacity exceeds INT32 ABI");
            const auto row_bytes = checkedTicketProduct(checkedTicketProduct(rows, width, "hidden capacity"),
                sizeof(float), "hidden rows");
            const auto route_bytes = checkedTicketProduct(routes, sizeof(float), "route ids/weights");
            const auto ids = alignTicketOffset(sizeof(MoEOverlayDispatchTicketHeader), alignof(float));
            const auto weights = checkedTicketAdd(ids, route_bytes, "route ids");
            const auto hidden = checkedTicketAdd(weights, route_bytes, "route weights");
            const auto returned = checkedTicketAdd(hidden, row_bytes, "hidden rows");
            return {routes, ids, weights, hidden, returned, checkedTicketAdd(returned, row_bytes, "return rows")};
        }
    } // namespace

    namespace
    {
        constexpr std::size_t kTicketHeaderStride = 128u;
        static_assert(sizeof(MoEOverlayDispatchTicketHeader) <= kTicketHeaderStride);
        /** @return Headers of all graphs, then the rows, of one layer; whole cache lines. */
        std::size_t serialTicketStride(int rows, int top_k, int d_model)
        {
            const auto rows_bytes = originalDispatchTicketLayout(rows, top_k, d_model).bytes;
            return checkedTicketAdd(MoEOverlaySerialTicketRows::kGraphs * kTicketHeaderStride, (rows_bytes + 63u) / 64u * 64u, "serial ticket rows");
        }
        std::array<MappedHostTransferArena::AllocationRequest, 1> serialTicketDeclaration(int layers, int rows, int top_k, int d_model)
        {
            if (layers <= 0) throw std::invalid_argument("Serial dispatch tickets need the layers of their graphs");
            return {{{checkedTicketProduct(static_cast<std::size_t>(layers), serialTicketStride(rows, top_k, d_model), "serial ticket layers"), 64u}}};
        }
    } // namespace

    std::size_t MoEOverlaySerialTicketRows::physicalBytes(int layers, int rows, int top_k, int d_model)
    {
        return MappedHostTransferArena::backingBytes(serialTicketDeclaration(layers, rows, top_k, d_model));
    }

    MoEOverlaySerialTicketRows::MoEOverlaySerialTicketRows(DeviceId card, int first_layer, int layers, int rows, int top_k, int d_model,
                                                           std::shared_ptr<PhysicalMemoryAuthority> memory)
        : card_(card), first_layer_(first_layer), rows_(rows), top_k_(top_k), d_model_(d_model), graphs_(static_cast<std::size_t>(std::max(0, layers)))
    {
        const auto declaration = serialTicketDeclaration(layers, rows, top_k, d_model);
        const std::array devices{card};
        region_ = TransferEngine::instance().createMappedHostArena(devices, std::move(memory), declaration)->allocate(declaration[0].bytes, declaration[0].alignment);
    }

    MoEOverlaySerialTicketRows::Place MoEOverlaySerialTicketRows::place(DeviceId card, int layer, int rows, int top_k, int d_model)
    {
        const auto index = static_cast<std::size_t>(layer - first_layer_);
        if (card != card_ || layer < first_layer_ || index >= graphs_.size() || rows <= 0 || rows > rows_ || top_k != top_k_ || d_model != d_model_)
            throw std::logic_error("A dispatch ticket of " + std::to_string(rows) + " rows in layer " + std::to_string(layer) + " has another shape than the shared rows of its card");
        if (graphs_[index] == kGraphs) throw std::logic_error("The graphs of a card have more dispatch tickets than admitted headers");
        const auto base = index * serialTicketStride(rows_, top_k_, d_model_);
        return {region_, base + static_cast<std::size_t>(graphs_[index]++) * kTicketHeaderStride, base + kGraphs * kTicketHeaderStride};
    }

    std::size_t MoEOverlayDispatchTicketStorage::mappedPayloadBytes(int bucket_rows, int top_k, int d_model)
    {
        return originalDispatchTicketLayout(bucket_rows, top_k, d_model).bytes;
    }

    MoEOverlayDispatchTicketStorage::~MoEOverlayDispatchTicketStorage()
    {
        release();
    }

    void MoEOverlayDispatchTicketStorage::release() noexcept
    {
        cpu_storage_.clear();
        allocation_ = nullptr;
        allocation_bytes_ = 0;
        payload_region_.reset();
        publication_timeline_ = nullptr;
        publication_region_.reset();
        source_device_ = DeviceId::cpu();
        layer_idx_ = -1;
        bucket_rows_ = 0;
        top_k_ = 0;
        d_model_ = 0;
        workspace_generation_ = 0;
        ticket_ = {};
        construction_intent_.reset();
    }

    void MoEOverlayDispatchTicketStorage::bindFixedCapacity(
        int layer_idx,
        int bucket_rows,
        int top_k,
        int d_model,
        DeviceId source_device,
        uint64_t workspace_generation,
        std::shared_ptr<MappedHostTransferArena> mapped_arena,
        const DeviceMoEOverlayEpochTicket *captured_request_epoch)
    {
        bindForGraphConstruction(ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch,
            layer_idx, bucket_rows, top_k, d_model, source_device,
            workspace_generation, std::move(mapped_arena), captured_request_epoch);
    }

    void MoEOverlayDispatchTicketStorage::bindForGraphConstruction(
        ForwardGraphSubmissionIntent intent, int layer_idx,
        int bucket_rows,
        int top_k,
        int d_model,
        DeviceId source_device,
        uint64_t workspace_generation,
        std::shared_ptr<MappedHostTransferArena> mapped_arena,
        const DeviceMoEOverlayEpochTicket *captured_request_epoch,
        MoEOverlaySerialTicketRows *shared_rows)
    {
        if (intent != ForwardGraphSubmissionIntent::Execute &&
            intent != ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch &&
            intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
            throw std::invalid_argument("MoE dispatch ticket has an unknown forward construction intent");
        if (construction_intent_)
            throw std::logic_error("MoE dispatch ticket construction purpose is immutable");
        if (layer_idx < 0 || bucket_rows <= 0 || top_k <= 0 ||
            d_model <= 0 || !source_device.is_valid() ||
            workspace_generation == 0)
        {
            throw std::invalid_argument(
                "MoE overlay dispatch ticket requires valid layer, geometry, "
                "source device, and workspace generation");
        }
        if (allocation_)
        {
            throw std::logic_error(
                "MoE overlay dispatch ticket capacity is immutable after binding");
        }
        if (captured_request_epoch && !source_device.is_gpu())
            throw std::invalid_argument("Captured dispatch epoch requires a GPU source");

        if (shared_rows && !source_device.is_gpu())
            throw std::invalid_argument("Only the graphs of a card share the rows of their dispatch tickets");
        auto layout = originalDispatchTicketLayout(bucket_rows, top_k, d_model);
        allocation_bytes_ = layout.bytes;
        std::size_t header_offset = 0u;
        construction_intent_ = intent;
        source_device_ = source_device;
        layer_idx_ = layer_idx;
        bucket_rows_ = bucket_rows;
        top_k_ = top_k;
        d_model_ = d_model;
        workspace_generation_ = workspace_generation;
        captured_request_epoch_ = captured_request_epoch;
        // Workspace graphs declare the same immutable capacity but never own
        // an executable payload. Retained graph materialization creates a fresh
        // physical ticket, so no published pointer is rebound or recycled.
        if (intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration)
            return;

        if (source_device.is_gpu())
        {
            if (!mapped_arena ||
                mapped_arena->devices().size() != 1u ||
                mapped_arena->devices().front() != source_device)
            {
                throw std::invalid_argument(
                    "GPU MoE overlay dispatch tickets require one model-owned mapped arena for the exact source device");
            }
            /*
             * Both logical regions are cache-line-isolated slices of a
             * geometrically growing model-owned arena. They retain independent
             * bounds for TransferEngine validation without multiplying native
             * host registrations by layers, buckets, or MTP depth. Device
             * kernels publish through the payload alias; no retained graph
             * records D2H DMA.
             */
            constexpr size_t kPublicationCacheLineBytes = 64u;
            if (shared_rows)
            {
                auto place = shared_rows->place(source_device, layer_idx, bucket_rows, top_k, d_model);
                payload_region_ = std::move(place.region);
                // Every address below is an offset in the memory of all layers.
                allocation_bytes_ = payload_region_->sizeBytes();
                header_offset = place.header;
                for (auto *offset : {&layout.indices, &layout.weights, &layout.hidden, &layout.returned}) *offset += place.rows;
            }
            else
                payload_region_ = mapped_arena->allocate(
                    allocation_bytes_, kPublicationCacheLineBytes);
            allocation_ = payload_region_->mutableHostData();
            publication_region_ = mapped_arena->allocate(
                sizeof(std::uint64_t), kPublicationCacheLineBytes);
            publication_timeline_ = static_cast<std::uint64_t *>(
                publication_region_->mutableHostData());
            std::atomic_ref<std::uint64_t>(*publication_timeline_).store(
                0u, std::memory_order_release);
        }
        else
        {
            const size_t words =
                (allocation_bytes_ + sizeof(std::max_align_t) - 1u) /
                sizeof(std::max_align_t);
            cpu_storage_.resize(words);
            allocation_ = cpu_storage_.data();
            // Value initialization of max_align_t does not promise every byte
            // of its object representation is zero. Preserve CPU's explicit
            // complete-payload initialization before publishing its header.
            std::memset(allocation_, 0, allocation_bytes_);
        }

        // GPU arena slices are fresh, disjoint and already byte-zeroed by the
        // original backing allocation/first-touch. Retouching the payload here
        // repeats that complete pass for every layer/bucket without adding an
        // initialization or NUMA guarantee. Header and atomic publication-word
        // initialization remain explicit; no live/reset payload is cleared.
        auto *const base = static_cast<std::byte *>(allocation_);
        ticket_.header =
            reinterpret_cast<MoEOverlayDispatchTicketHeader *>(base + header_offset);
        ticket_.routing_indices_fp32 = reinterpret_cast<float *>(base + layout.indices);
        ticket_.routing_weights_fp32 = reinterpret_cast<float *>(base + layout.weights);
        ticket_.hidden_rows_fp32 = reinterpret_cast<float *>(base + layout.hidden);
        ticket_.return_rows_fp32 = reinterpret_cast<float *>(base + layout.returned);

        *ticket_.header = MoEOverlayDispatchTicketHeader{
            .magic = MoEOverlayDispatchTicketHeader::kMagic,
            .abi_version = MoEOverlayDispatchTicketHeader::kABIVersion,
            .workspace_generation = workspace_generation,
            .residency_epoch = 0,
            .layer_idx = layer_idx,
            .bucket_row_capacity = bucket_rows,
            .route_capacity = static_cast<int32_t>(layout.routes),
            .top_k = top_k,
            .d_model = d_model,
            .logical_row_count = bucket_rows,
            .return_logical_row_count = 0,
            .source_device_kind = static_cast<int32_t>(source_device.type),
            .source_device_ordinal = source_device.ordinal,
        };
        source_device_ = source_device;
        layer_idx_ = layer_idx;
        bucket_rows_ = bucket_rows;
        top_k_ = top_k;
        d_model_ = d_model;
        workspace_generation_ = workspace_generation;
        captured_request_epoch_ = captured_request_epoch;
    }

    bool MoEOverlayDispatchTicketStorage::isWorkspaceDeclaration() const noexcept
    {
        return construction_intent_ == ForwardGraphSubmissionIntent::WorkspaceDeclaration;
    }

    bool MoEOverlayDispatchTicketStorage::hasValidConstructionIdentity() const noexcept
    {
        return isWorkspaceDeclaration()
            ? !allocation_ && !payload_region_ && !publication_region_ &&
                !ticket_.header && allocation_bytes_ > 0u && layer_idx_ >= 0 &&
                bucket_rows_ > 0 && top_k_ > 0 && d_model_ > 0 &&
                workspace_generation_ > 0u && source_device_.is_valid()
            : hasValidBoundIdentity();
    }

    MoEOverlayDispatchTicket &MoEOverlayDispatchTicketStorage::ticket()
    {
        if (isWorkspaceDeclaration())
            throw std::logic_error("Workspace-only MoE dispatch ticket has no executable payload");
        return ticket_;
    }

    const MoEOverlayDispatchTicket &MoEOverlayDispatchTicketStorage::ticket() const
    {
        if (isWorkspaceDeclaration())
            throw std::logic_error("Workspace-only MoE dispatch ticket has no executable payload");
        return ticket_;
    }

    bool MoEOverlayDispatchTicketStorage::hasValidBoundIdentity() const noexcept
    {
        if (!allocation_ || !ticket_.isValid() || !ticket_.header)
            return false;
        const auto &header = *ticket_.header;
        return header.layer_idx == layer_idx_ &&
               header.bucket_row_capacity == bucket_rows_ &&
               header.top_k == top_k_ &&
               header.d_model == d_model_ &&
               header.workspace_generation == workspace_generation_ &&
               header.source_device_kind ==
                   static_cast<int32_t>(source_device_.type) &&
               header.source_device_ordinal == source_device_.ordinal &&
               (!source_device_.is_gpu() ||
                hasCapturedPublicationContract());
    }

    bool MoEOverlayDispatchTicketStorage::hasCapturedPublicationContract()
        const noexcept
    {
        return source_device_.is_gpu() && publication_region_ &&
               payload_region_ && payload_region_->isBound() &&
               payload_region_->hasDevice(source_device_) &&
               payload_region_->contains(0u, allocation_bytes_) &&
               publication_region_->isBound() && publication_timeline_ &&
               publication_region_->hasDevice(source_device_) &&
               publication_region_->contains(
                   0u, sizeof(std::uint64_t)) &&
               (reinterpret_cast<std::uintptr_t>(publication_timeline_) &
                (alignof(std::uint64_t) - 1u)) == 0u;
    }

    MoEOverlayHostedDispatchPackLaunch MoEOverlayDispatchTicketStorage::bindCapturedHostedDispatch(
        const CapturedDevicePayload &payload, const MoEOverlayRoutePlacementDeviceBinding &placement,
        const MoEOverlayHostedDispatchArena &arena) const
    {
        const auto &geometry = arena.geometry();
        const auto &operands = arena.operands();
        if (!source_device_.is_cuda() || isWorkspaceDeclaration() || !hasValidBoundIdentity() ||
            !placement.valid() || placement.ticket != captured_request_epoch_ || !geometry.members ||
            !operands.isBound() || operands.device() != source_device_ || bucket_rows_ > geometry.row_capacity)
            throw std::invalid_argument("Hosted dispatch requires its original CUDA ticket, exact epoch and admitted device operands");
        const auto routes = static_cast<std::size_t>(bucket_rows_) * top_k_ * sizeof(float);
        const auto hidden = static_cast<std::size_t>(bucket_rows_) * d_model_ * sizeof(float);
        const auto directory_bytes = MoEOverlayHostedDispatchStorageLayout::forGeometry(0u, bucket_rows_).directory_bytes;
        const auto roster_offset = geometry.rosterOffset(layer_idx_);
        const auto directory_offset = geometry.directoryOffset();
        if (payload.route_bytes != routes || payload.hidden_bytes != hidden ||
            !operands.contains(roster_offset, geometry.rosterStride()) ||
            !operands.contains(directory_offset, directory_bytes))
            throw std::invalid_argument("Hosted dispatch transfer or scratch capacity does not match the admitted ticket geometry");
        const auto alias = [&](const void *offset_from, std::size_t bytes)
        {
            const auto base = reinterpret_cast<std::uintptr_t>(allocation_);
            const auto address = reinterpret_cast<std::uintptr_t>(offset_from);
            if (address < base || !payload_region_->contains(address - base, bytes))
                throw std::out_of_range("Hosted dispatch field exceeds the original mapped ticket");
            return payload_region_->deviceAlias(source_device_, address - base);
        };
        const auto release = TransferEngine::instance().bindMappedTimelineKernelPublish64(
            *publication_region_, 0u, 1u, source_device_);
        MoEOverlayHostedDispatchPackLaunch launch{
            .routes = {static_cast<const float *>(payload.routing_indices),
                       static_cast<const float *>(payload.routing_weights), payload.logical_row_count,
                       bucket_rows_, top_k_, placement.expert_count, layer_idx_},
            .placement = placement,
            .consumers = static_cast<const MoEOverlaySharedDispatchTarget *>(operands.deviceData(roster_offset)),
            .consumer_count = geometry.members,
            .hidden = {static_cast<const float *>(payload.hidden_rows),
                       static_cast<float *>(alias(ticket_.hidden_rows_fp32, hidden)),
                       directory_bytes ? static_cast<std::int32_t *>(operands.mutableDeviceData(directory_offset)) : nullptr,
                       bucket_rows_, d_model_},
            .published_experts = static_cast<float *>(alias(ticket_.routing_indices_fp32, routes)),
            .published_weights = static_cast<float *>(alias(ticket_.routing_weights_fp32, routes)),
            .published_live_rows = static_cast<std::int32_t *>(alias(&ticket_.header->logical_row_count, sizeof(std::int32_t))),
            .published_epoch = static_cast<std::uint64_t *>(alias(&ticket_.header->residency_epoch, sizeof(std::uint64_t))),
            .publication = {release.deviceSignal(), release.value()},
        };
        if (!launch.valid()) throw std::invalid_argument("Hosted dispatch lacks immutable source or publication operands");
        return launch;
    }

    MoEOverlayDispatchTicketStorage::CapturedDeviceAliases
    MoEOverlayDispatchTicketStorage::capturedDeviceAliases() const noexcept
    {
        CapturedDeviceAliases out{};
        if (!hasCapturedPublicationContract() || !allocation_ || !ticket_.header ||
            !ticket_.routing_indices_fp32 || !ticket_.routing_weights_fp32 || !ticket_.hidden_rows_fp32)
        {
            return out;
        }
        auto *const payload_dev = static_cast<std::uint8_t *>(payload_region_->deviceAlias(source_device_));
        auto *const pub_dev = static_cast<std::uint64_t *>(publication_region_->deviceAlias(source_device_));
        if (!payload_dev || !pub_dev)
            return out;
        const auto base = reinterpret_cast<std::uintptr_t>(allocation_);
        const auto aliasAt = [&](const void *host_ptr, size_t bytes) -> std::uint8_t * {
            const auto target = reinterpret_cast<std::uintptr_t>(host_ptr);
            if (target < base || target - base > allocation_bytes_ ||
                bytes > allocation_bytes_ - static_cast<size_t>(target - base))
                return nullptr;
            return payload_dev + static_cast<size_t>(target - base);
        };
        const size_t route_bytes =
            static_cast<size_t>(bucket_rows_) * static_cast<size_t>(top_k_) * sizeof(float);
        const size_t hidden_bytes =
            static_cast<size_t>(bucket_rows_) * static_cast<size_t>(d_model_) * sizeof(float);
        out.logical_row_count = reinterpret_cast<std::int32_t *>(
            aliasAt(&ticket_.header->logical_row_count, sizeof(ticket_.header->logical_row_count)));
        out.residency_epoch = reinterpret_cast<std::uint64_t *>(
            aliasAt(&ticket_.header->residency_epoch, sizeof(ticket_.header->residency_epoch)));
        out.captured_request_epoch = captured_request_epoch_ ? &captured_request_epoch_->epoch : nullptr;
        out.routing_indices = reinterpret_cast<float *>(aliasAt(ticket_.routing_indices_fp32, route_bytes));
        out.routing_weights = reinterpret_cast<float *>(aliasAt(ticket_.routing_weights_fp32, route_bytes));
        out.hidden_rows = reinterpret_cast<float *>(aliasAt(ticket_.hidden_rows_fp32, hidden_bytes));
        out.hidden_wire_encoding = reinterpret_cast<std::uint32_t *>(
            aliasAt(&ticket_.header->hidden_wire_encoding, sizeof(ticket_.header->hidden_wire_encoding)));
        out.publication_signal = pub_dev;
        return out;
    }

    bool MoEOverlayDispatchTicketStorage::enqueueCapturedPayload(
        const CapturedDevicePayload &payload,
        void *stream,
        std::string *error) noexcept
    {
        if (error)
            error->clear();
        if (isWorkspaceDeclaration())
        {
            if (error) *error = "Workspace declaration cannot publish a dispatch payload";
            return false;
        }
        if (!source_device_.is_gpu())
            return true;
        if (!stream || !hasCapturedPublicationContract() ||
            !payload.routing_indices || !payload.routing_weights ||
            !payload.hidden_rows || payload.route_bytes == 0u ||
            payload.hidden_bytes == 0u)
        {
            if (error)
            {
                *error =
                    "captured ticket payload requires mapped storage, exact stream, and complete positive device geometry";
            }
            return false;
        }

        const auto destination_offset = [&](const void *destination,
                                            size_t bytes) -> size_t
        {
            const std::uintptr_t base =
                reinterpret_cast<std::uintptr_t>(allocation_);
            const std::uintptr_t target =
                reinterpret_cast<std::uintptr_t>(destination);
            if (target < base || target - base > allocation_bytes_ ||
                bytes > allocation_bytes_ -
                            static_cast<size_t>(target - base))
            {
                throw std::out_of_range(
                    "captured ticket payload destination exceeds its immutable mapped region");
            }
            return static_cast<size_t>(target - base);
        };

        try
        {
            auto &transfer = TransferEngine::instance();
            const auto enqueue = [&](const void *source,
                                     const void *destination,
                                     size_t bytes)
            {
                transfer.enqueuePersistentDeviceRegionToMappedHostByKernel(
                    source,
                    bytes,
                    /*source_offset=*/0u,
                    *payload_region_,
                    destination_offset(destination, bytes),
                    bytes,
                    source_device_,
                    stream);
            };
            if (payload.logical_row_count)
            {
                enqueue(
                    payload.logical_row_count,
                    &ticket_.header->logical_row_count,
                    sizeof(ticket_.header->logical_row_count));
            }
            if (captured_request_epoch_)
            {
                // The request acquire precedes this publisher in the graph.
                // Copy its pinned epoch, not the concurrently advancing active
                // selector. The existing release edge publishes this word
                // together with the routes; no host/device synchronization or
                // additional host observation is introduced.
                enqueue(&captured_request_epoch_->epoch,
                        &ticket_.header->residency_epoch,
                        sizeof(ticket_.header->residency_epoch));
            }
            enqueue(
                payload.routing_indices,
                ticket_.routing_indices_fp32,
                payload.route_bytes);
            enqueue(
                payload.routing_weights,
                ticket_.routing_weights_fp32,
                payload.route_bytes);
            enqueue(
                payload.hidden_rows,
                ticket_.hidden_rows_fp32,
                payload.hidden_bytes);
            return true;
        }
        catch (const std::exception &exception)
        {
            if (error)
                *error = exception.what();
            return false;
        }
        catch (...)
        {
            if (error)
            {
                *error =
                    "captured ticket payload publication threw a non-standard exception";
            }
            return false;
        }
    }

    bool MoEOverlayDispatchTicketStorage::armCapturedPublication(
        std::string *error) noexcept
    {
        if (error)
            error->clear();
        if (isWorkspaceDeclaration())
        {
            if (error) *error = "Workspace declaration cannot arm a dispatch publication";
            return false;
        }
        if (!source_device_.is_gpu())
            return true;
        if (!hasCapturedPublicationContract())
        {
            if (error)
            {
                *error =
                    "captured ticket has no complete mapped publication contract";
            }
            return false;
        }

        /*
         * Each layer owns a distinct ticket and segmented transactions are
         * serial for that graph identity. Resetting before launch cannot race a
         * previous replay; the preceding CPU consumer already acquired it.
         */
        std::atomic_ref<std::uint64_t>(*publication_timeline_).store(
            0u, std::memory_order_release);
        return true;
    }

    bool MoEOverlayDispatchTicketStorage::enqueueCapturedPayloadAndPublication(
        const CapturedDevicePayload &payload,
        void *stream,
        std::string *error) noexcept
    {
        if (error)
            error->clear();
        if (isWorkspaceDeclaration())
        {
            if (error) *error = "Workspace declaration cannot publish a dispatch payload";
            return false;
        }
        if (!source_device_.is_gpu())
            return true;
        if (!stream || !hasCapturedPublicationContract() ||
            !payload.routing_indices || !payload.routing_weights ||
            !payload.hidden_rows || payload.route_bytes == 0u ||
            payload.hidden_bytes == 0u)
        {
            if (error)
                *error = "captured ticket payload requires mapped storage, exact stream, and complete positive device geometry";
            return false;
        }
        // Multi-block copy saturates PCIe for large prefill payloads; decode
        // tickets fit in one fused 512-thread block with release publication.
        constexpr size_t kFusedHiddenBytesLimit = 65536u;
        constexpr size_t kFusedRouteBytesLimit = 4096u;
        if (payload.hidden_bytes > kFusedHiddenBytesLimit ||
            payload.route_bytes > kFusedRouteBytesLimit)
        {
            return enqueueCapturedPayload(payload, stream, error) &&
                   enqueueCapturedPublication(stream, error);
        }

        const auto destination_offset = [&](const void *destination, size_t bytes) -> size_t
        {
            const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(allocation_);
            const std::uintptr_t target = reinterpret_cast<std::uintptr_t>(destination);
            if (target < base || target - base > allocation_bytes_ ||
                bytes > allocation_bytes_ - static_cast<size_t>(target - base))
                throw std::out_of_range("captured ticket payload destination exceeds its immutable mapped region");
            return static_cast<size_t>(target - base);
        };

        try
        {
            TransferEngine::MappedHostCopyBatchItem items[6]{};
            size_t count = 0u;
            const auto add = [&](const void *src, const void *dst, size_t bytes)
            {
                items[count++] = TransferEngine::MappedHostCopyBatchItem{
                    .source = src,
                    .source_capacity = bytes,
                    .source_offset = 0u,
                    .destination_offset = destination_offset(dst, bytes),
                    .bytes = bytes,
                };
            };
            if (payload.logical_row_count)
                add(payload.logical_row_count, &ticket_.header->logical_row_count, sizeof(ticket_.header->logical_row_count));
            if (captured_request_epoch_)
                add(&captured_request_epoch_->epoch, &ticket_.header->residency_epoch, sizeof(ticket_.header->residency_epoch));
            add(payload.routing_indices, ticket_.routing_indices_fp32, payload.route_bytes);
            add(payload.routing_weights, ticket_.routing_weights_fp32, payload.route_bytes);
            add(payload.hidden_rows, ticket_.hidden_rows_fp32, payload.hidden_bytes);

            constexpr std::uint64_t kPublished = 1u;
            TransferEngine::instance().enqueuePersistentDeviceRegionsToMappedHostAndPublishByKernel(
                items,
                count,
                *payload_region_,
                *publication_region_,
                /*publication_offset=*/0u,
                kPublished,
                source_device_,
                stream);
            return true;
        }
        catch (const std::exception &exception)
        {
            if (error) *error = exception.what();
            return false;
        }
        catch (...)
        {
            if (error) *error = "captured ticket fused publication threw a non-standard exception";
            return false;
        }
    }

    bool MoEOverlayDispatchTicketStorage::enqueueCapturedPublication(
        void *stream,
        std::string *error) noexcept
    {
        if (error)
            error->clear();
        if (isWorkspaceDeclaration())
        {
            if (error) *error = "Workspace declaration cannot publish a dispatch completion";
            return false;
        }
        if (!source_device_.is_gpu())
            return true;
        if (!stream || !hasCapturedPublicationContract())
        {
            if (error)
            {
                *error =
                    "captured ticket publication requires its exact non-null stream and mapped contract";
            }
            return false;
        }

        try
        {
            constexpr std::uint64_t kPublished = 1u;
            TransferEngine::instance().enqueueMappedTimelinePublish64(
                *publication_region_,
                /*signal_offset=*/0u,
                kPublished,
                source_device_,
                stream);
            return true;
        }
        catch (const std::exception &exception)
        {
            if (error)
                *error = exception.what();
            return false;
        }
        catch (...)
        {
            if (error)
            {
                *error =
                    "captured ticket publication threw a non-standard exception";
            }
            return false;
        }
    }

    MoEOverlayDispatchTicketStorage::CapturedPublicationPollStatus
    MoEOverlayDispatchTicketStorage::pollCapturedPublication(
        std::string *error) const noexcept
    {
        if (error)
            error->clear();
        if (isWorkspaceDeclaration())
        {
            if (error) *error = "Workspace declaration cannot poll a dispatch completion";
            return CapturedPublicationPollStatus::Error;
        }
        if (!isBound())
        {
            if (error) *error = "Unbound dispatch ticket cannot poll a dispatch completion";
            return CapturedPublicationPollStatus::Error;
        }
        if (!source_device_.is_gpu())
            return CapturedPublicationPollStatus::Published;
        if (!hasCapturedPublicationContract())
        {
            if (error)
            {
                *error =
                    "captured ticket poll has no complete mapped publication contract";
            }
            return CapturedPublicationPollStatus::Error;
        }

        constexpr std::uint64_t kPublished = 1u;
        const std::uint64_t observed =
            std::atomic_ref<std::uint64_t>(*publication_timeline_).load(
                std::memory_order_acquire);
        if (observed == kPublished)
            return CapturedPublicationPollStatus::Published;
        if (observed > kPublished)
        {
            if (error)
            {
                *error =
                    "captured ticket publication timeline exceeded its fixed replay value";
            }
            return CapturedPublicationPollStatus::Error;
        }
        return CapturedPublicationPollStatus::Pending;
    }

    bool MoEOverlayDispatchTicketStorage::awaitCapturedPublication(
        std::string *error) noexcept
    {
        if (error)
            error->clear();
        if (isWorkspaceDeclaration())
        {
            if (error) *error = "Workspace declaration cannot await a dispatch completion";
            return false;
        }
        if (!isBound())
        {
            if (error) *error = "Unbound dispatch ticket cannot await a dispatch completion";
            return false;
        }
        if (!source_device_.is_gpu())
            return true;
        if (!hasCapturedPublicationContract())
        {
            if (error)
            {
                *error =
                    "captured ticket wait has no complete mapped publication contract";
            }
            return false;
        }

        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(
                                  collective_timeout_policy::
                                      kDefaultCollectiveTimeoutMs);
        std::uint64_t polls = 0u;
        for (;;)
        {
            const auto status = pollCapturedPublication(error);
            if (status == CapturedPublicationPollStatus::Published)
                return true;
            if (status == CapturedPublicationPollStatus::Error)
                return false;
            if ((polls & 4095u) == 4095u &&
                std::chrono::steady_clock::now() >= deadline)
            {
                if (error)
                {
                    *error =
                        "captured ticket publication exceeded the canonical 30-second protocol deadline; storage=" +
                        std::to_string(
                            reinterpret_cast<std::uintptr_t>(this)) +
                        ",publication=" +
                        std::to_string(reinterpret_cast<std::uintptr_t>(
                            publication_timeline_));
                }
                return false;
            }
            ++polls;

            /* Spin with PAUSE across ordinary sub-millisecond inter-layer gaps
             * to avoid sched_yield preemption jitter; yield only on long stalls. */
            if (polls < 262144u)
            {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            else if ((polls & 1023u) == 0u)
            {
                std::this_thread::yield();
            }
        }
    }

    MoEOverlayCanonicalRouteReturnTicketStorage::MetadataLayout
    MoEOverlayCanonicalRouteReturnTicketStorage::metadataLayout(size_t route_capacity)
    {
        if (!route_capacity) throw std::invalid_argument("Canonical ticket requires positive route capacity");
        size_t offset = sizeof(MoEOverlayCanonicalRouteTicketControl);
        offset = alignTicketOffset(offset, alignof(int32_t));
        const auto original = offset;
        offset = checkedTicketAdd(
            offset,
            checkedTicketProduct(
                route_capacity, sizeof(int32_t), "original route slots"),
            "original route slots");
        offset = alignTicketOffset(offset, alignof(int32_t));
        const auto compact = offset;
        offset = checkedTicketAdd(
            offset,
            checkedTicketProduct(
                route_capacity, sizeof(int32_t), "compact route slots"),
            "compact route slots");

        return {offset, original, compact};
    }

    void MoEOverlayCanonicalRouteReturnTicketStorage::bindFixedCapacity(
        int layer_idx,
        size_t route_capacity,
        int d_model,
        DeviceId continuation_device,
        uint64_t workspace_generation,
        std::shared_ptr<MappedHostTransferRegion> contribution_region,
        std::shared_ptr<MappedHostTransferArena> metadata_arena)
    {
        bindForGraphConstruction(ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch,
            layer_idx, route_capacity, d_model, continuation_device,
            workspace_generation, std::move(contribution_region), std::move(metadata_arena));
    }

    void MoEOverlayCanonicalRouteReturnTicketStorage::bindForGraphConstruction(
        ForwardGraphSubmissionIntent intent, int layer_idx,
        size_t route_capacity,
        int d_model,
        DeviceId continuation_device,
        uint64_t workspace_generation,
        std::shared_ptr<MappedHostTransferRegion> contribution_region,
        std::shared_ptr<MappedHostTransferArena> metadata_arena,
        MoEOverlayCanonicalRouteTicketPayload payload)
    {
        const bool contributor = payload == MoEOverlayCanonicalRouteTicketPayload::ContributorCompletion;
        if (intent != ForwardGraphSubmissionIntent::Execute &&
            intent != ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch &&
            intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
            throw std::invalid_argument("Canonical MoE ticket has an unknown forward construction intent");
        if (construction_intent_)
            throw std::logic_error("Canonical MoE ticket construction purpose is immutable");
        if (metadata_region_ || contribution_region_)
        {
            throw std::logic_error(
                "canonical route return ticket capacity is immutable after binding");
        }
        if (layer_idx < 0 || route_capacity == 0u || d_model <= 0 ||
            !continuation_device.is_gpu() || workspace_generation == 0u ||
            route_capacity >
                static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            (contributor ? bool(contribution_region) :
                payload != MoEOverlayCanonicalRouteTicketPayload::CanonicalRows ||
                !contribution_region || !contribution_region->isBound() ||
                !contribution_region->hasDevice(continuation_device)) ||
            (intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
             (!metadata_arena || metadata_arena->devices().size() != 1u ||
              metadata_arena->devices().front() != continuation_device)))
        {
            throw std::invalid_argument(
                "canonical route return ticket requires complete layer, route, mapped contribution, exact GPU, and model-owned metadata arena identity");
        }

        const size_t contribution_elements = checkedTicketProduct(
            route_capacity,
            static_cast<size_t>(d_model),
            "canonical contribution capacity");
        const size_t contribution_bytes = checkedTicketProduct(
            contribution_elements,
            sizeof(float),
            "canonical contribution bytes");
        if (!contributor && !contribution_region->contains(0u, contribution_bytes))
        {
            throw std::invalid_argument(
                "canonical route return contribution region is smaller than immutable ticket geometry");
        }

        const auto metadata = metadataLayout(route_capacity);
        const auto offset = contributor ? sizeof(MoEOverlayCanonicalRouteTicketControl) : metadata.bytes;
        original_route_slots_offset_ = metadata.original_route_slots_offset;
        compact_route_slots_offset_ = metadata.compact_route_slots_offset;

        construction_intent_ = intent;
        payload_ = payload;
        contribution_region_ = contribution_region;
        continuation_device_ = continuation_device;
        layer_idx_ = layer_idx;
        route_capacity_ = route_capacity;
        d_model_ = d_model;
        workspace_generation_ = workspace_generation;
        if (intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration)
            return;

        constexpr size_t kControlCacheLineBytes = 64u;
        metadata_region_ = metadata_arena->allocate(
            offset, kControlCacheLineBytes);
        contribution_region_ = std::move(contribution_region);
        control_host_ = static_cast<MoEOverlayCanonicalRouteTicketControl *>(
            metadata_region_->mutableHostData());
        if (!contributor)
        {
            original_route_slots_host_ = static_cast<int32_t *>(
                metadata_region_->mutableHostData(original_route_slots_offset_));
            compact_route_slots_host_ = static_cast<int32_t *>(
                metadata_region_->mutableHostData(compact_route_slots_offset_));
        }
        *control_host_ = MoEOverlayCanonicalRouteTicketControl{
            .magic = MoEOverlayCanonicalRouteTicketControl::kMagic,
            .abi_version =
                MoEOverlayCanonicalRouteTicketControl::kABIVersion,
            .workspace_generation = workspace_generation,
            .published_sequence = 0u,
            .consumed_sequence = 0u,
            .live_entry_count = 0u,
            .residency_epoch = 0u,
            .layer_idx = layer_idx,
            .route_capacity = static_cast<int32_t>(route_capacity),
            .d_model = d_model,
            .publication_status = static_cast<std::int32_t>(
                MoEOverlayCanonicalRouteTicketStatus::Empty),
        };
        continuation_device_ = continuation_device;
        layer_idx_ = layer_idx;
        route_capacity_ = route_capacity;
        d_model_ = d_model;
        workspace_generation_ = workspace_generation;
        armed_sequence_ = 0u;
        producer_lifecycle_ = ProducerLifecycle::Quiescent;
    }

    MoEOverlayCanonicalRouteReturnTicketStorage::Publication::~Publication()
    {
        reset();
    }

    MoEOverlayCanonicalRouteReturnTicketStorage::Publication::Publication(
        Publication &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          sequence_(std::exchange(other.sequence_, 0u))
    {
    }

    MoEOverlayCanonicalRouteReturnTicketStorage::Publication &
    MoEOverlayCanonicalRouteReturnTicketStorage::Publication::operator=(
        Publication &&other) noexcept
    {
        if (this == &other)
            return *this;
        reset();
        owner_ = std::exchange(other.owner_, nullptr);
        sequence_ = std::exchange(other.sequence_, 0u);
        return *this;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::Publication::authorizes(
        const MoEOverlayCanonicalRouteReturnTicketStorage& storage,
        uint64_t residency_epoch) const noexcept
    {
        if(owner_ != &storage || sequence_ == 0u || residency_epoch == 0u ||
            !storage.hasValidBoundIdentity() ||
            storage.producer_lifecycle_ != ProducerLifecycle::Armed ||
            storage.armed_sequence_ != sequence_ ||
            storage.control_host_->residency_epoch != residency_epoch)return false;
        const auto published=std::atomic_ref<uint64_t>(storage.control_host_->published_sequence).load(std::memory_order_acquire);
        const auto consumed=std::atomic_ref<uint64_t>(storage.control_host_->consumed_sequence).load(std::memory_order_acquire);
        return published==consumed && published!=std::numeric_limits<uint64_t>::max() && sequence_==published+1u;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::Publication::publish(
        size_t live_entry_count) noexcept
    {
        if (!owner_ || sequence_ == 0u ||
            !owner_->publishArmed(sequence_, live_entry_count, /*fixed_point_prefill=*/false))
        {
            return false;
        }
        owner_ = nullptr;
        sequence_ = 0u;
        return true;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::Publication::publishFixedPointPrefill(
        size_t live_entry_count) noexcept
    {
        if (!owner_ || sequence_ == 0u ||
            !owner_->publishArmed(sequence_, live_entry_count, /*fixed_point_prefill=*/true))
        {
            return false;
        }
        owner_ = nullptr;
        sequence_ = 0u;
        return true;
    }

    void MoEOverlayCanonicalRouteReturnTicketStorage::Publication::reset()
        noexcept
    {
        if (owner_ && sequence_ != 0u)
            owner_->cancelArmed(sequence_);
        owner_ = nullptr;
        sequence_ = 0u;
    }

    MoEOverlayCanonicalRouteReturnTicketStorage::Publication
    MoEOverlayCanonicalRouteReturnTicketStorage::arm(
        uint64_t residency_epoch) noexcept
    {
        if (!hasValidBoundIdentity() || residency_epoch == 0u ||
            producer_lifecycle_ != ProducerLifecycle::Quiescent)
            return {};

        const std::uint64_t published =
            std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
                .load(std::memory_order_acquire);
        const std::uint64_t consumed =
            std::atomic_ref<std::uint64_t>(control_host_->consumed_sequence)
                .load(std::memory_order_acquire);
        /* One mapped payload has one producer and one consumer. Refusing reuse
         * while a publication is live makes overwrite-before-consume impossible
         * and turns a missing GPU acknowledgement into a precise hard failure. */
        if (published != consumed ||
            published == std::numeric_limits<std::uint64_t>::max())
        {
            return {};
        }

        control_host_->live_entry_count = 0u;
        control_host_->residency_epoch = residency_epoch;
        control_host_->publication_status = static_cast<std::int32_t>(
            MoEOverlayCanonicalRouteTicketStatus::Empty);
        armed_sequence_ = published + 1u;
        producer_lifecycle_ = ProducerLifecycle::Armed;
        return Publication(this, armed_sequence_);
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::publishArmed(
        uint64_t sequence, size_t live_entry_count,
        bool fixed_point_prefill) noexcept
    {
        if (!hasValidBoundIdentity() ||
            producer_lifecycle_ != ProducerLifecycle::Armed ||
            (fixed_point_prefill && metadataOnly()) ||
            (metadataOnly() ? live_entry_count != 0u : live_entry_count > route_capacity_) ||
            control_host_->residency_epoch == 0u || armed_sequence_ == 0u ||
            sequence != armed_sequence_)
        {
            return false;
        }
        const std::uint64_t published =
            std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
                .load(std::memory_order_acquire);
        const std::uint64_t consumed =
            std::atomic_ref<std::uint64_t>(control_host_->consumed_sequence)
                .load(std::memory_order_acquire);
        if (published != consumed || armed_sequence_ != published + 1u)
            return false;

        control_host_->live_entry_count = live_entry_count;
        control_host_->publication_status = static_cast<std::int32_t>(
            fixed_point_prefill
                ? MoEOverlayCanonicalRouteTicketStatus::SuccessFixedPoint32Adaptive16
                : MoEOverlayCanonicalRouteTicketStatus::Success);
        std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
            .store(armed_sequence_, std::memory_order_release);
        armed_sequence_ = 0u;
        producer_lifecycle_ = ProducerLifecycle::Quiescent;
        return true;
    }

    void MoEOverlayCanonicalRouteReturnTicketStorage::cancelArmed(
        uint64_t sequence) noexcept
    {
        if (producer_lifecycle_ != ProducerLifecycle::Armed ||
            sequence == 0u || sequence != armed_sequence_)
        {
            return;
        }
        /* Nothing was release-published, so no GPU may observe these partial
         * bytes. Restore only host producer ownership; monotonic cursors remain
         * unchanged and the next arm receives the same unused sequence. */
        control_host_->live_entry_count = 0u;
        control_host_->residency_epoch = 0u;
        control_host_->publication_status = static_cast<std::int32_t>(
            MoEOverlayCanonicalRouteTicketStatus::Empty);
        armed_sequence_ = 0u;
        producer_lifecycle_ = ProducerLifecycle::Quiescent;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::publishAbort() noexcept
    {
        if (!hasValidBoundIdentity() ||
            producer_lifecycle_ != ProducerLifecycle::Quiescent)
        {
            return false;
        }

        const std::uint64_t published =
            std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
                .load(std::memory_order_acquire);
        const std::uint64_t consumed =
            std::atomic_ref<std::uint64_t>(control_host_->consumed_sequence)
                .load(std::memory_order_acquire);
        if (published < consumed || published - consumed > 1u)
            return false;
        if (published > consumed)
        {
            /* A successfully published payload (or an earlier abort in this
             * drain pass) already gives the captured consumer a progress edge.
             * Never mutate its bytes while the GPU owns them. */
            return true;
        }
        if (published == std::numeric_limits<std::uint64_t>::max())
            return false;

        control_host_->live_entry_count = 0u;
        control_host_->residency_epoch = 0u;
        control_host_->publication_status = static_cast<std::int32_t>(
            MoEOverlayCanonicalRouteTicketStatus::Aborted);
        std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
            .store(published + 1u, std::memory_order_release);
        return true;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::payloadReady()
        const noexcept
    {
        if (!hasValidBoundIdentity() ||
            producer_lifecycle_ != ProducerLifecycle::Quiescent)
        {
            return false;
        }
        const std::uint64_t published =
            std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
                .load(std::memory_order_acquire);
        const std::uint64_t consumed =
            std::atomic_ref<std::uint64_t>(control_host_->consumed_sequence)
                .load(std::memory_order_acquire);
        return published > consumed && published - consumed == 1u &&
               moeOverlayCanonicalRouteTicketStatusSucceeded(
                   static_cast<MoEOverlayCanonicalRouteTicketStatus>(
                       control_host_->publication_status)) &&
               control_host_->residency_epoch != 0u &&
               (metadataOnly() ? control_host_->live_entry_count == 0u :
                   control_host_->live_entry_count <= route_capacity_);
    }

    MoEOverlayCanonicalRouteSourceLayout MoEOverlayCanonicalRouteSourceLayout::originalSlots() noexcept
    {
        return {MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot, 0};
    }

    MoEOverlayCanonicalRouteSourceLayout MoEOverlayCanonicalRouteSourceLayout::compactSlots() noexcept
    {
        return {MoEOverlayCanonicalRouteSourceIndex::CompactRouteSlot, 0};
    }

    MoEOverlayCanonicalRouteSourceLayout MoEOverlayCanonicalRouteSourceLayout::compactExecutionRows(size_t route_width)
    {
        if (!route_width)
            throw std::invalid_argument("CPU canonical route execution requires a positive source stride");
        return {MoEOverlayCanonicalRouteSourceIndex::CompactRouteSlot, route_width};
    }

    bool MoEOverlayCanonicalRouteSourceLayout::compatibleWith(int packet_top_k) const noexcept
    {
        return packet_top_k > 0 && execution_width_ <= static_cast<size_t>(packet_top_k);
    }

    std::optional<size_t> MoEOverlayCanonicalRouteSourceLayout::rowIndex(
        int32_t original_slot, int32_t compact_slot, int packet_top_k) const noexcept
    {
        if (!compatibleWith(packet_top_k) || original_slot < 0 || compact_slot < 0)
            return std::nullopt;
        if (index_ == MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot)
            return static_cast<size_t>(original_slot);
        const size_t compact = static_cast<size_t>(compact_slot);
        if (!execution_width_)
            return compact;
        const size_t row = compact / static_cast<size_t>(packet_top_k);
        const size_t route = compact % static_cast<size_t>(packet_top_k);
        if (route >= execution_width_ ||
            row > (std::numeric_limits<size_t>::max() - route) / execution_width_)
            return std::nullopt;
        return row * execution_width_ + route;
    }

    bool preweightMoEOverlayCanonicalRouteRows(const MoEOverlaySparseRows& input,
        std::span<const float> source,MoEOverlayCanonicalRouteSourceLayout source_layout,
        std::span<float> destination,MoEOverlayCanonicalRouteSourceIndex destination_index) noexcept
    {
        const auto valid_index=[](auto index) {return index==MoEOverlayCanonicalRouteSourceIndex::CompactRouteSlot ||
            index==MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot;};
        if(!source_layout.compatibleWith(input.top_k) || !valid_index(destination_index) || input.d_model<=0 ||
           input.top_k<=0 || input.live_row_count>input.row_capacity ||
           input.live_entry_count>input.entry_capacity || (input.live_entry_count && !input.live_row_count))return false;
        const size_t width=static_cast<size_t>(input.d_model),count=input.live_entry_count;
        if(count==0)return true; // Empty work publishes protocol metadata, never touches inactive row storage.
        const auto maximum=std::numeric_limits<size_t>::max();
        if(source.size()%width || destination.size()%width || source.size()>maximum/sizeof(float) ||
           destination.size()>maximum/sizeof(float) || count>maximum/sizeof(int32_t) ||
           (source.size() && !source.data()) || (destination.size() && !destination.data()) ||
           (count && (!input.original_route_slots_host || !input.compact_route_slots_host || !input.route_weights_host)))return false;
        const auto overlaps=[](const void* a,size_t an,const void* b,size_t bn) {
            if(!an || !bn)return false;
            const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
            if(!a || !b || an>std::numeric_limits<uintptr_t>::max()-x || bn>std::numeric_limits<uintptr_t>::max()-y)return true;
            return x<y+bn && y<x+an;
        };
        if(overlaps(source.data(),source.size_bytes(),destination.data(),destination.size_bytes()) ||
           overlaps(input.original_route_slots_host,count*sizeof(int32_t),destination.data(),destination.size_bytes()) ||
           overlaps(input.compact_route_slots_host,count*sizeof(int32_t),destination.data(),destination.size_bytes()) ||
           overlaps(input.route_weights_host,count*sizeof(float),destination.data(),destination.size_bytes()))return false;
        const auto source_capacity=source.size()/width,destination_capacity=destination.size()/width;
        int32_t previous_original=-1,previous_compact=-1;
        for(size_t entry=0;entry<count;++entry) {
            const auto original=input.original_route_slots_host[entry],compact=input.compact_route_slots_host[entry];
            if(original<=previous_original || compact<=previous_compact || !std::isfinite(input.route_weights_host[entry]))return false;
            const auto source_slot=source_layout.rowIndex(original,compact,input.top_k);
            const auto destination_slot=static_cast<size_t>(destination_index==MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot?original:compact);
            if(!source_slot || *source_slot>=source_capacity || destination_slot>=destination_capacity)return false;
            previous_original=original;previous_compact=compact;
        }
        // Metadata validation is complete. Rows are disjoint, so the original
        // per-element multiply has one writer and the same arithmetic order on
        // either side of the local/remote publication boundary.
        const auto write_entry=[&](size_t entry) {
            const auto source_slot=*source_layout.rowIndex(input.original_route_slots_host[entry],
                input.compact_route_slots_host[entry],input.top_k);
            const auto destination_slot=static_cast<size_t>(destination_index==MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot
                ?input.original_route_slots_host[entry]:input.compact_route_slots_host[entry]);
            const float weight=input.route_weights_host[entry];
            for(size_t column=0;column<width;++column)
                destination[destination_slot*width+column]=source[source_slot*width+column]*weight;
        };
        constexpr size_t parallel_entries=8;
        if(!omp_in_parallel() && count>=parallel_entries) {
::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
            for(int64_t entry=0;entry<static_cast<int64_t>(count);++entry)write_entry(static_cast<size_t>(entry));
        } else for(size_t entry=0;entry<count;++entry)write_entry(entry);
        // Preserve the original publication diagnostic policy: normal serving
        // does not add a second serial pass over the complete routed payload.
        if(debugEnv().validation.fail_on_nan) for(size_t entry=0;entry<count;++entry) {
            const auto slot=static_cast<size_t>(destination_index==MoEOverlayCanonicalRouteSourceIndex::OriginalRouteSlot
                ?input.original_route_slots_host[entry]:input.compact_route_slots_host[entry]);
            for(size_t column=0;column<width;++column)if(!std::isfinite(destination[slot*width+column]))return false;
        }
        return true;
    }

    bool copyMoEOverlayCanonicalRouteRowsToHostReturn(const MoEOverlaySparseRows& input,
        std::span<const float> source,MoEOverlayReturnRows& output) noexcept
    {
        const auto maximum=std::numeric_limits<size_t>::max();
        if(input.d_model<=0 || input.top_k<=0 || input.live_row_count>input.row_capacity ||
            input.live_entry_count>input.entry_capacity || (input.live_entry_count && !input.live_row_count) ||
            output.layout!=MoEOverlayReturnLayout::CanonicalExpertRoutes || output.d_model!=input.d_model ||
            input.live_entry_count>output.row_capacity) return false;
        const auto width=static_cast<size_t>(input.d_model),count=input.live_entry_count;
        if(source.size()%width || source.size()>maximum/sizeof(float) ||
            output.row_capacity>maximum/width/sizeof(float) || output.row_capacity>maximum/sizeof(int32_t) ||
            input.entry_capacity>maximum/sizeof(int32_t) || input.entry_capacity>maximum/sizeof(float)) return false;
        const auto overlaps=[](const void* a,size_t an,const void* b,size_t bn) {
            if(!an || !bn) return false;
            const auto left=reinterpret_cast<uintptr_t>(a),right=reinterpret_cast<uintptr_t>(b);
            if(!a || !b || an>std::numeric_limits<uintptr_t>::max()-left || bn>std::numeric_limits<uintptr_t>::max()-right)
                return true;
            return left<right+bn && right<left+an;
        };
        const auto payload_bytes=output.row_capacity*width*sizeof(float),id_bytes=output.row_capacity*sizeof(int32_t);
        if(count && (!input.original_route_slots_host || !input.compact_route_slots_host || !input.route_weights_host ||
            !output.output_rows_fp32 || !output.row_ids_host || !source.data())) return false;
        if(overlaps(source.data(),source.size_bytes(),output.output_rows_fp32,payload_bytes) ||
            overlaps(source.data(),source.size_bytes(),output.row_ids_host,id_bytes) ||
            overlaps(output.row_ids_host,id_bytes,output.output_rows_fp32,payload_bytes)) return false;
        for(const auto* original:{static_cast<const void*>(input.original_route_slots_host),
                static_cast<const void*>(input.compact_route_slots_host),static_cast<const void*>(input.route_weights_host)})
            if(overlaps(original,input.entry_capacity*sizeof(int32_t),output.output_rows_fp32,payload_bytes) ||
                overlaps(original,input.entry_capacity*sizeof(int32_t),output.row_ids_host,id_bytes)) return false;
        int32_t previous_original=-1,previous_compact=-1;
        for(size_t entry=0;entry<count;++entry) {
            const auto slot=input.original_route_slots_host[entry],compact=input.compact_route_slots_host[entry];
            if(slot<=previous_original || compact<=previous_compact || static_cast<size_t>(slot)>=source.size()/width ||
                !std::isfinite(input.route_weights_host[entry])) return false;
            previous_original=slot;previous_compact=compact;
        }
        // Validation precedes all stores. Copy raw FP32 bytes without weighting
        // or reduction, so the original continuation's ordered FMA remains the
        // sole top-k arithmetic authority. Inactive packet tails are untouched.
        forEachMoEOverlayHostRow(count, width * sizeof(float), [&](size_t entry) {
            const auto slot=input.original_route_slots_host[entry];
            output.row_ids_host[entry]=slot;
            std::copy_n(source.data()+static_cast<size_t>(slot)*width,width,output.output_rows_fp32+entry*width);
        });
        output.key=input.key;
        output.residency_epoch=input.residency_epoch;
        output.source_participant=input.target_participant;output.target_participant=input.source_participant;
        output.live_row_count=count;
        return true;
    }

    namespace
    {
        constexpr float kCPUPrefillFixedPointScale = 4096.0f;
        constexpr float kCPUPrefillFixedPointClamp = 16000.0f;
        constexpr size_t kCPUPrefillFixedStackWidthMax = 8192u;
        constexpr size_t kCPUPrefillFixedStripeTokens = 4096u;

        /**
         * @brief Quantize one FP32 weighted route value to exact IEEE round-to-nearest-even
         *        int32 fixed-point (`scale = 2^12`, clamped to `[-16000, 16000]`),
         *        matching GPU `quantizePrefillFixed32` bit-for-bit.
         */
        inline int32_t quantizePrefillFixed32Scalar(float v) noexcept
        {
            const float clamped =
                std::max(-kCPUPrefillFixedPointClamp, std::min(kCPUPrefillFixedPointClamp, v));
            return static_cast<int32_t>(std::nearbyintf(clamped * kCPUPrefillFixedPointScale));
        }

        /**
         * @brief Accumulate `quantize(src[c] * weight)` into `acc[c]` using runtime ISA dispatch
         *        (`AVX-512` / `AVX2` / `Scalar`).
         */
        inline void accumulateWeightedFixed32Row(
            int32_t *__restrict__ acc,
            const float *__restrict__ src,
            float weight,
            size_t width,
            bool first_route,
            ISALevel isa,
            bool check_finite,
            bool &nonfinite_out) noexcept
        {
            size_t c = 0u;
#if defined(__AVX512F__)
            if (isa == ISALevel::AVX512 && !check_finite)
            {
                const __m512 v_w = _mm512_set1_ps(weight);
                const __m512 v_scale = _mm512_set1_ps(kCPUPrefillFixedPointScale);
                const __m512 v_pos = _mm512_set1_ps(kCPUPrefillFixedPointClamp);
                const __m512 v_neg = _mm512_set1_ps(-kCPUPrefillFixedPointClamp);
                for (; c + 16u <= width; c += 16u)
                {
                    const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(src + c), v_w);
                    const __m512 cl = _mm512_max_ps(v_neg, _mm512_min_ps(v_pos, x));
                    const __m512i q = _mm512_cvt_roundps_epi32(
                        _mm512_mul_ps(cl, v_scale),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    if (first_route)
                    {
                        _mm512_storeu_si512(reinterpret_cast<__m512i *>(acc + c), q);
                    }
                    else
                    {
                        const __m512i prev =
                            _mm512_loadu_si512(reinterpret_cast<const __m512i *>(acc + c));
                        _mm512_storeu_si512(
                            reinterpret_cast<__m512i *>(acc + c), _mm512_add_epi32(prev, q));
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if ((isa == ISALevel::AVX2 || isa == ISALevel::AVX512) && !check_finite)
            {
                const __m256 v_w = _mm256_set1_ps(weight);
                const __m256 v_scale = _mm256_set1_ps(kCPUPrefillFixedPointScale);
                const __m256 v_pos = _mm256_set1_ps(kCPUPrefillFixedPointClamp);
                const __m256 v_neg = _mm256_set1_ps(-kCPUPrefillFixedPointClamp);
                for (; c + 8u <= width; c += 8u)
                {
                    const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(src + c), v_w);
                    const __m256 cl = _mm256_max_ps(v_neg, _mm256_min_ps(v_pos, x));
                    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(cl, v_scale));
                    if (first_route)
                    {
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(acc + c), q);
                    }
                    else
                    {
                        const __m256i prev =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + c));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i *>(acc + c), _mm256_add_epi32(prev, q));
                    }
                }
            }
#endif
            (void)isa;
            for (; c < width; ++c)
            {
                const float weighted = src[c] * weight;
                if (check_finite && !std::isfinite(weighted))
                    nonfinite_out = true;
                const int32_t q = quantizePrefillFixed32Scalar(weighted);
                acc[c] = first_route ? q : (acc[c] + q);
            }
        }

        /**
         * @brief Sum participant partials in exact ascending participant order, multiply
         *        by router weight, quantize to exact fixed-point int32, and accumulate into `acc`.
         */
        inline void accumulateShardCombinedFixed32Row(
            int32_t *__restrict__ acc,
            const float *const *__restrict__ participant_rows,
            size_t population,
            float weight,
            size_t width,
            bool first_route,
            ISALevel isa,
            bool check_finite,
            bool &nonfinite_out) noexcept
        {
            size_t c = 0u;
#if defined(__AVX512F__)
            if (isa == ISALevel::AVX512 && !check_finite)
            {
                const __m512 v_w = _mm512_set1_ps(weight);
                const __m512 v_scale = _mm512_set1_ps(kCPUPrefillFixedPointScale);
                const __m512 v_pos = _mm512_set1_ps(kCPUPrefillFixedPointClamp);
                const __m512 v_neg = _mm512_set1_ps(-kCPUPrefillFixedPointClamp);
                if (population == 2u)
                {
                    const float *__restrict__ r0 = participant_rows[0];
                    const float *__restrict__ r1 = participant_rows[1];
                    if (first_route)
                    {
                        for (; c + 16u <= width; c += 16u)
                        {
                            const __m512 sum = _mm512_add_ps(_mm512_loadu_ps(r0 + c), _mm512_loadu_ps(r1 + c));
                            const __m512 cl = _mm512_max_ps(v_neg, _mm512_min_ps(v_pos, _mm512_mul_ps(sum, v_w)));
                            const __m512i q = _mm512_cvt_roundps_epi32(
                                _mm512_mul_ps(cl, v_scale),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            _mm512_storeu_si512(reinterpret_cast<__m512i *>(acc + c), q);
                        }
                    }
                    else
                    {
                        for (; c + 16u <= width; c += 16u)
                        {
                            const __m512 sum = _mm512_add_ps(_mm512_loadu_ps(r0 + c), _mm512_loadu_ps(r1 + c));
                            const __m512 cl = _mm512_max_ps(v_neg, _mm512_min_ps(v_pos, _mm512_mul_ps(sum, v_w)));
                            const __m512i q = _mm512_cvt_roundps_epi32(
                                _mm512_mul_ps(cl, v_scale),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            const __m512i prev = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(acc + c));
                            _mm512_storeu_si512(reinterpret_cast<__m512i *>(acc + c), _mm512_add_epi32(prev, q));
                        }
                    }
                }
                else
                {
                    for (; c + 16u <= width; c += 16u)
                    {
                        __m512 sum = _mm512_loadu_ps(participant_rows[0] + c);
                        for (size_t p = 1u; p < population; ++p)
                            sum = _mm512_add_ps(sum, _mm512_loadu_ps(participant_rows[p] + c));
                        const __m512 x = _mm512_mul_ps(sum, v_w);
                        const __m512 cl = _mm512_max_ps(v_neg, _mm512_min_ps(v_pos, x));
                        const __m512i q = _mm512_cvt_roundps_epi32(
                            _mm512_mul_ps(cl, v_scale),
                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                        if (first_route)
                        {
                            _mm512_storeu_si512(reinterpret_cast<__m512i *>(acc + c), q);
                        }
                        else
                        {
                            const __m512i prev =
                                _mm512_loadu_si512(reinterpret_cast<const __m512i *>(acc + c));
                            _mm512_storeu_si512(
                                reinterpret_cast<__m512i *>(acc + c), _mm512_add_epi32(prev, q));
                        }
                    }
                }
            }
#endif
#if defined(__AVX2__)
            if ((isa == ISALevel::AVX2 || isa == ISALevel::AVX512) && !check_finite)
            {
                const __m256 v_w = _mm256_set1_ps(weight);
                const __m256 v_scale = _mm256_set1_ps(kCPUPrefillFixedPointScale);
                const __m256 v_pos = _mm256_set1_ps(kCPUPrefillFixedPointClamp);
                const __m256 v_neg = _mm256_set1_ps(-kCPUPrefillFixedPointClamp);
                for (; c + 8u <= width; c += 8u)
                {
                    __m256 sum = _mm256_loadu_ps(participant_rows[0] + c);
                    for (size_t p = 1u; p < population; ++p)
                        sum = _mm256_add_ps(sum, _mm256_loadu_ps(participant_rows[p] + c));
                    const __m256 x = _mm256_mul_ps(sum, v_w);
                    const __m256 cl = _mm256_max_ps(v_neg, _mm256_min_ps(v_pos, x));
                    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(cl, v_scale));
                    if (first_route)
                    {
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(acc + c), q);
                    }
                    else
                    {
                        const __m256i prev =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + c));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i *>(acc + c), _mm256_add_epi32(prev, q));
                    }
                }
            }
#endif
            (void)isa;
            for (; c < width; ++c)
            {
                float sum = participant_rows[0][c];
                for (size_t p = 1u; p < population; ++p)
                    sum += participant_rows[p][c];
                const float weighted = sum * weight;
                if (check_finite && !std::isfinite(weighted))
                    nonfinite_out = true;
                const int32_t q = quantizePrefillFixed32Scalar(weighted);
                acc[c] = first_route ? q : (acc[c] + q);
            }
        }

        /**
         * @brief Adaptively pack one accumulated int32 row into mapped ticket storage as
         *        either signed int16 (when all elements fit in `[-32768, 32767]`) or lossless
         *        int32. Supports both out-of-place (`acc != dst_slot`) and in-place compaction.
         * @return True if stored as 32-bit int32 (wide), false if stored as 16-bit int16.
         */
        inline bool packFixed32RowAdaptive(
            const int32_t *acc,
            float *dst_slot,
            size_t width,
            ISALevel isa) noexcept
        {
            bool is_wide = false;
            size_t c = 0u;
#if defined(__AVX512F__)
            if (isa == ISALevel::AVX512)
            {
                const __m512i v_lo = _mm512_set1_epi32(-32768);
                const __m512i v_hi = _mm512_set1_epi32(32767);
                __mmask16 wide_mask = 0;
                for (; c + 16u <= width; c += 16u)
                {
                    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(acc + c));
                    wide_mask |= _mm512_cmplt_epi32_mask(v, v_lo) | _mm512_cmpgt_epi32_mask(v, v_hi);
                }
                if (wide_mask != 0)
                    is_wide = true;
            }
#endif
#if defined(__AVX2__)
            if (!is_wide && (isa == ISALevel::AVX2 || isa == ISALevel::AVX512))
            {
                const __m256i v_lo = _mm256_set1_epi32(-32768);
                const __m256i v_hi = _mm256_set1_epi32(32767);
                __m256i any_out = _mm256_setzero_si256();
                for (; c + 8u <= width; c += 8u)
                {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + c));
                    const __m256i lt = _mm256_cmpgt_epi32(v_lo, v);
                    const __m256i gt = _mm256_cmpgt_epi32(v, v_hi);
                    any_out = _mm256_or_si256(any_out, _mm256_or_si256(lt, gt));
                }
                if (!_mm256_testz_si256(any_out, any_out))
                    is_wide = true;
            }
#endif
            for (; !is_wide && c < width; ++c)
            {
                if (acc[c] < -32768 || acc[c] > 32767)
                    is_wide = true;
            }

            if (is_wide)
            {
                auto *dst_i32 = reinterpret_cast<int32_t *>(dst_slot);
                if (dst_i32 != acc)
                    std::memcpy(dst_i32, acc, width * sizeof(int32_t));
                return true;
            }

            auto *dst_i16 = reinterpret_cast<int16_t *>(dst_slot);
            c = 0u;
#if defined(__AVX512F__)
            if (isa == ISALevel::AVX512)
            {
                for (; c + 16u <= width; c += 16u)
                {
                    const __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(acc + c));
                    const __m256i p = _mm512_cvtepi32_epi16(v);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_i16 + c), p);
                }
            }
#endif
#if defined(__AVX2__)
            if (isa == ISALevel::AVX2 || isa == ISALevel::AVX512)
            {
                for (; c + 16u <= width; c += 16u)
                {
                    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + c));
                    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(acc + c + 8u));
                    const __m256i packed = _mm256_packs_epi32(lo, hi);
                    const __m256i ordered = _mm256_permute4x64_epi64(packed, 0xD8);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_i16 + c), ordered);
                }
            }
#endif
            (void)isa;
            for (; c < width; ++c)
                dst_i16[c] = static_cast<int16_t>(acc[c]);
            return false;
        }
    } // namespace

    bool publishMoEOverlayCanonicalRouteRows(MoEOverlayCanonicalRouteReturnTicketStorage& ticket,
        MoEOverlayCanonicalRouteReturnTicketStorage::Publication& publication,
        const MoEOverlaySparseRows& input,std::span<const float> source,
        MoEOverlayCanonicalRouteSourceLayout source_layout) noexcept
    {
        if(!publication || !publication.belongsTo(ticket) || !ticket.hasValidBoundIdentity() ||
           input.residency_epoch==0 || input.key.layer_idx!=ticket.layerIndex() || input.d_model!=ticket.dModel() ||
           input.live_entry_count>ticket.routeCapacity() || !ticket.originalRouteSlotsHost() ||
           !ticket.compactRouteSlotsHost() || !ticket.contributionRowsHost())return false;
        const size_t width=static_cast<size_t>(ticket.dModel());
        if(ticket.routeCapacity()>std::numeric_limits<size_t>::max()/width)return false;
        // Original slots are consumer coordinates even when source values are
        // compact. They must fit the exact captured ticket before any write.
        for(size_t entry=0;entry<input.live_entry_count;++entry)
            if(!input.original_route_slots_host || input.original_route_slots_host[entry]<0 ||
               static_cast<size_t>(input.original_route_slots_host[entry])>=ticket.routeCapacity())return false;
        if(ticket.prefillFixedPointEnabled() &&
           input.key.histogram_source == ExpertHistogramSource::PrefillChunk)
        {
            if(!source_layout.compatibleWith(input.top_k) || input.d_model<=0 ||
               input.top_k<=0 || input.live_row_count>input.row_capacity ||
               input.live_entry_count>input.entry_capacity || (input.live_entry_count && !input.live_row_count))
                return false;
            const size_t count = input.live_entry_count;
            if(count == 0u)
                return publication.publishFixedPointPrefill(0u);
            const auto maximum = std::numeric_limits<size_t>::max();
            if(source.size()%width || source.size()>maximum/sizeof(float) ||
               count>maximum/sizeof(int32_t) || !source.data() ||
               !input.original_route_slots_host || !input.compact_route_slots_host || !input.route_weights_host)
                return false;
            const size_t ticket_payload_bytes = ticket.routeCapacity() * width * sizeof(float);
            const auto overlaps = [](const void* a, size_t an, const void* b, size_t bn) {
                if(!an || !bn) return false;
                const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
                if(!a || !b || an > std::numeric_limits<uintptr_t>::max() - x ||
                   bn > std::numeric_limits<uintptr_t>::max() - y) return true;
                return x < y + bn && y < x + an;
            };
            if(overlaps(source.data(), source.size_bytes(), ticket.contributionRowsHost(), ticket_payload_bytes) ||
               overlaps(input.original_route_slots_host, count*sizeof(int32_t), ticket.contributionRowsHost(), ticket_payload_bytes) ||
               overlaps(input.compact_route_slots_host, count*sizeof(int32_t), ticket.contributionRowsHost(), ticket_payload_bytes) ||
               overlaps(input.route_weights_host, count*sizeof(float), ticket.contributionRowsHost(), ticket_payload_bytes))
                return false;
            const size_t source_capacity = source.size() / width;
            int32_t previous_original = -1, previous_compact = -1;
            for(size_t entry = 0u; entry < count; ++entry)
            {
                const auto original_slot = input.original_route_slots_host[entry];
                const auto compact_slot = input.compact_route_slots_host[entry];
                if(original_slot <= previous_original || compact_slot <= previous_compact ||
                   !std::isfinite(input.route_weights_host[entry]))
                    return false;
                const auto source_slot = source_layout.rowIndex(original_slot, compact_slot, input.top_k);
                if(!source_slot || *source_slot >= source_capacity)
                    return false;
                previous_original = original_slot;
                previous_compact = compact_slot;
            }

            const ISALevel isa = activeISALevel();
            const bool check_finite = debugEnv().validation.fail_on_nan;
            std::atomic<bool> any_nonfinite{false};
            size_t next_entry = 0u;
            size_t dest_row_base = 0u;
            while(next_entry < count)
            {
                std::array<size_t, kCPUPrefillFixedStripeTokens + 1u> run_starts{};
                size_t num_runs = 0u;
                while(next_entry < count && num_runs < kCPUPrefillFixedStripeTokens)
                {
                    run_starts[num_runs++] = next_entry;
                    const int32_t tok = input.original_route_slots_host[next_entry] / input.top_k;
                    ++next_entry;
                    while(next_entry < count &&
                          input.original_route_slots_host[next_entry] / input.top_k == tok)
                    {
                        ++next_entry;
                    }
                }
                run_starts[num_runs] = next_entry;

                const auto process_run = [&](size_t r) {
                    const size_t begin = run_starts[r];
                    const size_t end = run_starts[r + 1u];
                    const size_t dest_row = dest_row_base + r;
                    float *const dst_slot = ticket.contributionRowsHost() + dest_row * width;
                    bool local_nonfinite = false;
                    bool is_wide = false;
                    if(width <= kCPUPrefillFixedStackWidthMax)
                    {
                        alignas(64) std::array<int32_t, kCPUPrefillFixedStackWidthMax> acc_buf;
                        for(size_t e = begin; e < end; ++e)
                        {
                            const size_t src_slot = *source_layout.rowIndex(
                                input.original_route_slots_host[e],
                                input.compact_route_slots_host[e], input.top_k);
                            accumulateWeightedFixed32Row(
                                acc_buf.data(), source.data() + src_slot * width,
                                input.route_weights_host[e], width, e == begin,
                                isa, check_finite, local_nonfinite);
                        }
                        is_wide = packFixed32RowAdaptive(acc_buf.data(), dst_slot, width, isa);
                    }
                    else
                    {
                        auto *const acc_in_place = reinterpret_cast<int32_t *>(dst_slot);
                        for(size_t e = begin; e < end; ++e)
                        {
                            const size_t src_slot = *source_layout.rowIndex(
                                input.original_route_slots_host[e],
                                input.compact_route_slots_host[e], input.top_k);
                            accumulateWeightedFixed32Row(
                                acc_in_place, source.data() + src_slot * width,
                                input.route_weights_host[e], width, e == begin,
                                isa, check_finite, local_nonfinite);
                        }
                        is_wide = packFixed32RowAdaptive(acc_in_place, dst_slot, width, isa);
                    }
                    if(local_nonfinite)
                        any_nonfinite.store(true, std::memory_order_relaxed);
                    ticket.originalRouteSlotsHost()[begin] = input.original_route_slots_host[begin];
                    ticket.compactRouteSlotsHost()[begin] =
                        static_cast<int32_t>(dest_row) |
                        (is_wide ? kMoEOverlayCanonicalTicketCompactWideFlag : 0);
                    for(size_t e = begin + 1u; e < end; ++e)
                    {
                        ticket.originalRouteSlotsHost()[e] = input.original_route_slots_host[e];
                        ticket.compactRouteSlotsHost()[e] = kMoEOverlayCanonicalTicketZeroSlot;
                    }
                };

                constexpr size_t kParallelRuns = 8u;
                if(!omp_in_parallel() && num_runs >= kParallelRuns)
                {
                    ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                    for(int64_t r = 0; r < static_cast<int64_t>(num_runs); ++r)
                        process_run(static_cast<size_t>(r));
                }
                else
                {
                    for(size_t r = 0u; r < num_runs; ++r)
                        process_run(r);
                }
                dest_row_base += num_runs;
            }
            if(any_nonfinite.load(std::memory_order_relaxed))
                return false;
            return publication.publishFixedPointPrefill(count);
        }
        if(!preweightMoEOverlayCanonicalRouteRows(input,source,source_layout,
            {ticket.contributionRowsHost(),ticket.routeCapacity()*width},
            MoEOverlayCanonicalRouteSourceIndex::CompactRouteSlot))return false;
        for(size_t entry=0;entry<input.live_entry_count;++entry) {
            ticket.originalRouteSlotsHost()[entry]=input.original_route_slots_host[entry];
            ticket.compactRouteSlotsHost()[entry]=input.compact_route_slots_host[entry];
        }
        return publication.publish(input.live_entry_count);
    }

    bool combineAndPublishMoEOverlayCanonicalShardRouteRows(
        MoEOverlayCanonicalRouteReturnTicketStorage& ticket,
        MoEOverlayCanonicalRouteReturnTicketStorage::Publication& publication,
        const MoEOverlaySparseRows& input,
        const cpu::moe::CanonicalShardRouteRecordArgs& original) noexcept
    {
        if (!publication.authorizes(ticket,input.residency_epoch) ||
            input.key.layer_idx!=ticket.layerIndex() || input.d_model!=ticket.dModel() ||
            input.top_k<=0 || input.live_row_count>input.row_capacity ||
            input.live_entry_count>input.entry_capacity ||
            input.live_entry_count>ticket.routeCapacity() ||
            (input.live_entry_count && !input.live_row_count) ||
            original.columns!=input.d_model || original.top_k!=input.top_k ||
            !original.sparse_routes || original.preweighted_output ||
            !ticket.originalRouteSlotsHost() || !ticket.compactRouteSlotsHost() ||
            !ticket.contributionRowsHost()) return false;
        const auto &sparse=*original.sparse_routes;
        const size_t count=input.live_entry_count,width=static_cast<size_t>(input.d_model);
        const auto maximum=std::numeric_limits<size_t>::max();
        if(ticket.routeCapacity()>maximum/width || ticket.routeCapacity()*width>maximum/sizeof(float) ||
           count>maximum/sizeof(int32_t) ||
           sparse.original_slots.size()!=count || sparse.expert_ids.size()!=count || sparse.weights.size()!=count ||
           sparse.original_slots.data()!=input.original_route_slots_host ||
           sparse.expert_ids.data()!=input.expert_ids_host || sparse.weights.data()!=input.route_weights_host ||
           (count && !input.compact_route_slots_host))return false;
        if(original.records.size()>maximum/sizeof(float) ||
           original.source_ranges.size()>maximum/sizeof(RootedFloatRecordRange) ||
           original.selected_expert_ids.size()>maximum/sizeof(int) ||
           original.participant_route_maps.size()>maximum/sizeof(int32_t) ||
           original.required_route_weights.size()>maximum/sizeof(float) ||
           original.combined_route_rows.size()>maximum/sizeof(float))return false;
        int32_t previous_original=-1,previous_compact=-1;
        for(size_t entry=0;entry<count;++entry) {
            const auto slot=input.original_route_slots_host[entry],compact=input.compact_route_slots_host[entry];
            if(slot<=previous_original || static_cast<size_t>(slot)>=ticket.routeCapacity() ||
               compact<=previous_compact)return false;
            previous_original=slot;previous_compact=compact;
        }
        // Ticket metadata and payload are all outputs. Validate their complete
        // roots against each other and the original borrowed sources/scratch
        // before the fused kernel writes either raw or weighted FP32 output.
        const auto overlaps=[](const void* a,size_t an,const void* b,size_t bn) {
            if(!an || !bn)return false;
            const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
            return !a || !b || an>std::numeric_limits<uintptr_t>::max()-x ||
                bn>std::numeric_limits<uintptr_t>::max()-y || (x<y+bn && y<x+an);
        };
        const std::array<std::pair<const void*,size_t>,3> outputs{{
            {ticket.contributionRowsHost(),ticket.routeCapacity()*width*sizeof(float)},
            {ticket.originalRouteSlotsHost(),ticket.routeCapacity()*sizeof(int32_t)},
            {ticket.compactRouteSlotsHost(),ticket.routeCapacity()*sizeof(int32_t)}}};
        const std::array<std::pair<const void*,size_t>,10> inputs{{
            {original.records.data(),original.records.size_bytes()},
            {original.source_ranges.data(),original.source_ranges.size_bytes()},
            {original.selected_expert_ids.data(),original.selected_expert_ids.size_bytes()},
            {original.participant_route_maps.data(),original.participant_route_maps.size_bytes()},
            {original.required_route_weights.data(),original.required_route_weights.size_bytes()},
            {original.combined_route_rows.data(),original.combined_route_rows.size_bytes()},
            {input.original_route_slots_host,count*sizeof(int32_t)},
            {input.compact_route_slots_host,count*sizeof(int32_t)},
            {input.expert_ids_host,count*sizeof(int32_t)},
            {input.route_weights_host,count*sizeof(float)}}};
        for(size_t i=0;i<outputs.size();++i) {
            for(const auto &in:inputs)if(overlaps(outputs[i].first,outputs[i].second,in.first,in.second))return false;
            for(size_t j=0;j<i;++j)if(overlaps(outputs[i].first,outputs[i].second,outputs[j].first,outputs[j].second))return false;
        }
        if(ticket.prefillFixedPointEnabled() &&
           input.key.histogram_source == ExpertHistogramSource::PrefillChunk)
        {
            if(original.rows < 0 || original.original_expert_count <= 0 ||
               original.source_ranges.size() < 2u ||
               original.source_ranges.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
                return false;
            const size_t rows = static_cast<size_t>(original.rows);
            const size_t top_k = static_cast<size_t>(original.top_k);
            if(rows > maximum / top_k || rows * top_k > maximum / width ||
               rows * top_k * width > maximum / sizeof(float))
                return false;
            const size_t slots = rows * top_k;
            const size_t rec_width = width + 1u;
            const size_t population = original.source_ranges.size();
            if(original.records.size() % rec_width != 0u ||
               !validRootedFloatRecordRanges(original.source_ranges, original.records.size() / rec_width) ||
               !original.route_indices.empty() || !original.route_weights.empty() ||
               count > slots || slots > maximum / population ||
               original.participant_route_maps.size() < slots * population ||
               original.required_route_weights.size() < slots ||
               original.combined_route_rows.size() < slots * width ||
               original.selected_expert_ids.empty())
                return false;
            int last_expert = -1;
            for(const int expert : original.selected_expert_ids)
            {
                if(expert <= last_expert || expert >= original.original_expert_count)
                    return false;
                last_expert = expert;
            }
            // Validate scratch/input aliasing before writing participant_route_maps.
            const std::array<std::pair<const void*, size_t>, 6> shard_inputs{{
                {original.records.data(), original.records.size_bytes()},
                {original.source_ranges.data(), original.source_ranges.size_bytes()},
                {original.selected_expert_ids.data(), original.selected_expert_ids.size_bytes()},
                {sparse.original_slots.data(), sparse.original_slots.size_bytes()},
                {sparse.expert_ids.data(), sparse.expert_ids.size_bytes()},
                {sparse.weights.data(), sparse.weights.size_bytes()}}};
            const std::array<std::pair<const void*, size_t>, 2> shard_scratch{{
                {original.participant_route_maps.data(), slots * population * sizeof(int32_t)},
                {original.required_route_weights.data(), slots * sizeof(float)}}};
            for(size_t i = 0u; i < shard_scratch.size(); ++i)
            {
                if(shard_scratch[i].second && !shard_scratch[i].first)
                    return false;
                for(const auto &in : shard_inputs)
                    if(overlaps(shard_scratch[i].first, shard_scratch[i].second, in.first, in.second))
                        return false;
                for(size_t j = 0u; j < i; ++j)
                    if(overlaps(shard_scratch[i].first, shard_scratch[i].second,
                                shard_scratch[j].first, shard_scratch[j].second))
                        return false;
            }
            constexpr int kFastExpertMaskCap = 1024;
            std::array<uint8_t, kFastExpertMaskCap> selected_mask{};
            const bool use_fast_mask = (original.original_expert_count <= kFastExpertMaskCap);
            if(use_fast_mask)
            {
                for(const int expert : original.selected_expert_ids)
                    selected_mask[static_cast<size_t>(expert)] = 1u;
            }
            for(size_t entry = 0u; entry < count; ++entry)
            {
                const auto slot = sparse.original_slots[entry];
                const auto expert = sparse.expert_ids[entry];
                const bool in_selected = use_fast_mask
                    ? (expert >= 0 && expert < original.original_expert_count &&
                       selected_mask[static_cast<size_t>(expert)] != 0u)
                    : std::binary_search(original.selected_expert_ids.begin(),
                                         original.selected_expert_ids.end(), expert);
                if(static_cast<size_t>(slot) >= slots || expert < 0 ||
                   expert >= original.original_expert_count ||
                   !std::isfinite(sparse.weights[entry]) || sparse.weights[entry] == 0.0f ||
                   !in_selected)
                    return false;
            }
            std::fill_n(original.participant_route_maps.data(), slots * population, int32_t{-1});
            std::fill_n(original.required_route_weights.data(), slots, 0.0f);
            for(const auto slot : sparse.original_slots)
                original.required_route_weights[static_cast<size_t>(slot)] = 1.0f;
            for(size_t p = 0u; p < population; ++p)
            {
                const auto range = original.source_ranges[p];
                if(range.record_count > slots ||
                   range.record_count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
                    return false;
                auto map = original.participant_route_maps.subspan(p * slots, slots);
                const auto recs = original.records.subspan(
                    range.first_record * rec_width, range.record_count * rec_width);
                for(size_t rec = 0u; rec < range.record_count; ++rec)
                {
                    if(rec + 8u < range.record_count)
                        __builtin_prefetch(recs.data() + (rec + 8u) * rec_width + original.columns, 0, 0);
                    const auto slot = canonical_moe_route_record::readFlatRouteSlot(
                        recs.data() + rec * rec_width, original.columns);
                    if(slot >= slots || original.required_route_weights[slot] == 0.0f || map[slot] != -1)
                        return false;
                    map[slot] = static_cast<int32_t>(rec);
                }
                for(size_t slot = 0u; slot < slots; ++slot)
                    if((map[slot] >= 0) != (original.required_route_weights[slot] != 0.0f))
                        return false;
            }
            if(count == 0u)
                return publication.publishFixedPointPrefill(0u);

            const ISALevel isa = activeISALevel();
            const bool check_finite = debugEnv().validation.fail_on_nan;
            std::atomic<bool> any_nonfinite{false};
            size_t next_entry = 0u;
            size_t dest_row_base = 0u;
            while(next_entry < count)
            {
                std::array<size_t, kCPUPrefillFixedStripeTokens + 1u> run_starts{};
                size_t num_runs = 0u;
                while(next_entry < count && num_runs < kCPUPrefillFixedStripeTokens)
                {
                    run_starts[num_runs++] = next_entry;
                    const int32_t tok = input.original_route_slots_host[next_entry] / input.top_k;
                    ++next_entry;
                    while(next_entry < count &&
                          input.original_route_slots_host[next_entry] / input.top_k == tok)
                    {
                        ++next_entry;
                    }
                }
                run_starts[num_runs] = next_entry;

                const auto process_run = [&](size_t r) {
                    const size_t begin = run_starts[r];
                    const size_t end = run_starts[r + 1u];
                    const size_t dest_row = dest_row_base + r;
                    float *const dst_slot = ticket.contributionRowsHost() + dest_row * width;
                    bool local_nonfinite = false;
                    bool is_wide = false;
                    constexpr size_t kInlinePopulation = 32u;
                    std::array<const float *, kInlinePopulation> inline_rows{};
                    auto accumulate_entry = [&](int32_t *acc_ptr, size_t e, bool first_route) {
                        const size_t slot = static_cast<size_t>(sparse.original_slots[e]);
                        const float weight = sparse.weights[e];
                        if(population <= kInlinePopulation)
                        {
                            for(size_t p = 0u; p < population; ++p)
                            {
                                const auto rec_idx = static_cast<size_t>(
                                    original.participant_route_maps[p * slots + slot]);
                                inline_rows[p] = original.records.data() +
                                    (original.source_ranges[p].first_record + rec_idx) * rec_width;
                            }
                            if(e + 1u < end)
                            {
                                const size_t next_slot = static_cast<size_t>(sparse.original_slots[e + 1u]);
                                for(size_t p = 0u; p < population; ++p)
                                {
                                    const auto nrec = static_cast<size_t>(
                                        original.participant_route_maps[p * slots + next_slot]);
                                    __builtin_prefetch(
                                        original.records.data() +
                                            (original.source_ranges[p].first_record + nrec) * rec_width,
                                        0, 3);
                                }
                            }
                            accumulateShardCombinedFixed32Row(
                                acc_ptr, inline_rows.data(), population, weight, width,
                                first_route, isa, check_finite, local_nonfinite);
                        }
                        else
                        {
                            // Arbitrary participant count beyond inline stack array: zero heap alloc.
                            for(size_t col = 0u; col < width; ++col)
                            {
                                float sum = 0.0f;
                                for(size_t p = 0u; p < population; ++p)
                                {
                                    const auto rec_idx = static_cast<size_t>(
                                        original.participant_route_maps[p * slots + slot]);
                                    const float *row_p = original.records.data() +
                                        (original.source_ranges[p].first_record + rec_idx) * rec_width;
                                    sum = (p == 0u) ? row_p[col] : (sum + row_p[col]);
                                }
                                const float weighted = sum * weight;
                                if(check_finite && !std::isfinite(weighted))
                                    local_nonfinite = true;
                                const int32_t q = quantizePrefillFixed32Scalar(weighted);
                                acc_ptr[col] = first_route ? q : (acc_ptr[col] + q);
                            }
                        }
                    };
                    if(width <= kCPUPrefillFixedStackWidthMax)
                    {
                        alignas(64) std::array<int32_t, kCPUPrefillFixedStackWidthMax> acc_buf;
                        for(size_t e = begin; e < end; ++e)
                            accumulate_entry(acc_buf.data(), e, e == begin);
                        is_wide = packFixed32RowAdaptive(acc_buf.data(), dst_slot, width, isa);
                    }
                    else
                    {
                        auto *const acc_in_place = reinterpret_cast<int32_t *>(dst_slot);
                        for(size_t e = begin; e < end; ++e)
                            accumulate_entry(acc_in_place, e, e == begin);
                        is_wide = packFixed32RowAdaptive(acc_in_place, dst_slot, width, isa);
                    }
                    if(local_nonfinite)
                        any_nonfinite.store(true, std::memory_order_relaxed);
                    ticket.originalRouteSlotsHost()[begin] = input.original_route_slots_host[begin];
                    ticket.compactRouteSlotsHost()[begin] =
                        static_cast<int32_t>(dest_row) |
                        (is_wide ? kMoEOverlayCanonicalTicketCompactWideFlag : 0);
                    for(size_t e = begin + 1u; e < end; ++e)
                    {
                        ticket.originalRouteSlotsHost()[e] = input.original_route_slots_host[e];
                        ticket.compactRouteSlotsHost()[e] = kMoEOverlayCanonicalTicketZeroSlot;
                    }
                };

                constexpr size_t kParallelRuns = 8u;
                if(!omp_in_parallel() && num_runs >= kParallelRuns)
                {
                    ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
                    for(int64_t r = 0; r < static_cast<int64_t>(num_runs); ++r)
                        process_run(static_cast<size_t>(r));
                }
                else
                {
                    for(size_t r = 0u; r < num_runs; ++r)
                        process_run(r);
                }
                dest_row_base += num_runs;
            }
            if(any_nonfinite.load(std::memory_order_relaxed))
                return false;
            return publication.publishFixedPointPrefill(count);
        }
        auto args=original;
        const size_t payload_bytes = count * width * sizeof(float);
        args.preweighted_output=cpu::moe::CanonicalRoutePreweightedOutput{
            {ticket.contributionRowsHost(),ticket.routeCapacity()*width},sparse.original_slots,
            {input.compact_route_slots_host,count},sparse.weights,
            payload_bytes >= (2u * 1024u * 1024u)
                ? cpu::moe::PreweightedStoreLocality::CrossSocketStreaming
                : cpu::moe::PreweightedStoreLocality::SameSocketDDIO,
            /*skip_combined_store=*/true};
        if(!cpu::moe::combineCanonicalShardRouteRecords(args))return false;
        // Retain the existing diagnostic: NaN validation is outside normal
        // serving and must still reject before releasing an invalid ticket.
        if(debugEnv().validation.fail_on_nan)
            for(size_t entry=0;entry<count;++entry)for(size_t column=0;column<width;++column)
                if(!std::isfinite(ticket.contributionRowsHost()[static_cast<size_t>(input.compact_route_slots_host[entry])*width+column]))return false;
        for(size_t entry=0;entry<count;++entry) {
            ticket.originalRouteSlotsHost()[entry]=input.original_route_slots_host[entry];
            ticket.compactRouteSlotsHost()[entry]=input.compact_route_slots_host[entry];
        }
        return publication.publish(count);
    }

    bool combineAndPublishMoEOverlayPrefoldedShardTokenRows(
        MoEOverlayCanonicalRouteReturnTicketStorage& ticket,
        MoEOverlayCanonicalRouteReturnTicketStorage::Publication& publication,
        const MoEOverlaySparseRows& input,
        std::span<const float> gathered_records,
        std::span<const RootedFloatRecordRange> source_ranges,
        std::span<const size_t> run_starts) noexcept
    {
        if (!publication.authorizes(ticket, input.residency_epoch) ||
            !ticket.prefillFixedPointEnabled() ||
            input.key.histogram_source != ExpertHistogramSource::PrefillChunk ||
            input.key.layer_idx != ticket.layerIndex() ||
            input.d_model != ticket.dModel() ||
            input.d_model <= 0 || input.top_k <= 0 ||
            input.live_row_count > input.row_capacity ||
            input.live_entry_count > input.entry_capacity ||
            input.live_entry_count > ticket.routeCapacity() ||
            !ticket.originalRouteSlotsHost() ||
            !ticket.compactRouteSlotsHost() ||
            !ticket.contributionRowsHost() ||
            source_ranges.size() < 2u ||
            run_starts.size() < 2u)
        {
            return false;
        }
        const size_t count = input.live_entry_count;
        const size_t num_runs = run_starts.size() - 1u;
        const size_t width = static_cast<size_t>(input.d_model);
        const size_t rec_width = width + 1u;
        const size_t population = source_ranges.size();
        if (count == 0u || run_starts.front() != 0u || run_starts.back() != count ||
            num_runs > ticket.routeCapacity() ||
            !input.original_route_slots_host ||
            gathered_records.size() % rec_width != 0u)
        {
            return false;
        }
        const size_t total_records = gathered_records.size() / rec_width;
        if (!validRootedFloatRecordRanges(source_ranges, total_records))
            return false;
        for (size_t p = 0u; p < population; ++p)
        {
            if (source_ranges[p].record_count != num_runs)
                return false;
        }

        const ISALevel isa = activeISALevel();
        const bool check_finite = debugEnv().validation.fail_on_nan;
        std::atomic<bool> any_error{false};

        const auto process_run = [&](size_t r) {
            const size_t begin = run_starts[r];
            const size_t end = run_starts[r + 1u];
            if (begin >= end || end > count)
            {
                any_error.store(true, std::memory_order_relaxed);
                return;
            }
            const int32_t expected_slot = input.original_route_slots_host[begin];
            constexpr size_t kInlinePop = 32u;
            std::array<const float *, kInlinePop> inline_rows{};
            for (size_t p = 0u; p < population; ++p)
            {
                const float *rec = gathered_records.data() +
                    (source_ranges[p].first_record + r) * rec_width;
                const uint32_t got_slot = canonical_moe_route_record::readFlatRouteSlot(rec, input.d_model);
                if (expected_slot < 0 || got_slot != static_cast<uint32_t>(expected_slot))
                {
                    any_error.store(true, std::memory_order_relaxed);
                    return;
                }
                if (p < kInlinePop)
                    inline_rows[p] = rec;
            }

            float *const dst_slot = ticket.contributionRowsHost() + r * width;
            bool local_nonfinite = false;
            bool is_wide = false;

            auto sum_and_quantize = [&](int32_t *acc_ptr) {
                size_t c = 0u;
                if (population <= kInlinePop)
                {
#if defined(__AVX512F__)
                    if (isa == ISALevel::AVX512 && !check_finite)
                    {
                        const __m512 v_scale = _mm512_set1_ps(kCPUPrefillFixedPointScale);
                        const __m512 v_pos = _mm512_set1_ps(kCPUPrefillFixedPointClamp);
                        const __m512 v_neg = _mm512_set1_ps(-kCPUPrefillFixedPointClamp);
                        for (; c + 16u <= width; c += 16u)
                        {
                            __m512 sum = _mm512_loadu_ps(inline_rows[0] + c);
                            for (size_t p = 1u; p < population; ++p)
                                sum = _mm512_add_ps(sum, _mm512_loadu_ps(inline_rows[p] + c));
                            const __m512 cl = _mm512_max_ps(v_neg, _mm512_min_ps(v_pos, sum));
                            const __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(cl, v_scale));
                            _mm512_storeu_si512(reinterpret_cast<__m512i *>(acc_ptr + c), q);
                        }
                    }
#endif
#if defined(__AVX2__)
                    if ((isa == ISALevel::AVX2 || isa == ISALevel::AVX512) && !check_finite)
                    {
                        const __m256 v_scale = _mm256_set1_ps(kCPUPrefillFixedPointScale);
                        const __m256 v_pos = _mm256_set1_ps(kCPUPrefillFixedPointClamp);
                        const __m256 v_neg = _mm256_set1_ps(-kCPUPrefillFixedPointClamp);
                        for (; c + 8u <= width; c += 8u)
                        {
                            __m256 sum = _mm256_loadu_ps(inline_rows[0] + c);
                            for (size_t p = 1u; p < population; ++p)
                                sum = _mm256_add_ps(sum, _mm256_loadu_ps(inline_rows[p] + c));
                            const __m256 cl = _mm256_max_ps(v_neg, _mm256_min_ps(v_pos, sum));
                            const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(cl, v_scale));
                            _mm256_storeu_si256(reinterpret_cast<__m256i *>(acc_ptr + c), q);
                        }
                    }
#endif
                    for (; c < width; ++c)
                    {
                        float sum = inline_rows[0][c];
                        for (size_t p = 1u; p < population; ++p)
                            sum += inline_rows[p][c];
                        if (check_finite && !std::isfinite(sum))
                            local_nonfinite = true;
                        acc_ptr[c] = quantizePrefillFixed32Scalar(sum);
                    }
                }
                else
                {
                    for (; c < width; ++c)
                    {
                        float sum = 0.0f;
                        for (size_t p = 0u; p < population; ++p)
                        {
                            const float *row_p = gathered_records.data() +
                                (source_ranges[p].first_record + r) * rec_width;
                            sum = (p == 0u) ? row_p[c] : (sum + row_p[c]);
                        }
                        if (check_finite && !std::isfinite(sum))
                            local_nonfinite = true;
                        acc_ptr[c] = quantizePrefillFixed32Scalar(sum);
                    }
                }
            };

            if (width <= kCPUPrefillFixedStackWidthMax)
            {
                alignas(64) std::array<int32_t, kCPUPrefillFixedStackWidthMax> acc_buf;
                sum_and_quantize(acc_buf.data());
                is_wide = packFixed32RowAdaptive(acc_buf.data(), dst_slot, width, isa);
            }
            else
            {
                auto *const acc_in_place = reinterpret_cast<int32_t *>(dst_slot);
                sum_and_quantize(acc_in_place);
                is_wide = packFixed32RowAdaptive(acc_in_place, dst_slot, width, isa);
            }
            if (local_nonfinite)
                any_error.store(true, std::memory_order_relaxed);
            ticket.originalRouteSlotsHost()[begin] = expected_slot;
            ticket.compactRouteSlotsHost()[begin] =
                static_cast<int32_t>(r) |
                (is_wide ? kMoEOverlayCanonicalTicketCompactWideFlag : 0);
            for (size_t e = begin + 1u; e < end; ++e)
            {
                ticket.originalRouteSlotsHost()[e] = input.original_route_slots_host[e];
                ticket.compactRouteSlotsHost()[e] = kMoEOverlayCanonicalTicketZeroSlot;
            }
        };

        constexpr size_t kParallelRuns = 8u;
        if (!omp_in_parallel() && num_runs >= kParallelRuns)
        {
            ::llaminar::v2::noteOpenMPTeamFork();
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < static_cast<int64_t>(num_runs); ++r)
                process_run(static_cast<size_t>(r));
        }
        else
        {
            for (size_t r = 0u; r < num_runs; ++r)
                process_run(r);
        }

        if (any_error.load(std::memory_order_relaxed))
            return false;
        return publication.publishFixedPointPrefill(count);
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::payloadReadyFor(
        uint64_t residency_epoch) const noexcept
    {
        return residency_epoch != 0u && payloadReady() &&
               control_host_->residency_epoch == residency_epoch;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::
        publicationSucceededFor(uint64_t residency_epoch) const noexcept
    {
        if (residency_epoch == 0u || !hasValidBoundIdentity() ||
            producer_lifecycle_ != ProducerLifecycle::Quiescent)
        {
            return false;
        }

        const std::uint64_t published =
            std::atomic_ref<std::uint64_t>(control_host_->published_sequence)
                .load(std::memory_order_acquire);
        const std::uint64_t consumed =
            std::atomic_ref<std::uint64_t>(control_host_->consumed_sequence)
                .load(std::memory_order_acquire);
        /*
         * The GPU may advance consumed_sequence immediately after the CPU's
         * release publication. Both the one-pending state and the exact
         * acknowledged state certify producer success; an initial, malformed,
         * armed, or aborted record does not.
         */
        return published != 0u && published >= consumed &&
               published - consumed <= 1u &&
               moeOverlayCanonicalRouteTicketStatusSucceeded(
                   static_cast<MoEOverlayCanonicalRouteTicketStatus>(
                       control_host_->publication_status)) &&
               control_host_->residency_epoch == residency_epoch &&
               (metadataOnly() ? control_host_->live_entry_count == 0u :
                    control_host_->live_entry_count <= route_capacity_);
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::isWorkspaceDeclaration() const noexcept
    {
        return construction_intent_ == ForwardGraphSubmissionIntent::WorkspaceDeclaration;
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::hasValidConstructionIdentity() const noexcept
    {
        return isWorkspaceDeclaration()
            ? !metadata_region_ && !control_host_ &&
                (metadataOnly() ? !contribution_region_ :
                    contribution_region_ && contribution_region_->isBound() &&
                    contribution_region_->hasDevice(continuation_device_)) &&
                continuation_device_.is_gpu() && layer_idx_ >= 0 && route_capacity_ > 0u &&
                d_model_ > 0 && workspace_generation_ > 0u
            : hasValidBoundIdentity();
    }

    bool MoEOverlayCanonicalRouteReturnTicketStorage::hasValidBoundIdentity()
        const noexcept
    {
        return metadata_region_ && metadata_region_->isBound() &&
               metadata_region_->hasDevice(continuation_device_) &&
               (metadataOnly() ? !contribution_region_ && !original_route_slots_host_ && !compact_route_slots_host_ :
                   contribution_region_ && contribution_region_->isBound() &&
                   contribution_region_->hasDevice(continuation_device_) &&
                   original_route_slots_host_ && compact_route_slots_host_) &&
               control_host_ && control_host_->valid() &&
               control_host_->workspace_generation == workspace_generation_ &&
               control_host_->layer_idx == layer_idx_ &&
               control_host_->route_capacity ==
                   static_cast<int32_t>(route_capacity_) &&
               control_host_->d_model == d_model_ &&
               continuation_device_.is_gpu();
    }

    int32_t *MoEOverlayCanonicalRouteReturnTicketStorage::
        originalRouteSlotsHost() const noexcept
    {
        return original_route_slots_host_;
    }

    int32_t *MoEOverlayCanonicalRouteReturnTicketStorage::
        compactRouteSlotsHost() const noexcept
    {
        return compact_route_slots_host_;
    }

    float *MoEOverlayCanonicalRouteReturnTicketStorage::
        contributionRowsHost() const noexcept
    {
        try
        {
            return contribution_region_
                       ? static_cast<float *>(
                             contribution_region_->mutableHostData())
                       : nullptr;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    MoEOverlayCanonicalRouteTicketControl *
    MoEOverlayCanonicalRouteReturnTicketStorage::controlDeviceAlias()
        const noexcept
    {
        try
        {
            return metadata_region_
                       ? static_cast<MoEOverlayCanonicalRouteTicketControl *>(
                             metadata_region_->deviceAlias(
                                 continuation_device_))
                       : nullptr;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    const int32_t *MoEOverlayCanonicalRouteReturnTicketStorage::
        originalRouteSlotsDeviceAlias() const noexcept
    {
        try
        {
            return metadata_region_
                       ? static_cast<const int32_t *>(
                             metadata_region_->deviceAlias(
                                 continuation_device_,
                                 original_route_slots_offset_))
                       : nullptr;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    const int32_t *MoEOverlayCanonicalRouteReturnTicketStorage::
        compactRouteSlotsDeviceAlias() const noexcept
    {
        try
        {
            return metadata_region_
                       ? static_cast<const int32_t *>(
                             metadata_region_->deviceAlias(
                                 continuation_device_,
                                 compact_route_slots_offset_))
                       : nullptr;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    const float *MoEOverlayCanonicalRouteReturnTicketStorage::
        contributionRowsDeviceAlias() const noexcept
    {
        try
        {
            return contribution_region_
                       ? static_cast<const float *>(
                             contribution_region_->deviceAlias(
                                 continuation_device_))
                       : nullptr;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    namespace
    {
        constexpr uint32_t kPacketMagic = 0x32454f4dU; // "MOE2"
        /* Version 6 authenticates return arithmetic as well as route identities. */
        constexpr uint32_t kPacketVersion = 6;
        constexpr uint8_t kPacketKindDispatch = 1;
        constexpr uint8_t kPacketKindReturn = 2;

        template <typename T>
        void appendPod(std::vector<uint8_t> &buffer, const T &value)
        {
            const auto *ptr = reinterpret_cast<const uint8_t *>(&value);
            buffer.insert(buffer.end(), ptr, ptr + sizeof(T));
        }

        template <typename T>
        bool readPod(const uint8_t *data,
                     size_t size,
                     size_t *offset,
                     T *out)
        {
            if (!data || !offset || !out || *offset + sizeof(T) > size)
                return false;
            std::memcpy(out, data + *offset, sizeof(T));
            *offset += sizeof(T);
            return true;
        }

        std::string keyToStableString(const MoEOverlayCollectiveKey &key)
        {
            std::ostringstream ss;
            ss << static_cast<int>(key.key_namespace) << ':'
               << static_cast<int>(key.histogram_source) << ':'
               << key.generation_id << ':'
               << key.step_id << ':'
               << key.mtp_depth << ':'
               << key.layer_idx << ':'
               << key.tier_idx << ':'
               << key.domain_id << ':'
               << key.participant_id << ':'
               << static_cast<int>(key.direction) << ':'
               << key.sequence;
            return ss.str();
        }

        uint64_t makeCollectiveSequence(MoEOverlayCollectiveNamespace key_namespace,
                                        int mtp_depth,
                                        int layer_idx,
                                        int tier_idx,
                                        int participant_id,
                                        MoEOverlayCollectiveDirection direction)
        {
            const uint64_t namespace_offset =
                key_namespace == MoEOverlayCollectiveNamespace::MTP ? (1ull << 56) : 0ull;
            const uint64_t depth_component =
                key_namespace == MoEOverlayCollectiveNamespace::MTP
                    ? static_cast<uint64_t>(std::max(mtp_depth, 0)) * (1ull << 40)
                    : 0ull;
            const uint64_t direction_offset =
                direction == MoEOverlayCollectiveDirection::Dispatch ? 0ull : 2048ull;
            return namespace_offset +
                   depth_component +
                   static_cast<uint64_t>(std::max(layer_idx, 0)) * 8192ull +
                   direction_offset +
                   static_cast<uint64_t>(std::max(tier_idx, 0)) * 128ull +
                   static_cast<uint64_t>(std::max(participant_id, 0));
        }

        bool validateSparseRows(const MoEOverlaySparseRows &rows,
                                std::string *error)
        {
            if (rows.d_model <= 0 || rows.top_k <= 0)
            {
                if (error)
                    *error = "invalid sparse payload dimensions";
                return false;
            }
            if (!rows.row_ids_host || !rows.entry_offsets_host ||
                !rows.expert_ids_host || !rows.route_weights_host ||
                !rows.original_route_slots_host ||
                !rows.compact_route_slots_host || !rows.hidden_rows_fp32)
            {
                if (error)
                    *error = "sparse payload is missing host buffers";
                return false;
            }
            if (rows.live_row_count > rows.row_capacity || rows.live_entry_count > rows.entry_capacity)
            {
                if (error)
                    *error = "sparse payload live counts exceed capacity";
                return false;
            }
            if ((rows.live_row_count != 0 || rows.live_entry_count != 0) &&
                rows.residency_epoch == 0)
            {
                if (error)
                    *error = "non-empty sparse payload is missing a residency epoch";
                return false;
            }
            return true;
        }

        bool validateReturnRows(const MoEOverlayReturnRows &rows,
                                std::string *error)
        {
            if (rows.d_model <= 0 || !isValidMoEOverlayReturnLayout(rows.layout))
            {
                if (error)
                    *error = "invalid return payload dimensions";
                return false;
            }
            if (!rows.row_ids_host || !rows.output_rows_fp32)
            {
                if (error)
                    *error = "return payload is missing host buffers";
                return false;
            }
            if (rows.live_row_count > rows.row_capacity)
            {
                if (error)
                    *error = "return payload live row count exceeds capacity";
                return false;
            }
            if (rows.live_row_count != 0 && rows.residency_epoch == 0)
            {
                if (error)
                    *error = "non-empty return payload is missing a residency epoch";
                return false;
            }
            return true;
        }

        bool ensureSparseInboundCapacity(MoEOverlaySparseRows *inbound,
                                         size_t required_rows,
                                         size_t required_entries,
                                         std::string *error)
        {
            if (!inbound)
            {
                if (error)
                    *error = "null inbound sparse payload";
                return false;
            }

            if (required_rows > inbound->row_capacity || required_entries > inbound->entry_capacity)
            {
                if (error)
                    *error = "inbound sparse payload capacity exceeded";
                return false;
            }
            return true;
        }

        bool ensureReturnInboundCapacity(MoEOverlayReturnRows *inbound,
                                         size_t required_rows,
                                         std::string *error)
        {
            if (!inbound)
            {
                if (error)
                    *error = "null inbound return payload";
                return false;
            }
            if (required_rows > inbound->row_capacity)
            {
                if (error)
                    *error = "inbound return payload capacity exceeded";
                return false;
            }
            return true;
        }

        struct DispatchPayloadCopy
        {
            MoEOverlayCollectiveKey key;
            uint64_t residency_epoch = 0;
            int32_t source_participant = -1;
            int32_t target_participant = -1;
            int32_t d_model = 0;
            int32_t top_k = 0;
            std::vector<int32_t> row_ids;
            std::vector<int32_t> entry_offsets;
            std::vector<int32_t> expert_ids;
            std::vector<float> route_weights;
            std::vector<int32_t> original_route_slots;
            std::vector<int32_t> compact_route_slots;
            std::vector<float> hidden_rows;
        };

        struct ReturnPayloadCopy
        {
            MoEOverlayCollectiveKey key;
            uint64_t residency_epoch = 0;
            int32_t source_participant = -1;
            int32_t target_participant = -1;
            int32_t d_model = 0;
            MoEOverlayReturnLayout layout = MoEOverlayReturnLayout::ParticipantTokenPartials;
            std::vector<int32_t> row_ids;
            std::vector<float> output_rows;
        };

        DispatchPayloadCopy copyDispatchPayload(const MoEOverlaySparseRows &rows)
        {
            DispatchPayloadCopy copy;
            copy.key = rows.key;
            copy.residency_epoch = rows.residency_epoch;
            copy.source_participant = rows.source_participant;
            copy.target_participant = rows.target_participant;
            copy.d_model = rows.d_model;
            copy.top_k = rows.top_k;
            copy.row_ids.assign(rows.row_ids_host, rows.row_ids_host + rows.live_row_count);
            copy.entry_offsets.assign(rows.entry_offsets_host,
                                      rows.entry_offsets_host + rows.live_row_count + 1);
            copy.expert_ids.assign(rows.expert_ids_host,
                                   rows.expert_ids_host + rows.live_entry_count);
            copy.route_weights.assign(rows.route_weights_host,
                                      rows.route_weights_host + rows.live_entry_count);
            copy.original_route_slots.assign(
                rows.original_route_slots_host,
                rows.original_route_slots_host + rows.live_entry_count);
            copy.compact_route_slots.assign(
                rows.compact_route_slots_host,
                rows.compact_route_slots_host + rows.live_entry_count);
            copy.hidden_rows.resize(
                rows.live_row_count * static_cast<size_t>(rows.d_model));
            for (size_t compact_row = 0u;
                 compact_row < rows.live_row_count;
                 ++compact_row)
            {
                const float *const source =
                    rows.hiddenRowForCompactIndex(compact_row);
                if (!source)
                {
                    throw std::invalid_argument(
                        "sparse dispatch payload has an invalid hidden-row address contract");
                }
                std::copy_n(
                    source,
                    static_cast<size_t>(rows.d_model),
                    copy.hidden_rows.data() +
                        compact_row * static_cast<size_t>(rows.d_model));
            }
            return copy;
        }

        ReturnPayloadCopy copyReturnPayload(const MoEOverlayReturnRows &rows)
        {
            ReturnPayloadCopy copy;
            copy.key = rows.key;
            copy.residency_epoch = rows.residency_epoch;
            copy.source_participant = rows.source_participant;
            copy.target_participant = rows.target_participant;
            copy.d_model = rows.d_model;
            copy.layout = rows.layout;
            copy.row_ids.assign(rows.row_ids_host, rows.row_ids_host + rows.live_row_count);
            copy.output_rows.assign(rows.output_rows_fp32,
                                    rows.output_rows_fp32 + rows.live_row_count * static_cast<size_t>(rows.d_model));
            return copy;
        }

        bool appendDispatchInbound(const DispatchPayloadCopy &payload,
                                   MoEOverlaySparseRows *inbound,
                                   std::string *error)
        {
            const size_t rows = payload.row_ids.size();
            const size_t entries = payload.expert_ids.size();
            const size_t total_rows = inbound->live_row_count + rows;
            const size_t total_entries = inbound->live_entry_count + entries;
            if (!ensureSparseInboundCapacity(inbound, total_rows, total_entries, error))
                return false;

            if (inbound->d_model != payload.d_model || inbound->top_k != payload.top_k)
            {
                if (error)
                    *error = "inbound sparse payload dimension mismatch";
                return false;
            }

            /*
             * Several sources may contribute to one participant packet. They
             * must all have routed against the same immutable residency
             * snapshot; combining epochs would make the selected prepared
             * expert bank ambiguous.
             */
            if (payload.residency_epoch != 0)
            {
                if (inbound->residency_epoch != 0 &&
                    inbound->residency_epoch != payload.residency_epoch)
                {
                    if (error)
                        *error = "inbound sparse payload mixes residency epochs";
                    return false;
                }
                inbound->residency_epoch = payload.residency_epoch;
            }

            std::copy(payload.row_ids.begin(),
                      payload.row_ids.end(),
                      inbound->row_ids_host + inbound->live_row_count);
            std::copy(payload.expert_ids.begin(),
                      payload.expert_ids.end(),
                      inbound->expert_ids_host + inbound->live_entry_count);
            std::copy(payload.route_weights.begin(),
                      payload.route_weights.end(),
                      inbound->route_weights_host + inbound->live_entry_count);
            std::copy(payload.original_route_slots.begin(),
                      payload.original_route_slots.end(),
                      inbound->original_route_slots_host + inbound->live_entry_count);
            std::copy(payload.compact_route_slots.begin(),
                      payload.compact_route_slots.end(),
                      inbound->compact_route_slots_host + inbound->live_entry_count);

            const size_t d_model = static_cast<size_t>(inbound->d_model);
            std::copy(payload.hidden_rows.begin(),
                      payload.hidden_rows.end(),
                      inbound->hidden_rows_fp32 + inbound->live_row_count * d_model);

            if (rows == 0)
            {
                if (inbound->live_row_count == 0)
                    inbound->entry_offsets_host[0] = 0;
                return true;
            }

            if (inbound->live_row_count == 0)
                inbound->entry_offsets_host[0] = 0;

            for (size_t row = 0; row < rows; ++row)
            {
                inbound->entry_offsets_host[inbound->live_row_count + row] =
                    static_cast<int32_t>(inbound->live_entry_count + static_cast<size_t>(payload.entry_offsets[row]));
            }
            inbound->entry_offsets_host[inbound->live_row_count + rows] =
                static_cast<int32_t>(inbound->live_entry_count + static_cast<size_t>(payload.entry_offsets[rows]));

            inbound->live_row_count = total_rows;
            inbound->live_entry_count = total_entries;
            return true;
        }

        bool appendReturnInbound(const ReturnPayloadCopy &payload,
                                 MoEOverlayReturnRows *inbound,
                                 std::string *error)
        {
            const size_t rows = payload.row_ids.size();
            const size_t total_rows = inbound->live_row_count + rows;
            if (!ensureReturnInboundCapacity(inbound, total_rows, error))
                return false;

            if (inbound->d_model != payload.d_model ||
                !isValidMoEOverlayReturnLayout(payload.layout) ||
                (inbound->live_row_count != 0 && inbound->layout != payload.layout))
            {
                if (error)
                    *error = "inbound return payload dimension mismatch";
                return false;
            }

            if (payload.residency_epoch != 0)
            {
                if (inbound->residency_epoch != 0 &&
                    inbound->residency_epoch != payload.residency_epoch)
                {
                    if (error)
                        *error = "inbound return payload mixes residency epochs";
                    return false;
                }
                inbound->residency_epoch = payload.residency_epoch;
            }

            inbound->layout = payload.layout;
            const size_t d_model = static_cast<size_t>(inbound->d_model);
            std::copy(payload.row_ids.begin(),
                      payload.row_ids.end(),
                      inbound->row_ids_host + inbound->live_row_count);
            std::copy(payload.output_rows.begin(),
                      payload.output_rows.end(),
                      inbound->output_rows_fp32 + inbound->live_row_count * d_model);

            inbound->live_row_count = total_rows;
            return true;
        }

        std::vector<uint8_t> serializeDispatchPacket(const DispatchPayloadCopy &payload)
        {
            std::vector<uint8_t> bytes;
            bytes.reserve(128 +
                          payload.row_ids.size() * sizeof(int32_t) +
                          payload.entry_offsets.size() * sizeof(int32_t) +
                          payload.expert_ids.size() * sizeof(int32_t) +
                          payload.route_weights.size() * sizeof(float) +
                          payload.original_route_slots.size() * sizeof(int32_t) +
                          payload.compact_route_slots.size() * sizeof(int32_t) +
                          payload.hidden_rows.size() * sizeof(float));

            appendPod(bytes, kPacketMagic);
            appendPod(bytes, kPacketVersion);
            appendPod(bytes, kPacketKindDispatch);
            appendPod(bytes, static_cast<uint8_t>(payload.key.key_namespace));
            appendPod(bytes, static_cast<uint8_t>(payload.key.histogram_source));
            appendPod(bytes, payload.key.generation_id);
            appendPod(bytes, payload.key.step_id);
            appendPod(bytes, payload.key.mtp_depth);
            appendPod(bytes, payload.key.layer_idx);
            appendPod(bytes, payload.key.tier_idx);
            appendPod(bytes, payload.key.domain_id);
            appendPod(bytes, payload.key.participant_id);
            appendPod(bytes, static_cast<uint8_t>(payload.key.direction));
            appendPod(bytes, payload.key.sequence);
            appendPod(bytes, payload.residency_epoch);
            appendPod(bytes, payload.source_participant);
            appendPod(bytes, payload.target_participant);
            appendPod(bytes, payload.d_model);
            appendPod(bytes, payload.top_k);

            const uint32_t row_count = static_cast<uint32_t>(payload.row_ids.size());
            const uint32_t entry_count = static_cast<uint32_t>(payload.expert_ids.size());
            appendPod(bytes, row_count);
            appendPod(bytes, entry_count);

            if (!payload.row_ids.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.row_ids.data()),
                             reinterpret_cast<const uint8_t *>(payload.row_ids.data() + payload.row_ids.size()));
            if (!payload.entry_offsets.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.entry_offsets.data()),
                             reinterpret_cast<const uint8_t *>(payload.entry_offsets.data() + payload.entry_offsets.size()));
            if (!payload.expert_ids.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.expert_ids.data()),
                             reinterpret_cast<const uint8_t *>(payload.expert_ids.data() + payload.expert_ids.size()));
            if (!payload.route_weights.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.route_weights.data()),
                             reinterpret_cast<const uint8_t *>(payload.route_weights.data() + payload.route_weights.size()));
            if (!payload.original_route_slots.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.original_route_slots.data()),
                             reinterpret_cast<const uint8_t *>(payload.original_route_slots.data() + payload.original_route_slots.size()));
            if (!payload.compact_route_slots.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.compact_route_slots.data()),
                             reinterpret_cast<const uint8_t *>(payload.compact_route_slots.data() + payload.compact_route_slots.size()));
            if (!payload.hidden_rows.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.hidden_rows.data()),
                             reinterpret_cast<const uint8_t *>(payload.hidden_rows.data() + payload.hidden_rows.size()));
            return bytes;
        }

        bool deserializeDispatchPacket(const uint8_t *data,
                                       size_t size,
                                       DispatchPayloadCopy *out,
                                       std::string *error)
        {
            if (!data || !out)
            {
                if (error)
                    *error = "invalid dispatch packet buffer";
                return false;
            }

            size_t offset = 0;
            uint32_t magic = 0;
            uint32_t version = 0;
            uint8_t kind = 0;
            if (!readPod(data, size, &offset, &magic) ||
                !readPod(data, size, &offset, &version) ||
                !readPod(data, size, &offset, &kind))
            {
                if (error)
                    *error = "dispatch packet header is truncated";
                return false;
            }
            if (magic != kPacketMagic || version != kPacketVersion || kind != kPacketKindDispatch)
            {
                if (error)
                    *error = "dispatch packet header is invalid";
                return false;
            }

            uint8_t key_namespace = 0;
            uint8_t histogram_source = 0;
            uint8_t direction = 0;
            uint32_t row_count = 0;
            uint32_t entry_count = 0;
            if (!readPod(data, size, &offset, &key_namespace) ||
                !readPod(data, size, &offset, &histogram_source) ||
                !readPod(data, size, &offset, &out->key.generation_id) ||
                !readPod(data, size, &offset, &out->key.step_id) ||
                !readPod(data, size, &offset, &out->key.mtp_depth) ||
                !readPod(data, size, &offset, &out->key.layer_idx) ||
                !readPod(data, size, &offset, &out->key.tier_idx) ||
                !readPod(data, size, &offset, &out->key.domain_id) ||
                !readPod(data, size, &offset, &out->key.participant_id) ||
                !readPod(data, size, &offset, &direction) ||
                !readPod(data, size, &offset, &out->key.sequence) ||
                !readPod(data, size, &offset, &out->residency_epoch) ||
                !readPod(data, size, &offset, &out->source_participant) ||
                !readPod(data, size, &offset, &out->target_participant) ||
                !readPod(data, size, &offset, &out->d_model) ||
                !readPod(data, size, &offset, &out->top_k) ||
                !readPod(data, size, &offset, &row_count) ||
                !readPod(data, size, &offset, &entry_count))
            {
                if (error)
                    *error = "dispatch packet metadata is truncated";
                return false;
            }

            out->key.key_namespace = static_cast<MoEOverlayCollectiveNamespace>(key_namespace);
            out->key.histogram_source =
                static_cast<ExpertHistogramSource>(histogram_source);
            out->key.direction = static_cast<MoEOverlayCollectiveDirection>(direction);
            if (out->key.direction != MoEOverlayCollectiveDirection::Dispatch)
            {
                if (error)
                    *error = "dispatch packet has wrong collective direction";
                return false;
            }
            if (!out->key.isValid())
            {
                if (error)
                    *error = "dispatch packet has invalid collective key";
                return false;
            }
            if ((row_count != 0u || entry_count != 0u) &&
                out->residency_epoch == 0)
            {
                if (error)
                    *error = "non-empty dispatch packet has no residency epoch";
                return false;
            }

            out->row_ids.resize(row_count);
            out->entry_offsets.resize(static_cast<size_t>(row_count) + 1u);
            out->expert_ids.resize(entry_count);
            out->route_weights.resize(entry_count);
            out->original_route_slots.resize(entry_count);
            out->compact_route_slots.resize(entry_count);
            out->hidden_rows.resize(static_cast<size_t>(row_count) * static_cast<size_t>(out->d_model));

            const auto copyInto = [&](void *dst, size_t bytes, const char *name) -> bool
            {
                if (offset + bytes > size)
                {
                    if (error)
                    {
                        std::ostringstream ss;
                        ss << "dispatch packet is truncated while reading " << name;
                        *error = ss.str();
                    }
                    return false;
                }
                std::memcpy(dst, data + offset, bytes);
                offset += bytes;
                return true;
            };

            if (!copyInto(out->row_ids.data(), out->row_ids.size() * sizeof(int32_t), "row ids") ||
                !copyInto(out->entry_offsets.data(), out->entry_offsets.size() * sizeof(int32_t), "entry offsets") ||
                !copyInto(out->expert_ids.data(), out->expert_ids.size() * sizeof(int32_t), "expert ids") ||
                !copyInto(out->route_weights.data(), out->route_weights.size() * sizeof(float), "route weights") ||
                !copyInto(out->original_route_slots.data(), out->original_route_slots.size() * sizeof(int32_t), "original route slots") ||
                !copyInto(out->compact_route_slots.data(), out->compact_route_slots.size() * sizeof(int32_t), "compact route slots") ||
                !copyInto(out->hidden_rows.data(), out->hidden_rows.size() * sizeof(float), "hidden rows"))
            {
                return false;
            }

            return true;
        }

        std::vector<uint8_t> serializeReturnPacket(const ReturnPayloadCopy &payload)
        {
            std::vector<uint8_t> bytes;
            bytes.reserve(96 +
                          payload.row_ids.size() * sizeof(int32_t) +
                          payload.output_rows.size() * sizeof(float));

            appendPod(bytes, kPacketMagic);
            appendPod(bytes, kPacketVersion);
            appendPod(bytes, kPacketKindReturn);
            appendPod(bytes, static_cast<uint8_t>(payload.key.key_namespace));
            appendPod(bytes, static_cast<uint8_t>(payload.key.histogram_source));
            appendPod(bytes, payload.key.generation_id);
            appendPod(bytes, payload.key.step_id);
            appendPod(bytes, payload.key.mtp_depth);
            appendPod(bytes, payload.key.layer_idx);
            appendPod(bytes, payload.key.tier_idx);
            appendPod(bytes, payload.key.domain_id);
            appendPod(bytes, payload.key.participant_id);
            appendPod(bytes, static_cast<uint8_t>(payload.key.direction));
            appendPod(bytes, payload.key.sequence);
            appendPod(bytes, payload.residency_epoch);
            appendPod(bytes, payload.source_participant);
            appendPod(bytes, payload.target_participant);
            appendPod(bytes, payload.d_model);
            appendPod(bytes, payload.layout);

            const uint32_t row_count = static_cast<uint32_t>(payload.row_ids.size());
            appendPod(bytes, row_count);

            if (!payload.row_ids.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.row_ids.data()),
                             reinterpret_cast<const uint8_t *>(payload.row_ids.data() + payload.row_ids.size()));
            if (!payload.output_rows.empty())
                bytes.insert(bytes.end(),
                             reinterpret_cast<const uint8_t *>(payload.output_rows.data()),
                             reinterpret_cast<const uint8_t *>(payload.output_rows.data() + payload.output_rows.size()));
            return bytes;
        }

        bool deserializeReturnPacket(const uint8_t *data,
                                     size_t size,
                                     ReturnPayloadCopy *out,
                                     std::string *error)
        {
            if (!data || !out)
            {
                if (error)
                    *error = "invalid return packet buffer";
                return false;
            }

            size_t offset = 0;
            uint32_t magic = 0;
            uint32_t version = 0;
            uint8_t kind = 0;
            if (!readPod(data, size, &offset, &magic) ||
                !readPod(data, size, &offset, &version) ||
                !readPod(data, size, &offset, &kind))
            {
                if (error)
                    *error = "return packet header is truncated";
                return false;
            }
            if (magic != kPacketMagic || version != kPacketVersion || kind != kPacketKindReturn)
            {
                if (error)
                    *error = "return packet header is invalid";
                return false;
            }

            uint8_t key_namespace = 0;
            uint8_t histogram_source = 0;
            uint8_t direction = 0;
            uint32_t row_count = 0;
            if (!readPod(data, size, &offset, &key_namespace) ||
                !readPod(data, size, &offset, &histogram_source) ||
                !readPod(data, size, &offset, &out->key.generation_id) ||
                !readPod(data, size, &offset, &out->key.step_id) ||
                !readPod(data, size, &offset, &out->key.mtp_depth) ||
                !readPod(data, size, &offset, &out->key.layer_idx) ||
                !readPod(data, size, &offset, &out->key.tier_idx) ||
                !readPod(data, size, &offset, &out->key.domain_id) ||
                !readPod(data, size, &offset, &out->key.participant_id) ||
                !readPod(data, size, &offset, &direction) ||
                !readPod(data, size, &offset, &out->key.sequence) ||
                !readPod(data, size, &offset, &out->residency_epoch) ||
                !readPod(data, size, &offset, &out->source_participant) ||
                !readPod(data, size, &offset, &out->target_participant) ||
                !readPod(data, size, &offset, &out->d_model) ||
                !readPod(data, size, &offset, &out->layout) ||
                !readPod(data, size, &offset, &row_count))
            {
                if (error)
                    *error = "return packet metadata is truncated";
                return false;
            }

            out->key.key_namespace = static_cast<MoEOverlayCollectiveNamespace>(key_namespace);
            out->key.histogram_source =
                static_cast<ExpertHistogramSource>(histogram_source);
            out->key.direction = static_cast<MoEOverlayCollectiveDirection>(direction);
            if (out->key.direction != MoEOverlayCollectiveDirection::ReturnReduce ||
                out->d_model <= 0 || !isValidMoEOverlayReturnLayout(out->layout))
            {
                if (error)
                    *error = "return packet has wrong collective direction";
                return false;
            }
            if (!out->key.isValid())
            {
                if (error)
                    *error = "return packet has invalid collective key";
                return false;
            }
            if (row_count != 0u && out->residency_epoch == 0)
            {
                if (error)
                    *error = "non-empty return packet has no residency epoch";
                return false;
            }

            out->row_ids.resize(row_count);
            out->output_rows.resize(static_cast<size_t>(row_count) * static_cast<size_t>(out->d_model));

            const auto copyInto = [&](void *dst, size_t bytes, const char *name) -> bool
            {
                if (offset + bytes > size)
                {
                    if (error)
                    {
                        std::ostringstream ss;
                        ss << "return packet is truncated while reading " << name;
                        *error = ss.str();
                    }
                    return false;
                }
                std::memcpy(dst, data + offset, bytes);
                offset += bytes;
                return true;
            };

            if (!copyInto(out->row_ids.data(), out->row_ids.size() * sizeof(int32_t), "row ids") ||
                !copyInto(out->output_rows.data(), out->output_rows.size() * sizeof(float), "output rows"))
            {
                return false;
            }

            return true;
        }

        std::vector<uint8_t> gatherAllPayloads(const IMPIContext &mpi_ctx,
                                               const std::vector<uint8_t> &send_payload,
                                               std::vector<int> *recv_counts,
                                               std::vector<int> *displs)
        {
            const int world_size = mpi_ctx.world_size();
            std::vector<int32_t> counts32(static_cast<size_t>(world_size), 0);
            int32_t send_count = static_cast<int32_t>(send_payload.size());
            mpi_ctx.allgather_bytes(&send_count, counts32.data(), sizeof(int32_t));

            recv_counts->assign(static_cast<size_t>(world_size), 0);
            displs->assign(static_cast<size_t>(world_size), 0);
            int total = 0;
            for (int rank = 0; rank < world_size; ++rank)
            {
                (*recv_counts)[static_cast<size_t>(rank)] = counts32[static_cast<size_t>(rank)];
                (*displs)[static_cast<size_t>(rank)] = total;
                total += counts32[static_cast<size_t>(rank)];
            }

            std::vector<uint8_t> gathered(static_cast<size_t>(std::max(0, total)), 0);
            mpi_ctx.allgatherv_bytes(send_payload.empty() ? nullptr : send_payload.data(),
                                     send_count,
                                     gathered.empty() ? nullptr : gathered.data(),
                                     recv_counts->data(),
                                     displs->data());
            return gathered;
        }

    } // namespace

    const char *toString(MoEOverlayCollectiveDirection direction)
    {
        switch (direction)
        {
        case MoEOverlayCollectiveDirection::Dispatch:
            return "Dispatch";
        case MoEOverlayCollectiveDirection::ReturnReduce:
            return "ReturnReduce";
        }
        return "Unknown";
    }

    const char *toString(MoEOverlayCollectiveNamespace key_namespace)
    {
        switch (key_namespace)
        {
        case MoEOverlayCollectiveNamespace::Main:
            return "Main";
        case MoEOverlayCollectiveNamespace::MTP:
            return "MTP";
        }
        return "Unknown";
    }

    bool MoEOverlayCollectiveKey::isValid() const
    {
        if (layer_idx < 0 || tier_idx < 0 || domain_id < 0)
            return false;

        switch (key_namespace)
        {
        case MoEOverlayCollectiveNamespace::Main:
            return mtp_depth < 0 &&
                   (histogram_source ==
                        ExpertHistogramSource::DecodeToken ||
                    histogram_source ==
                        ExpertHistogramSource::PrefillChunk);
        case MoEOverlayCollectiveNamespace::MTP:
            return mtp_depth >= 0 &&
                   histogram_source ==
                       ExpertHistogramSource::GroupedVerifier;
        }
        return false;
    }

    std::string MoEOverlayCollectiveKey::toString() const
    {
        return keyToStableString(*this);
    }

    bool operator==(const MoEOverlayCollectiveKey &lhs, const MoEOverlayCollectiveKey &rhs)
    {
        return lhs.generation_id == rhs.generation_id &&
               lhs.step_id == rhs.step_id &&
               lhs.key_namespace == rhs.key_namespace &&
               lhs.histogram_source == rhs.histogram_source &&
               lhs.mtp_depth == rhs.mtp_depth &&
               lhs.layer_idx == rhs.layer_idx &&
               lhs.tier_idx == rhs.tier_idx &&
               lhs.domain_id == rhs.domain_id &&
               lhs.participant_id == rhs.participant_id &&
               lhs.direction == rhs.direction &&
               lhs.sequence == rhs.sequence;
    }

    bool operator!=(const MoEOverlayCollectiveKey &lhs, const MoEOverlayCollectiveKey &rhs)
    {
        return !(lhs == rhs);
    }

    bool operator<(const MoEOverlayCollectiveKey &lhs, const MoEOverlayCollectiveKey &rhs)
    {
        return std::tie(lhs.generation_id,
                        lhs.step_id,
                        lhs.key_namespace,
                        lhs.histogram_source,
                        lhs.mtp_depth,
                        lhs.layer_idx,
                        lhs.tier_idx,
                        lhs.domain_id,
                        lhs.participant_id,
                        lhs.direction,
                        lhs.sequence) <
               std::tie(rhs.generation_id,
                        rhs.step_id,
                        rhs.key_namespace,
                        rhs.histogram_source,
                        rhs.mtp_depth,
                        rhs.layer_idx,
                        rhs.tier_idx,
                        rhs.domain_id,
                        rhs.participant_id,
                        rhs.direction,
                        rhs.sequence);
    }

    MoEOverlayCollectiveKey makeMoEOverlayCollectiveKey(
        uint64_t generation_id,
        uint64_t step_id,
        int layer_idx,
        int tier_idx,
        int domain_id,
        int participant_id,
        MoEOverlayCollectiveDirection direction)
    {
        MoEOverlayCollectiveKey key;
        key.generation_id = generation_id;
        key.step_id = step_id;
        key.key_namespace = MoEOverlayCollectiveNamespace::Main;
        key.histogram_source = ExpertHistogramSource::DecodeToken;
        key.mtp_depth = -1;
        key.layer_idx = layer_idx;
        key.tier_idx = tier_idx;
        key.domain_id = domain_id;
        key.participant_id = participant_id;
        key.direction = direction;
        key.sequence = makeCollectiveSequence(key.key_namespace,
                                              key.mtp_depth,
                                              key.layer_idx,
                                              key.tier_idx,
                                              key.participant_id,
                                              key.direction);
        return key;
    }

    MoEOverlayCollectiveKey makeMTPMoEOverlayCollectiveKey(
        uint64_t generation_id,
        uint64_t decode_step_id,
        int mtp_depth,
        int layer_idx,
        int tier_idx,
        int domain_id,
        int participant_id,
        MoEOverlayCollectiveDirection direction)
    {
        MoEOverlayCollectiveKey key;
        key.generation_id = generation_id;
        key.step_id = decode_step_id;
        key.key_namespace = MoEOverlayCollectiveNamespace::MTP;
        key.histogram_source = ExpertHistogramSource::GroupedVerifier;
        key.mtp_depth = mtp_depth;
        key.layer_idx = layer_idx;
        key.tier_idx = tier_idx;
        key.domain_id = domain_id;
        key.participant_id = participant_id;
        key.direction = direction;
        key.sequence = makeCollectiveSequence(key.key_namespace,
                                              key.mtp_depth,
                                              key.layer_idx,
                                              key.tier_idx,
                                              key.participant_id,
                                              key.direction);
        return key;
    }

    size_t denseMoEOverlayDispatchBytes(int seq_len, int top_k, int d_model)
    {
        if (seq_len <= 0 || top_k <= 0 || d_model <= 0)
            return 0;

        const size_t rows = static_cast<size_t>(seq_len);
        const size_t hidden_row_bytes = static_cast<size_t>(d_model) * sizeof(float);
        const size_t routing_row_bytes = static_cast<size_t>(top_k) * 2u * sizeof(float);
        return rows * (hidden_row_bytes + routing_row_bytes);
    }

    size_t denseMoEOverlayReturnBytes(int seq_len, int d_model)
    {
        if (seq_len <= 0 || d_model <= 0)
            return 0;

        return static_cast<size_t>(seq_len) * static_cast<size_t>(d_model) * sizeof(float);
    }

    size_t compactMoEOverlayDispatchBytes(const MoEOverlaySparseRows &rows)
    {
        if (rows.d_model <= 0)
            return 0;

        /* Keep host-side transport accounting byte-identical to the device
         * packet ABI. In particular, an empty contribution advances only the
         * timeline: its dormant CSR sentinel is setup-owned capacity, not a
         * published payload byte. */
        return static_cast<size_t>(moeOverlayDispatchPayloadBytes(
            static_cast<std::uint64_t>(rows.live_row_count),
            static_cast<std::uint64_t>(rows.live_entry_count),
            static_cast<std::uint32_t>(rows.d_model)));
    }

    size_t compactMoEOverlayReturnBytes(const MoEOverlayReturnRows &rows)
    {
        if (rows.d_model <= 0)
            return 0;

        return rows.live_row_count * sizeof(int32_t) +
               rows.live_row_count * static_cast<size_t>(rows.d_model) * sizeof(float);
    }

    size_t canonicalMoEOverlayTicketReturnBytes(
        size_t live_entry_count,
        int d_model) noexcept
    {
        if (live_entry_count == 0u || d_model <= 0)
            return 0u;

        constexpr size_t kSlotBytes = 2u * sizeof(std::int32_t);
        const size_t width = static_cast<size_t>(d_model);
        if (width >
            (std::numeric_limits<size_t>::max() - kSlotBytes) /
                sizeof(float))
        {
            return 0u;
        }
        const size_t bytes_per_entry =
            kSlotBytes + width * sizeof(float);
        if (live_entry_count >
            (std::numeric_limits<size_t>::max() -
             sizeof(MoEOverlayCanonicalRouteTicketControl)) /
                bytes_per_entry)
        {
            return 0u;
        }
        return sizeof(MoEOverlayCanonicalRouteTicketControl) +
               live_entry_count * bytes_per_entry;
    }

    MoEOverlaySparseTransferCounters measureMoEOverlaySparseTransferCounters(
        int seq_len,
        int top_k,
        int d_model,
        const MoEOverlaySparseRows *dispatch_rows,
        const MoEOverlayReturnRows *return_rows)
    {
        MoEOverlaySparseTransferCounters counters;
        counters.dense_dispatch_bytes = denseMoEOverlayDispatchBytes(seq_len, top_k, d_model);
        counters.dense_return_bytes = denseMoEOverlayReturnBytes(seq_len, d_model);

        if (dispatch_rows)
        {
            counters.compact_dispatch_bytes = compactMoEOverlayDispatchBytes(*dispatch_rows);
            counters.compact_row_count = dispatch_rows->live_row_count;
            counters.compact_entry_count = dispatch_rows->live_entry_count;
        }
        if (return_rows)
        {
            counters.compact_return_bytes = compactMoEOverlayReturnBytes(*return_rows);
            counters.compact_row_count = std::max(counters.compact_row_count, return_rows->live_row_count);
        }

        return counters;
    }

    MoEOverlayCollectiveWorkspace::MoEOverlayCollectiveWorkspace(
        FixedCapacityConfig config)
        : max_rows_(config.max_rows),
          max_entries_(config.max_entries),
          d_model_(config.d_model),
          top_k_(config.top_k),
          device_(config.device),
          reuse_policy_(config.reuse_policy),
          fixed_capacity_(true),
          return_layout_(config.return_layout)
    {
        if (max_rows_ == 0 || max_entries_ == 0 || d_model_ <= 0 ||
            top_k_ <= 0 || !device_.is_valid() || !isValidMoEOverlayReturnLayout(return_layout_))
        {
            throw std::invalid_argument(
                "Fixed ExpertOverlay collective workspace requires positive "
                "geometry and a valid device");
        }
    }

    void MoEOverlayCollectiveWorkspace::ensureCapacity(size_t max_rows,
                                                       size_t max_entries,
                                                       int d_model,
                                                       int top_k,
                                                       DeviceId device)
    {
        if (fixed_capacity_)
        {
            if (max_rows != max_rows_ || max_entries != max_entries_ ||
                d_model != d_model_ || top_k != top_k_ || device != device_)
            {
                throw std::logic_error(
                    "Fixed ExpertOverlay collective workspace cannot be rebound");
            }
            return;
        }

        max_rows_ = std::max(max_rows_, max_rows);
        max_entries_ = std::max(max_entries_, max_entries);
        d_model_ = std::max(d_model_, d_model);
        top_k_ = std::max(top_k_, top_k);
        device_ = device;

        for (auto &[_, buffers] : buffers_by_layer_tier_)
        {
            ensureSparseStorage(buffers.dispatch_receive);
            ensureSparseStorage(buffers.local_expert_input);
            ensureReturnStorage(buffers.local_expert_output);
            ensureReturnStorage(buffers.return_receive);
        }
    }

    void MoEOverlayCollectiveWorkspace::resetForStep(uint64_t generation_id,
                                                     uint64_t step_id)
    {
        generation_id_ = generation_id;
        step_id_ = step_id;

        for (auto &[_, buffers] : buffers_by_layer_tier_)
        {
            if (!buffers.dispatch_receive.entry_offsets_host.empty())
                buffers.dispatch_receive.entry_offsets_host[0] = 0;
            if (!buffers.local_expert_input.entry_offsets_host.empty())
                buffers.local_expert_input.entry_offsets_host[0] = 0;
        }
    }

    MoEOverlayCollectiveWorkspace::LayerTierBuffers &
    MoEOverlayCollectiveWorkspace::buffersFor(int layer_idx, int tier_idx)
    {
        /*
         * A participant graph executes dispatch, local compute, and return in
         * strict graph order. Its typed SerialGraphFamily policy therefore
         * aliases all semantic keys to one physical slot. Other callers retain
         * the full key so independently runnable nodes can never overlap.
         */
        const std::pair<int, int> storage_key =
            reuse_policy_ == StorageReusePolicy::SerialGraphFamily
                ? std::pair<int, int>{0, 0}
                : std::pair<int, int>{layer_idx, tier_idx};
        auto &buffers = buffers_by_layer_tier_[storage_key];
        ensureSparseStorage(buffers.dispatch_receive);
        ensureSparseStorage(buffers.local_expert_input);
        ensureReturnStorage(buffers.local_expert_output);
        ensureReturnStorage(buffers.return_receive);
        return buffers;
    }

    void MoEOverlayCollectiveWorkspace::ensureSparseStorage(SparseStorage &storage)
    {
        if (max_rows_ == 0 || max_entries_ == 0 || d_model_ <= 0 || top_k_ <= 0)
            return;

        if (storage.row_ids_host.size() < max_rows_)
            storage.row_ids_host.resize(max_rows_);
        if (storage.entry_offsets_host.size() < max_rows_ + 1u)
            storage.entry_offsets_host.resize(max_rows_ + 1u, 0);
        if (storage.expert_ids_host.size() < max_entries_)
            storage.expert_ids_host.resize(max_entries_);
        if (storage.route_weights_host.size() < max_entries_)
            storage.route_weights_host.resize(max_entries_);
        if (storage.original_route_slots_host.size() < max_entries_)
            storage.original_route_slots_host.resize(max_entries_);
        if (storage.compact_route_slots_host.size() < max_entries_)
            storage.compact_route_slots_host.resize(max_entries_);
        const size_t hidden_count = max_rows_ * static_cast<size_t>(d_model_);
        if (storage.hidden_rows_fp32.size() < hidden_count)
            storage.hidden_rows_fp32.resize(hidden_count);
    }

    void MoEOverlayCollectiveWorkspace::ensureReturnStorage(ReturnStorage &storage)
    {
        if (max_rows_ == 0 || d_model_ <= 0)
            return;

        const size_t return_rows = return_layout_ == MoEOverlayReturnLayout::CanonicalExpertRoutes
                                       ? max_entries_ : max_rows_;
        if (return_rows > std::numeric_limits<size_t>::max() / static_cast<size_t>(d_model_) / sizeof(float))
            throw std::overflow_error("MoE host return payload geometry exceeds addressable bytes");
        if (storage.row_ids_host.size() < return_rows)
            storage.row_ids_host.resize(return_rows);
        const size_t output_count = return_rows * static_cast<size_t>(d_model_);
        if (!storage.output_rows_fp32 || storage.output_rows_fp32->numel() < output_count)
        {
            storage.output_rows_fp32 = std::make_shared<FP32Tensor>(
                std::vector<size_t>{return_rows, static_cast<size_t>(d_model_)});
            storage.output_rows_fp32->setDebugName("moe_overlay_host_return_payload");
        }
    }

    MoEOverlaySparseRows MoEOverlayCollectiveWorkspace::dispatchReceive(int layer_idx, int tier_idx)
    {
        auto &storage = buffersFor(layer_idx, tier_idx).dispatch_receive;
        MoEOverlaySparseRows view;
        view.d_model = d_model_;
        view.top_k = top_k_;
        view.row_capacity = storage.row_ids_host.size();
        view.entry_capacity = storage.expert_ids_host.size();
        view.hidden_row_capacity = storage.row_ids_host.size();
        view.hidden_payload_layout =
            MoEOverlayActivationHiddenPayloadLayout::CompactRows;
        view.row_ids_host = storage.row_ids_host.data();
        view.entry_offsets_host = storage.entry_offsets_host.data();
        view.expert_ids_host = storage.expert_ids_host.data();
        view.route_weights_host = storage.route_weights_host.data();
        view.original_route_slots_host =
            storage.original_route_slots_host.data();
        view.compact_route_slots_host =
            storage.compact_route_slots_host.data();
        view.hidden_rows_fp32 = storage.hidden_rows_fp32.data();
        view.live_row_count = 0;
        view.live_entry_count = 0;
        if (view.entry_offsets_host && view.row_capacity > 0)
            view.entry_offsets_host[0] = 0;
        return view;
    }

    MoEOverlaySparseRows MoEOverlayCollectiveWorkspace::localExpertInput(int layer_idx, int tier_idx)
    {
        auto &storage = buffersFor(layer_idx, tier_idx).local_expert_input;
        MoEOverlaySparseRows view;
        view.d_model = d_model_;
        view.top_k = top_k_;
        view.row_capacity = storage.row_ids_host.size();
        view.entry_capacity = storage.expert_ids_host.size();
        view.hidden_row_capacity = storage.row_ids_host.size();
        view.hidden_payload_layout =
            MoEOverlayActivationHiddenPayloadLayout::CompactRows;
        view.row_ids_host = storage.row_ids_host.data();
        view.entry_offsets_host = storage.entry_offsets_host.data();
        view.expert_ids_host = storage.expert_ids_host.data();
        view.route_weights_host = storage.route_weights_host.data();
        view.original_route_slots_host =
            storage.original_route_slots_host.data();
        view.compact_route_slots_host =
            storage.compact_route_slots_host.data();
        view.hidden_rows_fp32 = storage.hidden_rows_fp32.data();
        view.live_row_count = 0;
        view.live_entry_count = 0;
        if (view.entry_offsets_host && view.row_capacity > 0)
            view.entry_offsets_host[0] = 0;
        return view;
    }

    MoEOverlayReturnRows MoEOverlayCollectiveWorkspace::localExpertOutput(int layer_idx, int tier_idx)
    {
        auto &storage = buffersFor(layer_idx, tier_idx).local_expert_output;
        MoEOverlayReturnRows view;
        view.d_model = d_model_;
        view.layout = return_layout_;
        view.row_capacity = storage.row_ids_host.size();
        view.row_ids_host = storage.row_ids_host.data();
        view.output_rows_fp32 = storage.output_rows_fp32 ? storage.output_rows_fp32->mutable_data() : nullptr;
        view.live_row_count = 0;
        return view;
    }

    MoEOverlayReturnRows MoEOverlayCollectiveWorkspace::returnReceive(int layer_idx, int tier_idx)
    {
        auto &storage = buffersFor(layer_idx, tier_idx).return_receive;
        MoEOverlayReturnRows view;
        view.d_model = d_model_;
        view.layout = return_layout_;
        view.row_capacity = storage.row_ids_host.size();
        view.row_ids_host = storage.row_ids_host.data();
        view.output_rows_fp32 = storage.output_rows_fp32 ? storage.output_rows_fp32->mutable_data() : nullptr;
        view.live_row_count = 0;
        return view;
    }

    MoEOverlayRankLocalSparseCollectiveContext::
        MoEOverlayRankLocalSparseCollectiveContext(Config config)
        : dispatch_slots_(config.slot_count),
          return_slots_(config.slot_count)
    {
        if (config.slot_count == 0u)
        {
            throw std::invalid_argument(
                "rank-local sparse collective requires slot_count > 0");
        }
    }

    std::vector<MoEOverlayRankLocalSparseCollectiveContext::ReplaySlot> &
    MoEOverlayRankLocalSparseCollectiveContext::ledgerFor(
        const MoEOverlayCollectiveKey &key) noexcept
    {
        return key.direction == MoEOverlayCollectiveDirection::Dispatch
                   ? dispatch_slots_
                   : return_slots_;
    }

    MoEOverlayCollectiveResult
    MoEOverlayRankLocalSparseCollectiveContext::dispatch(
        const MoEOverlayCollectiveKey &key,
        const MoEOverlaySparseRows &outbound,
        MoEOverlaySparseRows *inbound,
        IDeviceContext *)
    {
        MoEOverlayCollectiveResult result;
        std::string validation_error;
        if (key.direction != MoEOverlayCollectiveDirection::Dispatch ||
            !key.isValid() || outbound.key != key ||
            outbound.target_participant != key.participant_id ||
            outbound.source_participant < 0 ||
            !validateSparseRows(outbound, &validation_error) ||
            !ensureSparseInboundCapacity(
                inbound,
                outbound.live_row_count,
                outbound.live_entry_count,
                &validation_error))
        {
            result.ok = false;
            result.error_code = 1;
            result.error = validation_error.empty()
                               ? "invalid rank-local sparse dispatch contract"
                               : validation_error;
            return result;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto &ledger = ledgerFor(key);
        auto &slot = ledger[static_cast<size_t>(key.sequence) % ledger.size()];
        if (slot.aborted && *slot.aborted == key)
        {
            result.ok = false;
            result.error_code = slot.abort_reason == 0 ? 2 : slot.abort_reason;
            result.error = "rank-local sparse dispatch key was aborted";
            return result;
        }
        if (slot.completed && *slot.completed == key)
        {
            result.ok = false;
            result.error_code = 3;
            result.error = "stale rank-local sparse dispatch key reuse rejected";
            return result;
        }

        /* Both views are model-lifetime fixed storage. memmove deliberately
         * permits the zero-copy alias used by a colocated CPU endpoint while
         * preserving the same code path for distinct diagnostic workspaces. */
        inbound->key = key;
        inbound->residency_epoch = outbound.residency_epoch;
        inbound->source_participant = outbound.source_participant;
        inbound->target_participant = outbound.target_participant;
        inbound->d_model = outbound.d_model;
        inbound->top_k = outbound.top_k;
        inbound->live_row_count = outbound.live_row_count;
        inbound->live_entry_count = outbound.live_entry_count;
        if (inbound->row_ids_host != outbound.row_ids_host)
        {
            std::memmove(
                inbound->row_ids_host,
                outbound.row_ids_host,
                outbound.live_row_count * sizeof(std::int32_t));
        }
        if (inbound->entry_offsets_host != outbound.entry_offsets_host)
        {
            std::memmove(
                inbound->entry_offsets_host,
                outbound.entry_offsets_host,
                (outbound.live_row_count + 1u) * sizeof(std::int32_t));
        }
        if (inbound->expert_ids_host != outbound.expert_ids_host)
        {
            std::memmove(
                inbound->expert_ids_host,
                outbound.expert_ids_host,
                outbound.live_entry_count * sizeof(std::int32_t));
        }
        if (inbound->route_weights_host != outbound.route_weights_host)
        {
            std::memmove(
                inbound->route_weights_host,
                outbound.route_weights_host,
                outbound.live_entry_count * sizeof(float));
        }
        if (inbound->original_route_slots_host !=
            outbound.original_route_slots_host)
        {
            std::memmove(
                inbound->original_route_slots_host,
                outbound.original_route_slots_host,
                outbound.live_entry_count * sizeof(std::int32_t));
        }
        if (inbound->compact_route_slots_host !=
            outbound.compact_route_slots_host)
        {
            std::memmove(
                inbound->compact_route_slots_host,
                outbound.compact_route_slots_host,
                outbound.live_entry_count * sizeof(std::int32_t));
        }
        inbound->hidden_rows_exact_q8 = outbound.hidden_rows_exact_q8;
        if (inbound->hidden_rows_fp32 != outbound.hidden_rows_fp32 &&
            outbound.live_row_count > 0u)
        {
            const bool exact_q8 =
                outbound.hidden_rows_exact_q8 && (outbound.d_model % 32) == 0;
            const size_t row_bytes = exact_q8
                ? (static_cast<size_t>(outbound.d_model) +
                   (static_cast<size_t>(outbound.d_model) >> 5u) * sizeof(float))
                : static_cast<size_t>(outbound.d_model) * sizeof(float);
            const size_t row_stride_bytes =
                static_cast<size_t>(outbound.d_model) * sizeof(float);
            const size_t total_span_bytes = outbound.live_row_count * row_stride_bytes;
            const auto src_begin = reinterpret_cast<std::uintptr_t>(outbound.hidden_rows_fp32);
            const auto dst_begin = reinterpret_cast<std::uintptr_t>(inbound->hidden_rows_fp32);
            const bool disjoint =
                (src_begin + total_span_bytes <= dst_begin) ||
                (dst_begin + total_span_bytes <= src_begin);
            if (disjoint && (exact_q8 || total_span_bytes >= 64u * 1024u))
            {
                forEachMoEOverlayHostRow(
                    outbound.live_row_count, row_bytes, [&](size_t row) {
                        std::memcpy(
                            inbound->hidden_rows_fp32 + row * static_cast<size_t>(outbound.d_model),
                            outbound.hidden_rows_fp32 + row * static_cast<size_t>(outbound.d_model),
                            row_bytes);
                    });
            }
            else if (exact_q8)
            {
                if (dst_begin < src_begin)
                {
                    for (size_t row = 0; row < outbound.live_row_count; ++row)
                    {
                        std::memmove(
                            inbound->hidden_rows_fp32 + row * static_cast<size_t>(outbound.d_model),
                            outbound.hidden_rows_fp32 + row * static_cast<size_t>(outbound.d_model),
                            row_bytes);
                    }
                }
                else
                {
                    for (size_t row = outbound.live_row_count; row > 0u; --row)
                    {
                        const size_t r = row - 1u;
                        std::memmove(
                            inbound->hidden_rows_fp32 + r * static_cast<size_t>(outbound.d_model),
                            outbound.hidden_rows_fp32 + r * static_cast<size_t>(outbound.d_model),
                            row_bytes);
                    }
                }
            }
            else
            {
                std::memmove(
                    inbound->hidden_rows_fp32,
                    outbound.hidden_rows_fp32,
                    total_span_bytes);
            }
        }
        if (!validateSparseRows(*inbound, &validation_error))
        {
            result.ok = false;
            result.error_code = 4;
            result.error = validation_error;
            return result;
        }

        slot.aborted.reset();
        slot.abort_reason = 0;
        slot.completed = key;
        result.collective_complete = true;
        return result;
    }

    MoEOverlayCollectiveResult
    MoEOverlayRankLocalSparseCollectiveContext::returnReduce(
        const MoEOverlayCollectiveKey &key,
        const MoEOverlayReturnRows &outbound,
        MoEOverlayReturnRows *inbound,
        IDeviceContext *)
    {
        MoEOverlayCollectiveResult result;
        std::string validation_error;
        if (key.direction !=
                MoEOverlayCollectiveDirection::ReturnReduce ||
            !key.isValid() || outbound.key != key ||
            outbound.source_participant != key.participant_id ||
            outbound.target_participant < 0 ||
            !validateReturnRows(outbound, &validation_error) ||
            !ensureReturnInboundCapacity(
                inbound,
                outbound.live_row_count,
                &validation_error))
        {
            result.ok = false;
            result.error_code = 1;
            result.error = validation_error.empty()
                               ? "invalid rank-local sparse return contract"
                               : validation_error;
            return result;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto &ledger = ledgerFor(key);
        auto &slot = ledger[static_cast<size_t>(key.sequence) % ledger.size()];
        if (slot.aborted && *slot.aborted == key)
        {
            result.ok = false;
            result.error_code = slot.abort_reason == 0 ? 2 : slot.abort_reason;
            result.error = "rank-local sparse return key was aborted";
            return result;
        }
        if (slot.completed && *slot.completed == key)
        {
            result.ok = false;
            result.error_code = 3;
            result.error = "stale rank-local sparse return key reuse rejected";
            return result;
        }

        inbound->key = key;
        inbound->residency_epoch = outbound.residency_epoch;
        inbound->source_participant = outbound.source_participant;
        inbound->target_participant = outbound.target_participant;
        inbound->d_model = outbound.d_model;
        inbound->live_row_count = outbound.live_row_count;
        inbound->layout = outbound.layout;
        if (inbound->row_ids_host != outbound.row_ids_host)
        {
            std::memmove(
                inbound->row_ids_host,
                outbound.row_ids_host,
                outbound.live_row_count * sizeof(std::int32_t));
        }
        if (inbound->output_rows_fp32 != outbound.output_rows_fp32)
        {
            std::memmove(
                inbound->output_rows_fp32,
                outbound.output_rows_fp32,
                outbound.live_row_count *
                    static_cast<size_t>(outbound.d_model) * sizeof(float));
        }
        if (!validateReturnRows(*inbound, &validation_error))
        {
            result.ok = false;
            result.error_code = 4;
            result.error = validation_error;
            return result;
        }

        slot.aborted.reset();
        slot.abort_reason = 0;
        slot.completed = key;
        result.collective_complete = true;
        return result;
    }

    void MoEOverlayRankLocalSparseCollectiveContext::abort(
        const MoEOverlayCollectiveKey &key,
        int reason_code)
    {
        if (!key.isValid())
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto &ledger = ledgerFor(key);
        auto &slot = ledger[static_cast<size_t>(key.sequence) % ledger.size()];
        slot.completed.reset();
        slot.aborted = key;
        slot.abort_reason = reason_code == 0 ? 1 : reason_code;
    }

    struct MoEOverlayLocalSparseCollectiveContext::Slot
    {
        explicit Slot(int participant_count)
            : seen(static_cast<size_t>(participant_count), false),
              dispatch_payloads(static_cast<size_t>(participant_count)),
              return_payloads(static_cast<size_t>(participant_count))
        {
        }

        std::mutex mutex;
        bool active = false;
        MoEOverlayCollectiveKey key;
        int seen_count = 0;
        std::vector<bool> seen;
        std::vector<DispatchPayloadCopy> dispatch_payloads;
        std::vector<ReturnPayloadCopy> return_payloads;

        void reset()
        {
            active = false;
            key = {};
            seen_count = 0;
            std::fill(seen.begin(), seen.end(), false);
            for (auto &payload : dispatch_payloads)
                payload = {};
            for (auto &payload : return_payloads)
                payload = {};
        }
    };

    MoEOverlayLocalSparseCollectiveContext::MoEOverlayLocalSparseCollectiveContext(Config config)
        : participant_count_(config.participant_count)
    {
        if (participant_count_ <= 0)
            throw std::invalid_argument("local sparse collective requires participant_count > 0");
        if (config.slot_count == 0)
            throw std::invalid_argument("local sparse collective requires slot_count > 0");

        slots_.reserve(config.slot_count);
        for (size_t slot = 0; slot < config.slot_count; ++slot)
            slots_.push_back(std::make_unique<Slot>(participant_count_));
    }

    MoEOverlayLocalSparseCollectiveContext::~MoEOverlayLocalSparseCollectiveContext() = default;

    MoEOverlayCollectiveResult MoEOverlayLocalSparseCollectiveContext::dispatch(const MoEOverlayCollectiveKey &key,
                                                                                const MoEOverlaySparseRows &outbound,
                                                                                MoEOverlaySparseRows *inbound,
                                                                                IDeviceContext *)
    {
        return publishDispatch(key, outbound, inbound);
    }

    MoEOverlayCollectiveResult MoEOverlayLocalSparseCollectiveContext::returnReduce(const MoEOverlayCollectiveKey &key,
                                                                                    const MoEOverlayReturnRows &outbound,
                                                                                    MoEOverlayReturnRows *inbound,
                                                                                    IDeviceContext *)
    {
        return publishReturn(key, outbound, inbound);
    }

    void MoEOverlayLocalSparseCollectiveContext::abort(const MoEOverlayCollectiveKey &key,
                                                       int reason_code)
    {
        aborted_keys_[keyToStableString(key)] = reason_code == 0 ? 1 : reason_code;
    }

    MoEOverlayCollectiveResult MoEOverlayLocalSparseCollectiveContext::publishDispatch(const MoEOverlayCollectiveKey &key,
                                                                                       const MoEOverlaySparseRows &outbound,
                                                                                       MoEOverlaySparseRows *inbound)
    {
        MoEOverlayCollectiveResult result;
        if (key.direction != MoEOverlayCollectiveDirection::Dispatch)
        {
            result.ok = false;
            result.error_code = 1;
            result.error = "dispatch called with non-dispatch key";
            return result;
        }
        if (!key.isValid())
        {
            result.ok = false;
            result.error_code = 2;
            result.error = "invalid dispatch key";
            return result;
        }

        std::string validation_error;
        if (!validateSparseRows(outbound, &validation_error))
        {
            result.ok = false;
            result.error_code = 3;
            result.error = validation_error;
            return result;
        }

        const auto key_string = keyToStableString(key);
        if (const auto aborted = aborted_keys_.find(key_string); aborted != aborted_keys_.end())
        {
            result.ok = false;
            result.error_code = aborted->second;
            result.error = "dispatch key was aborted";
            return result;
        }
        if (completed_keys_.count(key_string) > 0)
        {
            result.ok = false;
            result.error_code = 4;
            result.error = "stale dispatch key reuse rejected";
            return result;
        }

        if (outbound.source_participant < 0 || outbound.source_participant >= participant_count_)
        {
            result.ok = false;
            result.error_code = 5;
            result.error = "dispatch source participant out of range";
            return result;
        }

        auto &slot = *slots_[static_cast<size_t>(key.sequence) % slots_.size()];
        std::lock_guard<std::mutex> guard(slot.mutex);
        if (!slot.active)
        {
            slot.active = true;
            slot.key = key;
            slot.seen_count = 0;
        }
        else if (slot.key != key)
        {
            result.ok = false;
            result.error_code = 6;
            result.error = "dispatch slot occupied by another key";
            return result;
        }

        const size_t participant = static_cast<size_t>(outbound.source_participant);
        if (slot.seen[participant])
        {
            result.ok = false;
            result.error_code = 7;
            result.error = "duplicate dispatch publish for participant";
            return result;
        }

        slot.seen[participant] = true;
        ++slot.seen_count;
        slot.dispatch_payloads[participant] = copyDispatchPayload(outbound);

        if (inbound)
        {
            inbound->key = key;
            inbound->residency_epoch = 0;
            inbound->source_participant = outbound.source_participant;
            inbound->target_participant = outbound.source_participant;
            inbound->d_model = outbound.d_model;
            inbound->top_k = outbound.top_k;
            inbound->live_row_count = 0;
            inbound->live_entry_count = 0;
            if (inbound->entry_offsets_host && inbound->row_capacity > 0)
                inbound->entry_offsets_host[0] = 0;
        }

        if (slot.seen_count != participant_count_)
            return result;

        result.collective_complete = true;
        const int target = outbound.source_participant;
        if (inbound)
        {
            for (const auto &payload : slot.dispatch_payloads)
            {
                if (payload.target_participant != target)
                    continue;
                std::string append_error;
                if (!appendDispatchInbound(payload, inbound, &append_error))
                {
                    result.ok = false;
                    result.error_code = 8;
                    result.error = append_error;
                    slot.reset();
                    return result;
                }
            }
        }

        completed_keys_.insert(key_string);
        slot.reset();
        return result;
    }

    MoEOverlayCollectiveResult MoEOverlayLocalSparseCollectiveContext::publishReturn(const MoEOverlayCollectiveKey &key,
                                                                                     const MoEOverlayReturnRows &outbound,
                                                                                     MoEOverlayReturnRows *inbound)
    {
        MoEOverlayCollectiveResult result;
        if (key.direction != MoEOverlayCollectiveDirection::ReturnReduce)
        {
            result.ok = false;
            result.error_code = 1;
            result.error = "returnReduce called with non-return key";
            return result;
        }
        if (!key.isValid())
        {
            result.ok = false;
            result.error_code = 2;
            result.error = "invalid return key";
            return result;
        }

        std::string validation_error;
        if (!validateReturnRows(outbound, &validation_error))
        {
            result.ok = false;
            result.error_code = 3;
            result.error = validation_error;
            return result;
        }

        const auto key_string = keyToStableString(key);
        if (const auto aborted = aborted_keys_.find(key_string); aborted != aborted_keys_.end())
        {
            result.ok = false;
            result.error_code = aborted->second;
            result.error = "return key was aborted";
            return result;
        }
        if (completed_keys_.count(key_string) > 0)
        {
            result.ok = false;
            result.error_code = 4;
            result.error = "stale return key reuse rejected";
            return result;
        }

        if (outbound.source_participant < 0 || outbound.source_participant >= participant_count_)
        {
            result.ok = false;
            result.error_code = 5;
            result.error = "return source participant out of range";
            return result;
        }

        auto &slot = *slots_[static_cast<size_t>(key.sequence) % slots_.size()];
        std::lock_guard<std::mutex> guard(slot.mutex);
        if (!slot.active)
        {
            slot.active = true;
            slot.key = key;
            slot.seen_count = 0;
        }
        else if (slot.key != key)
        {
            result.ok = false;
            result.error_code = 6;
            result.error = "return slot occupied by another key";
            return result;
        }

        const size_t participant = static_cast<size_t>(outbound.source_participant);
        if (slot.seen[participant])
        {
            result.ok = false;
            result.error_code = 7;
            result.error = "duplicate return publish for participant";
            return result;
        }

        slot.seen[participant] = true;
        ++slot.seen_count;
        slot.return_payloads[participant] = copyReturnPayload(outbound);

        if (inbound)
        {
            inbound->key = key;
            inbound->residency_epoch = 0;
            inbound->source_participant = outbound.source_participant;
            inbound->target_participant = outbound.source_participant;
            inbound->d_model = outbound.d_model;
            inbound->live_row_count = 0;
        }

        if (slot.seen_count != participant_count_)
            return result;

        result.collective_complete = true;
        const int target = outbound.source_participant;
        if (inbound)
        {
            for (const auto &payload : slot.return_payloads)
            {
                if (payload.target_participant != target)
                    continue;
                std::string append_error;
                if (!appendReturnInbound(payload, inbound, &append_error))
                {
                    result.ok = false;
                    result.error_code = 8;
                    result.error = append_error;
                    slot.reset();
                    return result;
                }
            }
        }

        completed_keys_.insert(key_string);
        slot.reset();
        return result;
    }

    MoEOverlayMPISparseCollectiveContext::MoEOverlayMPISparseCollectiveContext(Config config)
        : config_(std::move(config))
    {
        if (!config_.mpi_ctx)
        {
            throw std::invalid_argument(
                "MPI sparse collective requires a non-null MPI context");
        }

        std::sort(
            config_.local_participant_ids.begin(),
            config_.local_participant_ids.end());
        if (std::any_of(
                config_.local_participant_ids.begin(),
                config_.local_participant_ids.end(),
                [](int participant) { return participant < 0; }))
        {
            throw std::invalid_argument(
                "MPI sparse collective local participant ids must be non-negative");
        }
        if (std::adjacent_find(
                config_.local_participant_ids.begin(),
                config_.local_participant_ids.end()) !=
            config_.local_participant_ids.end())
        {
            throw std::invalid_argument(
                "MPI sparse collective local participant ids must be unique");
        }
    }

    MoEOverlayMPISparseCollectiveContext::~MoEOverlayMPISparseCollectiveContext() = default;

    bool MoEOverlayMPISparseCollectiveContext::ownsLocalParticipant(
        int participant_id) const noexcept
    {
        return std::binary_search(
            config_.local_participant_ids.begin(),
            config_.local_participant_ids.end(),
            participant_id);
    }

    MoEOverlayCollectiveResult MoEOverlayMPISparseCollectiveContext::dispatch(const MoEOverlayCollectiveKey &key,
                                                                              const MoEOverlaySparseRows &outbound,
                                                                              MoEOverlaySparseRows *inbound,
                                                                              IDeviceContext *)
    {
        return dispatchHostStaged(key, outbound, inbound);
    }

    MoEOverlayCollectiveResult MoEOverlayMPISparseCollectiveContext::returnReduce(const MoEOverlayCollectiveKey &key,
                                                                                  const MoEOverlayReturnRows &outbound,
                                                                                  MoEOverlayReturnRows *inbound,
                                                                                  IDeviceContext *)
    {
        return returnHostStaged(key, outbound, inbound);
    }

    void MoEOverlayMPISparseCollectiveContext::abort(const MoEOverlayCollectiveKey &key,
                                                     int reason_code)
    {
        aborted_keys_[keyToStableString(key)] = reason_code == 0 ? 1 : reason_code;
    }

    MoEOverlayCollectiveResult MoEOverlayMPISparseCollectiveContext::dispatchHostStaged(const MoEOverlayCollectiveKey &key,
                                                                                        const MoEOverlaySparseRows &outbound,
                                                                                        MoEOverlaySparseRows *inbound)
    {
        MoEOverlayCollectiveResult result;
        if (!config_.mpi_ctx)
        {
            result.ok = false;
            result.error_code = 1;
            result.error = "MPI sparse collective has no MPI context";
            return result;
        }
        if (key.direction != MoEOverlayCollectiveDirection::Dispatch)
        {
            result.ok = false;
            result.error_code = 2;
            result.error = "dispatch called with non-dispatch key";
            return result;
        }

        const auto key_string = keyToStableString(key);
        if (const auto aborted = aborted_keys_.find(key_string); aborted != aborted_keys_.end())
        {
            result.ok = false;
            result.error_code = aborted->second;
            result.error = "dispatch key was aborted";
            return result;
        }
        if (completed_keys_.count(key_string) > 0)
        {
            result.ok = false;
            result.error_code = 3;
            result.error = "stale dispatch key reuse rejected";
            return result;
        }

        std::string validation_error;
        if (!validateSparseRows(outbound, &validation_error))
        {
            result.ok = false;
            result.error_code = 4;
            result.error = validation_error;
            return result;
        }

        DispatchPayloadCopy outbound_copy = copyDispatchPayload(outbound);
        std::vector<uint8_t> send_packet = serializeDispatchPacket(outbound_copy);
        std::vector<int> recv_counts;
        std::vector<int> displs;
        std::vector<uint8_t> recv_payloads = gatherAllPayloads(*config_.mpi_ctx, send_packet, &recv_counts, &displs);

        if (inbound)
        {
            inbound->key = key;
            inbound->residency_epoch = 0;
            inbound->source_participant = -1;
            inbound->target_participant = -1;
            inbound->d_model = outbound.d_model;
            inbound->top_k = outbound.top_k;
            inbound->live_row_count = 0;
            inbound->live_entry_count = 0;
            if (inbound->entry_offsets_host && inbound->row_capacity > 0)
                inbound->entry_offsets_host[0] = 0;
        }

        for (int rank = 0; rank < config_.mpi_ctx->world_size(); ++rank)
        {
            const int count = recv_counts[static_cast<size_t>(rank)];
            const int disp = displs[static_cast<size_t>(rank)];
            if (count <= 0)
                continue;

            DispatchPayloadCopy packet;
            std::string parse_error;
            if (!deserializeDispatchPacket(recv_payloads.data() + disp,
                                           static_cast<size_t>(count),
                                           &packet,
                                           &parse_error))
            {
                result.ok = false;
                result.error_code = 5;
                result.error = parse_error;
                return result;
            }
            if (packet.key != key)
            {
                result.ok = false;
                result.error_code = 6;
                result.error =
                    "dispatch key mismatch across MPI ranks: expected=" +
                    key.toString() + " received=" +
                    packet.key.toString() + " sender_rank=" +
                    std::to_string(rank);
                return result;
            }

            /*
             * Address packets by participant ownership, never by MPI rank.
             * This is what permits one socket-local process to own a CUDA hot
             * endpoint, a ROCm warm endpoint, and a CPU cold endpoint while
             * still entering this collective exactly once.
             */
            if (inbound &&
                ownsLocalParticipant(packet.target_participant))
            {
                if (inbound->target_participant < 0)
                {
                    inbound->source_participant =
                        packet.source_participant;
                    inbound->target_participant =
                        packet.target_participant;
                }
                else if (inbound->target_participant !=
                         packet.target_participant)
                {
                    result.ok = false;
                    result.error_code = 7;
                    result.error =
                        "dispatch key addressed multiple local participants";
                    return result;
                }
                std::string append_error;
                if (!appendDispatchInbound(packet, inbound, &append_error))
                {
                    result.ok = false;
                    result.error_code = 8;
                    result.error = append_error;
                    return result;
                }
            }
        }

        completed_keys_.insert(key_string);
        result.collective_complete = true;
        return result;
    }

    MoEOverlayCollectiveResult MoEOverlayMPISparseCollectiveContext::returnHostStaged(const MoEOverlayCollectiveKey &key,
                                                                                      const MoEOverlayReturnRows &outbound,
                                                                                      MoEOverlayReturnRows *inbound)
    {
        MoEOverlayCollectiveResult result;
        if (!config_.mpi_ctx)
        {
            result.ok = false;
            result.error_code = 1;
            result.error = "MPI sparse collective has no MPI context";
            return result;
        }
        if (key.direction != MoEOverlayCollectiveDirection::ReturnReduce)
        {
            result.ok = false;
            result.error_code = 2;
            result.error = "returnReduce called with non-return key";
            return result;
        }

        const auto key_string = keyToStableString(key);
        if (const auto aborted = aborted_keys_.find(key_string); aborted != aborted_keys_.end())
        {
            result.ok = false;
            result.error_code = aborted->second;
            result.error = "return key was aborted";
            return result;
        }
        if (completed_keys_.count(key_string) > 0)
        {
            result.ok = false;
            result.error_code = 3;
            result.error = "stale return key reuse rejected";
            return result;
        }

        std::string validation_error;
        if (!validateReturnRows(outbound, &validation_error))
        {
            result.ok = false;
            result.error_code = 4;
            result.error = validation_error;
            return result;
        }

        ReturnPayloadCopy outbound_copy = copyReturnPayload(outbound);
        std::vector<uint8_t> send_packet = serializeReturnPacket(outbound_copy);
        std::vector<int> recv_counts;
        std::vector<int> displs;
        std::vector<uint8_t> recv_payloads = gatherAllPayloads(*config_.mpi_ctx, send_packet, &recv_counts, &displs);

        if (inbound)
        {
            inbound->key = key;
            inbound->residency_epoch = 0;
            inbound->source_participant = -1;
            inbound->target_participant = -1;
            inbound->d_model = outbound.d_model;
            inbound->live_row_count = 0;
        }

        for (int rank = 0; rank < config_.mpi_ctx->world_size(); ++rank)
        {
            const int count = recv_counts[static_cast<size_t>(rank)];
            const int disp = displs[static_cast<size_t>(rank)];
            if (count <= 0)
                continue;

            ReturnPayloadCopy packet;
            std::string parse_error;
            if (!deserializeReturnPacket(recv_payloads.data() + disp,
                                         static_cast<size_t>(count),
                                         &packet,
                                         &parse_error))
            {
                result.ok = false;
                result.error_code = 5;
                result.error = parse_error;
                return result;
            }
            if (packet.key != key)
            {
                result.ok = false;
                result.error_code = 6;
                result.error =
                    "return key mismatch across MPI ranks: expected=" +
                    key.toString() + " received=" +
                    packet.key.toString() + " sender_rank=" +
                    std::to_string(rank);
                return result;
            }

            if (inbound &&
                ownsLocalParticipant(packet.target_participant))
            {
                if (inbound->target_participant < 0)
                {
                    inbound->source_participant =
                        packet.source_participant;
                    inbound->target_participant =
                        packet.target_participant;
                }
                else if (inbound->target_participant !=
                         packet.target_participant)
                {
                    result.ok = false;
                    result.error_code = 7;
                    result.error =
                        "return key addressed multiple local participants";
                    return result;
                }
                std::string append_error;
                if (!appendReturnInbound(packet, inbound, &append_error))
                {
                    result.ok = false;
                    result.error_code = 8;
                    result.error = append_error;
                    return result;
                }
            }
        }

        completed_keys_.insert(key_string);
        result.collective_complete = true;
        return result;
    }

} // namespace llaminar2
