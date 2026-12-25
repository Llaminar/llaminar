/**
 * @file MoEOverlayNodeLocalRouteExchange.cpp
 * @brief Mapped-memory ownership for topology-generic sparse route exchange.
 *
 * Setup validates one exact continuation topology, lays out cache-line/page
 * aligned producer lanes, registers the pages with every endpoint through
 * TransferEngine, and resolves endpoint-specific aliases on demand.  Runtime
 * progress is entirely device-owned by kernels described in the companion ABI;
 * this file contains no inference-time polling, copying, or synchronization.
 */

#include "utils/HostPageSize.h"
#include "MoEOverlayNodeLocalRouteExchange.h"

#include "transfer/TransferEngine.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/moe/GPUExpertTransfer.h"
#include "backends/ComputeBackend.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/NativeContextPreparation.h"
#include "planning/RankHardwareOwnership.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace llaminar2
{
    namespace
    {
        constexpr std::size_t kCacheLineBytes = 64u;

        /** @return `value` rounded up to `alignment`, rejecting overflow. */
        std::size_t checkedAlignUp(
            std::size_t value,
            std::size_t alignment)
        {
            if (alignment == 0u || (alignment & (alignment - 1u)) != 0u)
            {
                throw std::invalid_argument(
                    "node-local route exchange alignment must be a power of two");
            }
            const std::size_t mask = alignment - 1u;
            if (value > std::numeric_limits<std::size_t>::max() - mask)
            {
                throw std::overflow_error(
                    "node-local route exchange alignment overflows size_t");
            }
            return (value + mask) & ~mask;
        }

        /** @return Checked product of two byte-capacity dimensions. */
        std::size_t checkedMultiply(
            std::size_t left,
            std::size_t right,
            const char *description)
        {
            if (left != 0u &&
                right > std::numeric_limits<std::size_t>::max() / left)
            {
                throw std::overflow_error(
                    std::string("node-local route exchange ") + description +
                    " overflows size_t");
            }
            return left * right;
        }

        /** @return Checked sum of two byte-capacity dimensions. */
        std::size_t checkedAdd(
            std::size_t left,
            std::size_t right,
            const char *description)
        {
            if (right > std::numeric_limits<std::size_t>::max() - left)
            {
                throw std::overflow_error(
                    std::string("node-local route exchange ") + description +
                    " overflows size_t");
            }
            return left + right;
        }

        /** @return Stable key for duplicate-device validation. */
        std::string deviceKey(DeviceId device)
        {
            return device.toString();
        }

        /** @return Whether two endpoint lists describe the same sorted identity. */
        bool sameEndpoints(
            const std::vector<MoENodeLocalRouteEndpoint> &left,
            const std::vector<MoENodeLocalRouteEndpoint> &right)
        {
            return left == right;
        }
    } // namespace

    MoEOverlayNodeLocalRouteExchange::MoEOverlayNodeLocalRouteExchange(
        Config config)
        : MoEOverlayNodeLocalRouteExchange(std::move(config), StorageOwnership::IsolatedTestReplay)
    {}

    MoEOverlayNodeLocalRouteExchange::MoEOverlayNodeLocalRouteExchange(Config config, StorageOwnership ownership)
        : config_(std::move(config)), ownership_(ownership)
    {
        validateConfig(config_);
        if (config_.identity.empty()) config_.identity = "node_local_continuation_routes";
    }

    void MoEOverlayNodeLocalRouteExchange::validateConfig(const Config& config)
    {
        if (config.devices.size() < 2u || !config.root_device.is_gpu())
        {
            throw std::invalid_argument(
                "node-local route exchange requires at least two GPUs and an exact GPU root");
        }

        std::unordered_set<std::string> seen;
        bool root_seen = false;
        for (const DeviceId device : config.devices)
        {
            if (!device.is_gpu())
            {
                throw std::invalid_argument(
                    "node-local route exchange endpoints must be GPUs: " +
                    device.toString());
            }
            if (!seen.insert(deviceKey(device)).second)
            {
                throw std::invalid_argument(
                    "node-local route exchange contains duplicate endpoint " +
                    device.toString());
            }
            root_seen = root_seen || device == config.root_device;
        }
        if (!root_seen)
        {
            throw std::invalid_argument(
                "node-local route exchange root is absent from its device set");
        }
    }

    namespace {
        /** @return Same named root slab and allocator alignment used by its BOM. */
        WorkspaceRequirements routeRootWorkspace(std::size_t bytes) {
            WorkspaceRequirements result;
            result.buffers.emplace_back("node_local_route_root", bytes, 256, true,
                WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
            return result;
        }
    }
    MoEOverlayNodeLocalRouteExchange::MoEOverlayNodeLocalRouteExchange(Config config,
        StorageDeclaration declaration, std::shared_ptr<PhysicalMemoryAuthority> memory,
        std::shared_ptr<const ClusterInventory> inventory)
        : MoEOverlayNodeLocalRouteExchange(std::move(config), StorageOwnership::OriginalAdmitted)
    {
        if (!memory || !inventory || inventory->world_size <= 0 || inventory->ranks.size() != std::size_t(inventory->world_size) ||
            inventory->world_size <= memory->worldRank() || memory->worldRank() < 0 ||
            declaration.devices_ != config_.devices || declaration.root_ != config_.root_device ||
            declaration.identity_ != config_.identity)
            throw std::invalid_argument("Node-local route storage requires its exact original declaration and source authority");
        const auto& original = inventory->getRank(memory->worldRank());
        if (original.rank != memory->worldRank())
            throw std::invalid_argument("Node-local route storage changed original rank identity");
        std::unordered_set<std::string> uuids;
        for (const auto device : config_.devices) {
            requireRankLocalGPUOwnership(original, device, "Node-local route storage");
            const auto found = std::find_if(original.gpus.begin(), original.gpus.end(), [&](const auto& gpu) {
                return gpu.type == device.type && gpu.local_device_id == device.ordinal;
            });
            if (std::count_if(original.gpus.begin(), original.gpus.end(), [&](const auto& gpu) {
                    return gpu.type == device.type && gpu.local_device_id == device.ordinal;
                }) != 1 || found->uuid.empty() || !uuids.insert(found->uuid).second)
                throw std::invalid_argument("Node-local route storage requires unique original physical GPU identities");
        }
        memory_ = std::move(memory); inventory_ = std::move(inventory);
        declaration_ = std::make_unique<StorageDeclaration>(std::move(declaration));
    }

    MoEOverlayNodeLocalRouteExchange::StorageDeclaration
    MoEOverlayNodeLocalRouteExchange::declareStorage(const Config& config, std::uint32_t rows,
        std::uint32_t top_k, std::uint32_t width)
    {
        validateConfig(config);
        const auto layout = storageLayout(config.devices.size(), rows, top_k, width);
        return {config.devices, config.root_device, config.identity.empty() ? "node_local_continuation_routes" : config.identity,
            rows, top_k, width, layout.mapping_bytes, layout.root_bytes};
    }
    void MoEOverlayNodeLocalRouteExchange::requireOriginalAdmission(const StorageDeclaration& declaration,
        const std::shared_ptr<PhysicalMemoryAuthority>& memory,
        const std::shared_ptr<const ClusterInventory>& inventory) const
    {
        if (ownership_ != StorageOwnership::OriginalAdmitted || !declaration_ || !memory || !inventory ||
            memory != memory_ || memory.owner_before(memory_) || memory_.owner_before(memory) ||
            inventory != inventory_ || inventory.owner_before(inventory_) || inventory_.owner_before(inventory) ||
            declaration.devices_ != declaration_->devices_ || declaration.root_ != declaration_->root_ ||
            declaration.identity_ != declaration_->identity_ || declaration.rows_ != declaration_->rows_ ||
            declaration.top_k_ != declaration_->top_k_ || declaration.width_ != declaration_->width_)
            throw std::logic_error("Node-local route reuse changed its original admission or capture identity");
    }

    PhysicalMemoryPlan MoEOverlayNodeLocalRouteExchange::StorageDeclaration::bom(
        PhysicalMemoryResource host, PhysicalMemoryResource root_gpu) const
    {
        if (host.world_rank != root_gpu.world_rank || !host.device.is_cpu() || root_gpu.device != root_)
            throw std::invalid_argument("Node-local route storage BOM changed original host/root resource");
        const std::array requests{MappedHostTransferArena::AllocationRequest{mapping_bytes_, hostPageBytes()}};
        PhysicalMemoryPlanBuilder result;
        result.add(host, PhysicalMemoryOwner::ActivationTransportStaging, MappedHostTransferArena::backingBytes(requests));
        result.add(root_gpu, PhysicalMemoryOwner::ActivationTransportStaging,
            routeRootWorkspace(root_bytes_).total_bytes_with_alignment());
        return result.build();
    }

    MoEOverlayNodeLocalRouteExchange::~MoEOverlayNodeLocalRouteExchange()
    {
        abortForShutdown();
        // The owning orchestrator drains retained graphs before destruction;
        // release graph-private root VRAM before unregistering shared pages.
        root_lease_.reset();
        root_workspace_.reset();
        root_staging_.reset();
        direct_p2p_peer_dense_payload_bufs_.clear();
        direct_p2p_peer_mailbox_bufs_.clear();
        direct_p2p_root_mailbox_buf_.reset();
        // MappedHostTransferRegion owns the backend mapping lifetime.  Reset it
        // only after retained graph owners and root DMA scratch have gone away;
        // this keeps every captured alias valid until the graph teardown edge.
        mapped_region_.reset();
    }

    MoEOverlayNodeLocalRouteExchange::StorageLayout
    MoEOverlayNodeLocalRouteExchange::storageLayout(std::size_t participants, std::uint32_t max_rows,
        std::uint32_t top_k, std::uint32_t d_model)
    {
        if (participants < 2 || participants - 1 > std::numeric_limits<std::uint32_t>::max() ||
            !max_rows || !top_k || !d_model)
            throw std::invalid_argument("Node-local route storage requires positive physical geometry");
        const auto wide_capacity = std::uint64_t(max_rows) * top_k;
        if (wide_capacity > std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("Node-local route slot geometry exceeds the native ABI");
        const auto route_capacity = static_cast<std::uint32_t>(wide_capacity);
        std::vector<LaneLayout> layouts;
        layouts.reserve(participants - 1u);
        std::size_t cursor = 0u;
        const std::size_t slot_epoch_bytes = checkedMultiply(
            static_cast<std::size_t>(route_capacity),
            sizeof(std::uint64_t),
            "slot-epoch bytes");
        const std::size_t route_elements = checkedMultiply(
            static_cast<std::size_t>(route_capacity),
            static_cast<std::size_t>(d_model),
            "payload elements");
        const std::size_t payload_bytes = checkedMultiply(
            route_elements, sizeof(float), "payload bytes");
        const std::size_t shared_elements = checkedMultiply(
            static_cast<std::size_t>(max_rows),
            static_cast<std::size_t>(d_model),
            "shared payload elements");
        const std::size_t shared_payload_bytes = checkedMultiply(
            shared_elements, sizeof(float), "shared payload bytes");

        for (std::size_t lane_index = 0; lane_index + 1 < participants; ++lane_index)
        {
            cursor = checkedAlignUp(cursor, hostPageBytes());
            LaneLayout layout;
            layout.control_offset = cursor;
            cursor = checkedAdd(
                cursor, sizeof(MoENodeLocalRouteLaneControl),
                "control layout");
            cursor = checkedAlignUp(cursor, kCacheLineBytes);
            layout.slot_epochs_offset = cursor;
            cursor = checkedAdd(
                cursor, slot_epoch_bytes, "slot-epoch layout");
            cursor = checkedAlignUp(cursor, hostPageBytes());
            layout.payload_offset = cursor;
            cursor = checkedAdd(cursor, payload_bytes, "payload layout");
            cursor = checkedAlignUp(cursor, hostPageBytes());
            layout.shared_payload_offset = cursor;
            cursor = checkedAdd(cursor, shared_payload_bytes, "shared payload layout");
            layout.root_staging_offset = checkedMultiply(
                layouts.size(), payload_bytes, "root staging offset");
            layouts.push_back(layout);
        }

        /*
         * Route publication is many producers to one root; continuation
         * publication is the inverse. Keep a single dense payload bank and one
         * cache-line acknowledgement per non-root endpoint so the root performs
         * exactly one D2H transfer regardless of LocalTP degree. The root may
         * overwrite that bank only after every peer has acknowledged the prior
         * epoch on device.
         */
        cursor = checkedAlignUp(cursor, hostPageBytes());
        const std::size_t dense_control_offset = cursor;
        cursor = checkedAdd(
            cursor,
            sizeof(MoENodeLocalDensePublicationControl),
            "dense publication control");
        cursor = checkedAlignUp(cursor, kCacheLineBytes);
        const std::size_t dense_peers_offset = cursor;
        const std::size_t dense_peers_bytes = checkedMultiply(
            layouts.size(),
            sizeof(MoENodeLocalDensePublicationPeer),
            "dense publication peer acknowledgements");
        cursor = checkedAdd(
            cursor, dense_peers_bytes, "dense publication peer layout");
        cursor = checkedAlignUp(cursor, hostPageBytes());
        const std::size_t dense_payload_offset = cursor;
        const std::size_t dense_element_capacity = checkedMultiply(
            static_cast<std::size_t>(max_rows),
            static_cast<std::size_t>(d_model),
            "dense publication elements");
        const std::size_t dense_payload_bytes = checkedMultiply(
            dense_element_capacity,
            sizeof(float),
            "dense publication payload bytes");
        cursor = checkedAdd(
            cursor, dense_payload_bytes, "dense publication payload layout");
        const std::size_t mapping_bytes = checkedAlignUp(cursor, hostPageBytes());

        std::size_t root_cursor = checkedMultiply(payload_bytes, layouts.size(), "root staging bytes");
        for (auto &layout : layouts)
        {
            root_cursor = checkedAlignUp(root_cursor, kCacheLineBytes);
            layout.root_shared_staging_offset = root_cursor;
            root_cursor = checkedAdd(root_cursor, shared_payload_bytes, "root shared staging bytes");
        }
        const auto root_bytes = root_cursor;
        return {std::move(layouts), route_capacity, mapping_bytes, root_bytes,
            dense_control_offset, dense_peers_offset, dense_payload_offset, dense_element_capacity,
            dense_payload_bytes};
    }

    void MoEOverlayNodeLocalRouteExchange::materialize(
        std::vector<MoENodeLocalRouteEndpoint> endpoints,
        int root_participant,
        std::uint32_t max_rows,
        std::uint32_t top_k,
        std::uint32_t d_model)
    {
        if (root_participant < 0 || max_rows == 0u || top_k == 0u ||
            d_model == 0u)
        {
            throw std::invalid_argument(
                "node-local route exchange materialization requires positive topology and geometry");
        }
        const std::uint64_t route_capacity_64 =
            static_cast<std::uint64_t>(max_rows) *
            static_cast<std::uint64_t>(top_k);
        if (route_capacity_64 == 0u ||
            route_capacity_64 > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::overflow_error(
                "node-local route exchange route capacity exceeds uint32_t");
        }
        const auto route_capacity =
            static_cast<std::uint32_t>(route_capacity_64);

        std::sort(
            endpoints.begin(), endpoints.end(),
            [](const auto &left, const auto &right)
            {
                return left.participant_id < right.participant_id;
            });
        if (endpoints.size() != config_.devices.size())
        {
            throw std::invalid_argument(
                "node-local route exchange endpoint count differs from its configured device set");
        }

        std::unordered_set<int> participant_ids;
        std::unordered_set<std::string> endpoint_devices;
        bool root_identity_seen = false;
        for (const auto &endpoint : endpoints)
        {
            if (endpoint.participant_id < 0 || !endpoint.device.is_gpu() ||
                !participant_ids.insert(endpoint.participant_id).second ||
                !endpoint_devices.insert(deviceKey(endpoint.device)).second)
            {
                throw std::invalid_argument(
                    "node-local route exchange endpoints require unique non-negative participants and GPUs");
            }
            const bool configured_device = std::find(
                config_.devices.begin(), config_.devices.end(),
                endpoint.device) != config_.devices.end();
            if (!configured_device)
            {
                throw std::invalid_argument(
                    "node-local route exchange endpoint is outside its configured device set: " +
                    endpoint.device.toString());
            }
            if (endpoint.participant_id == root_participant)
            {
                root_identity_seen = endpoint.device == config_.root_device;
            }
        }
        if (!root_identity_seen)
        {
            throw std::invalid_argument(
                "node-local route exchange logical root does not name the configured root device");
        }

        std::lock_guard lock(mutex_);
        if (materialized_)
        {
            if (!sameEndpoints(endpoints_, endpoints) ||
                root_participant_ != root_participant ||
                route_capacity_ != route_capacity || max_rows_ != max_rows ||
                d_model_ != d_model)
            {
                throw std::logic_error(
                    "node-local route exchange cannot change topology or capacity after materialization");
            }
            return;
        }

        const auto geometry = storageLayout(endpoints.size(), max_rows, top_k, d_model);
        auto layouts = geometry.lanes;
        std::size_t lane_index = 0;
        for (const auto& endpoint : endpoints) if (endpoint.participant_id != root_participant) {
            layouts[lane_index].producer_device = endpoint.device;
            layouts[lane_index++].producer_participant = endpoint.participant_id;
        }
        const auto mapping_bytes = geometry.mapping_bytes;
        const auto dense_control_offset = geometry.dense_control;
        const auto dense_peers_offset = geometry.dense_peers;
        const auto dense_payload_offset = geometry.dense_payload;
        const auto dense_element_capacity = geometry.dense_elements;
        const auto dense_payload_bytes = geometry.dense_payload_bytes;
        if (ownership_ == StorageOwnership::OriginalAdmitted && !declaration_)
            throw std::logic_error("Admitted route storage lost its immutable declaration");
        if (declaration_ && (declaration_->rows_ != max_rows || declaration_->top_k_ != top_k ||
            declaration_->width_ != d_model || declaration_->mapping_bytes_ != mapping_bytes))
            throw std::logic_error("Node-local route materialization changed its admitted graph geometry");
        /*
         * TransferEngine is the sole mapped-memory authority.  In a
         * same-family node-local topology it allocates one backend-owned
         * portable region (hipHostMallocPortable/cudaHostAllocPortable) and
         * resolves an alias for every endpoint.  Mixed-family topologies keep
         * the explicit external-registration contract inside TransferEngine;
         * this owner must not recreate either policy with a private mmap.
         */
        // Determine direct GPU-to-GPU P2P eligibility BEFORE allocating Root
        // VRAM so ROCm allocates L2-uncached peer-coherent VRAM when any peer
        // writes directly over PCIe BAR (on gfx906 PCIe peer writes do not
        // invalidate Root's L2 cache, mirroring ROCmPeerPushResources).
        std::size_t direct_p2p_lane_count = 0u;
        std::size_t direct_p2p_from_root_count = 0u;
        for (auto &layout : layouts)
        {
            if (layout.producer_device.type == config_.root_device.type &&
                DeviceManager::instance()
                    .peerAccessAvailable(layout.producer_device, config_.root_device)
                    .value_or(false) &&
                GPUExpertTransfer::prepareDirectPeerAccess(
                    /*source=*/config_.root_device,
                    /*destination=*/layout.producer_device))
            {
                layout.direct_p2p_to_root = true;
                ++direct_p2p_lane_count;
            }
            if (layout.producer_device.type == config_.root_device.type &&
                DeviceManager::instance()
                    .peerAccessAvailable(config_.root_device, layout.producer_device)
                    .value_or(false) &&
                GPUExpertTransfer::prepareDirectPeerAccess(
                    /*source=*/layout.producer_device,
                    /*destination=*/config_.root_device))
            {
                ++direct_p2p_from_root_count;
            }
        }
        const bool any_peer_direct_p2p = direct_p2p_lane_count > 0u;
        const bool all_peers_direct_p2p =
            !layouts.empty() && direct_p2p_lane_count == layouts.size();
        const bool all_peers_direct_p2p_from_root =
            !layouts.empty() && direct_p2p_from_root_count == layouts.size();

        TransferEngine transfer_engine;
        std::shared_ptr<MappedHostTransferRegion> region;
        std::shared_ptr<DeviceTransferBuffer> root_staging;
        const auto root_staging_bytes = geometry.root_bytes;
        std::unique_ptr<DeviceWorkspaceManager> workspace;
        std::shared_ptr<const WorkspaceBufferLease> lease;
        if (ownership_ == StorageOwnership::OriginalAdmitted) {
            // Source workers are authenticated before either native allocation.
            std::vector<PreparedGPUContextUsePermit> originals;
            for (const auto device : config_.devices)
                originals.push_back(GPUDeviceContextPool::instance().retainExistingPreparedContext(device, memory_));
            const std::array requests{MappedHostTransferArena::AllocationRequest{mapping_bytes, hostPageBytes()}};
            auto arena = transfer_engine.createMappedHostArena(config_.devices, memory_, requests);
            region = arena->allocate(mapping_bytes, hostPageBytes());
            arena->requireDeclarationConsumed();
            const auto schema = routeRootWorkspace(root_staging_bytes);
            workspace = std::make_unique<DeviceWorkspaceManager>(config_.root_device,
                schema.total_bytes_with_alignment(), memory_, PhysicalMemoryOwner::ActivationTransportStaging);
            if (any_peer_direct_p2p)
                workspace->setMemoryCoherence(DeviceWorkspaceManager::MemoryCoherence::PeerCoherent);
            if (!workspace->allocate(schema))
                throw std::runtime_error("Node-local route could not materialize its admitted original root workspace");
            lease = workspace->retainBuffer("node_local_route_root", 0, root_staging_bytes);
        } else {
            // This private constructor is reachable only from the explicit test friend.
            region = transfer_engine.allocateMappedHostRegion(mapping_bytes, config_.devices);
            root_staging = transfer_engine.allocateDeviceTransferBuffer(
                root_staging_bytes, config_.root_device, /*peer_coherent=*/any_peer_direct_p2p);
        }
        if (!region || !region->isBound() || (!lease && (!root_staging || !root_staging->isBound())))
            throw std::runtime_error("Node-local route exchange failed to bind its declared storage");

        std::shared_ptr<DeviceTransferBuffer> root_p2p_mailbox_buf;
        std::size_t root_p2p_peer_ptrs_offset = 0u;
        std::size_t root_p2p_peer_dense_ptrs_offset = 0u;
        std::size_t root_p2p_scratch_offset = 0u;
        std::vector<std::shared_ptr<DeviceTransferBuffer>> peer_p2p_mailbox_bufs;
        std::vector<std::shared_ptr<DeviceTransferBuffer>> peer_p2p_dense_payload_bufs;
        if (all_peers_direct_p2p && all_peers_direct_p2p_from_root && !layouts.empty())
        {
            const std::size_t peer_count = layouts.size();
            const std::size_t root_slots_bytes =
                peer_count * sizeof(MoENodeLocalDirectP2PRootMailboxSlot);
            root_p2p_peer_ptrs_offset = checkedAlignUp(root_slots_bytes, 64u);
            const std::size_t root_peer_ptrs_bytes =
                peer_count * sizeof(MoENodeLocalDirectP2PPeerMailbox *);
            root_p2p_peer_dense_ptrs_offset =
                checkedAlignUp(root_p2p_peer_ptrs_offset + root_peer_ptrs_bytes, 64u);
            const std::size_t root_peer_dense_ptrs_bytes =
                peer_count * sizeof(float *);
            root_p2p_scratch_offset =
                checkedAlignUp(root_p2p_peer_dense_ptrs_offset + root_peer_dense_ptrs_bytes, 64u);
            const std::size_t root_scratch_bytes =
                (1u + 2u * peer_count) * sizeof(std::uint64_t);
            const std::size_t total_root_mailbox_bytes =
                checkedAlignUp(root_p2p_scratch_offset + root_scratch_bytes, 64u);
            root_p2p_mailbox_buf = transfer_engine.allocateDeviceTransferBuffer(
                total_root_mailbox_bytes, config_.root_device, /*peer_coherent=*/true);
            peer_p2p_mailbox_bufs.reserve(peer_count);
            if (config_.root_device.is_rocm())
                peer_p2p_dense_payload_bufs.reserve(peer_count);
            for (const auto &layout : layouts)
            {
                auto peer_buf = transfer_engine.allocateDeviceTransferBuffer(
                    sizeof(MoENodeLocalDirectP2PPeerMailbox),
                    layout.producer_device,
                    /*peer_coherent=*/true);
                if (!peer_buf || !peer_buf->isBound())
                {
                    throw std::runtime_error(
                        "Node-local route exchange failed to bind peer direct-P2P VRAM mailbox for " +
                        layout.producer_device.toString());
                }
                peer_p2p_mailbox_bufs.push_back(std::move(peer_buf));
                if (config_.root_device.is_rocm())
                {
                    auto dense_buf = transfer_engine.allocateDeviceTransferBuffer(
                        dense_payload_bytes,
                        layout.producer_device,
                        /*peer_coherent=*/true);
                    if (!dense_buf || !dense_buf->isBound())
                    {
                        throw std::runtime_error(
                            "Node-local route exchange failed to bind peer direct-P2P dense VRAM payload for " +
                            layout.producer_device.toString());
                    }
                    peer_p2p_dense_payload_bufs.push_back(std::move(dense_buf));
                }
            }
            if (!root_p2p_mailbox_buf || !root_p2p_mailbox_buf->isBound())
            {
                throw std::runtime_error(
                    "Node-local route exchange failed to bind root direct-P2P VRAM mailbox");
            }
        }

        for (const auto &layout : layouts)
        {
            auto *const control = static_cast<MoENodeLocalRouteLaneControl *>(
                region->mutableHostData(layout.control_offset));
            *control = MoENodeLocalRouteLaneControl{
                .producer_participant = layout.producer_participant,
                .root_participant = root_participant,
                .route_capacity = route_capacity,
                .d_model = d_model,
            };
        }

        auto *const dense_control =
            static_cast<MoENodeLocalDensePublicationControl *>(
                region->mutableHostData(dense_control_offset));
        *dense_control = MoENodeLocalDensePublicationControl{
            .peer_count = static_cast<std::uint32_t>(layouts.size()),
            .d_model = d_model,
            .element_capacity = dense_element_capacity,
        };
        for (std::size_t peer_index = 0u;
             peer_index < layouts.size();
             ++peer_index)
        {
            auto *const peer =
                static_cast<MoENodeLocalDensePublicationPeer *>(
                    region->mutableHostData(
                        dense_peers_offset +
                        peer_index *
                            sizeof(MoENodeLocalDensePublicationPeer)));
            *peer = MoENodeLocalDensePublicationPeer{
                .participant_id = layouts[peer_index].producer_participant,
            };
        }

        endpoints_ = std::move(endpoints);
        lanes_ = std::move(layouts);
        root_participant_ = root_participant;
        route_capacity_ = route_capacity;
        max_rows_ = max_rows;
        d_model_ = d_model;
        mapping_bytes_ = mapping_bytes;
        dense_publication_control_offset_ = dense_control_offset;
        dense_publication_peers_offset_ = dense_peers_offset;
        dense_publication_payload_offset_ = dense_payload_offset;
        dense_publication_element_capacity_ = dense_element_capacity;
        mapped_region_ = std::move(region);
        root_staging_ = std::move(root_staging);
        root_workspace_ = std::move(workspace);
        root_lease_ = std::move(lease);
        direct_p2p_root_mailbox_buf_ = std::move(root_p2p_mailbox_buf);
        direct_p2p_root_peer_ptrs_offset_ = root_p2p_peer_ptrs_offset;
        direct_p2p_root_peer_dense_ptrs_offset_ = root_p2p_peer_dense_ptrs_offset;
        direct_p2p_root_scratch_offset_ = root_p2p_scratch_offset;
        direct_p2p_root_mailbox_initialized_ = false;
        direct_p2p_peer_mailbox_bufs_ = std::move(peer_p2p_mailbox_bufs);
        direct_p2p_peer_dense_payload_bufs_ = std::move(peer_p2p_dense_payload_bufs);
        direct_p2p_peer_mailbox_initialized_.assign(direct_p2p_peer_mailbox_bufs_.size(), false);
        all_peers_direct_p2p_ = all_peers_direct_p2p;
        all_peers_direct_p2p_from_root_ = all_peers_direct_p2p_from_root;
        materialized_ = true;

        PerfStatsCollector::addCounter(
            "moe_overlay",
            "node_local_sparse_route_exchange_bytes",
            static_cast<double>(mapping_bytes_),
            "graph_build",
            config_.root_device.toString(),
            {{"identity", config_.identity},
             {"participants", std::to_string(endpoints_.size())},
             {"peer_lanes", std::to_string(lanes_.size())},
             {"direct_p2p_lanes", std::to_string(direct_p2p_lane_count)},
             {"route_capacity", std::to_string(route_capacity_)},
             {"d_model", std::to_string(d_model_)},
             {"root_staging_bytes",
              std::to_string(root_staging_bytes)},
             {"dense_publication_bytes",
              std::to_string(dense_payload_bytes)}});
    }

    bool MoEOverlayNodeLocalRouteExchange::materialized() const noexcept
    {
        std::lock_guard lock(mutex_);
        return materialized_;
    }

    bool MoEOverlayNodeLocalRouteExchange::allPeersDirectP2P() const noexcept
    {
        std::lock_guard lock(mutex_);
        return materialized_ && all_peers_direct_p2p_;
    }

    bool MoEOverlayNodeLocalRouteExchange::allPeersDirectP2PFromRoot() const noexcept
    {
        std::lock_guard lock(mutex_);
        return materialized_ && all_peers_direct_p2p_from_root_;
    }

    void MoEOverlayNodeLocalRouteExchange::ensureDirectP2PMailboxInitialized(
        DeviceId device, void *stream)
    {
        std::lock_guard lock(mutex_);
        if (!materialized_ || !direct_p2p_root_mailbox_buf_ ||
            direct_p2p_peer_mailbox_bufs_.size() != lanes_.size())
        {
            throw std::logic_error(
                "Direct-P2P VRAM mailbox requested without materialized bidirectional P2P exchange");
        }
        if (device == config_.root_device)
        {
            if (direct_p2p_root_mailbox_initialized_)
                return;
            std::vector<std::byte> init_bytes(
                direct_p2p_root_mailbox_buf_->sizeBytes(), std::byte{0});
            auto *const ptr_table = reinterpret_cast<MoENodeLocalDirectP2PPeerMailbox **>(
                init_bytes.data() + direct_p2p_root_peer_ptrs_offset_);
            for (std::size_t p = 0u; p < direct_p2p_peer_mailbox_bufs_.size(); ++p)
            {
                ptr_table[p] = static_cast<MoENodeLocalDirectP2PPeerMailbox *>(
                    direct_p2p_peer_mailbox_bufs_[p]->mutableDeviceData(0u));
            }
            if (direct_p2p_peer_dense_payload_bufs_.size() == lanes_.size())
            {
                auto *const dense_ptr_table = reinterpret_cast<float **>(
                    init_bytes.data() + direct_p2p_root_peer_dense_ptrs_offset_);
                for (std::size_t p = 0u; p < direct_p2p_peer_dense_payload_bufs_.size(); ++p)
                {
                    dense_ptr_table[p] = static_cast<float *>(
                        direct_p2p_peer_dense_payload_bufs_[p]->mutableDeviceData(0u));
                }
            }
            TransferEngine::instance().initializeDeviceMetadata(
                *direct_p2p_root_mailbox_buf_, 0u, init_bytes, stream);
            direct_p2p_root_mailbox_initialized_ = true;
            return;
        }
        for (std::size_t p = 0u; p < lanes_.size(); ++p)
        {
            if (lanes_[p].producer_device == device)
            {
                if (direct_p2p_peer_mailbox_initialized_[p])
                    return;
                std::array<std::byte, sizeof(MoENodeLocalDirectP2PPeerMailbox)> zeros{};
                TransferEngine::instance().initializeDeviceMetadata(
                    *direct_p2p_peer_mailbox_bufs_[p], 0u, zeros, stream);
                direct_p2p_peer_mailbox_initialized_[p] = true;
                return;
            }
        }
        throw std::logic_error(
            "Direct-P2P VRAM mailbox initialization requested for unknown endpoint " +
            device.toString());
    }

    int MoEOverlayNodeLocalRouteExchange::rootParticipant() const noexcept
    {
        std::lock_guard lock(mutex_);
        return root_participant_;
    }

    std::uint32_t MoEOverlayNodeLocalRouteExchange::routeCapacity() const noexcept
    {
        std::lock_guard lock(mutex_);
        return route_capacity_;
    }

    std::uint32_t MoEOverlayNodeLocalRouteExchange::dModel() const noexcept
    {
        std::lock_guard lock(mutex_);
        return d_model_;
    }

    std::uint32_t MoEOverlayNodeLocalRouteExchange::maxRows() const noexcept
    {
        std::lock_guard lock(mutex_);
        return max_rows_;
    }

    MoENodeLocalRoutePeerDeviceBinding
    MoEOverlayNodeLocalRouteExchange::bindingLocked(
        const LaneLayout &lane,
        DeviceId alias_device) const
    {
        if (!materialized_ || !mapped_region_ ||
            !mapped_region_->hasDevice(alias_device))
        {
            throw std::logic_error(
                "node-local route exchange binding requested before complete materialization");
        }
        auto *const mapped_route_payload = static_cast<float *>(
            mapped_region_->deviceAlias(
                alias_device, lane.payload_offset));
        auto *const mapped_shared_payload = static_cast<float *>(
            mapped_region_->deviceAlias(
                alias_device, lane.shared_payload_offset));
        float *root_vram_payload = nullptr;
        float *root_vram_shared_payload = nullptr;
        if (alias_device == config_.root_device || lane.direct_p2p_to_root)
        {
            if (!root_lease_ && (!root_staging_ || !root_staging_->isBound()))
            {
                throw std::logic_error(
                    "node-local route exchange root scratch is unavailable");
            }
            root_vram_payload = static_cast<float *>(
                root_lease_ ? root_lease_->data(lane.root_staging_offset) :
                    root_staging_->mutableDeviceData(lane.root_staging_offset));
            root_vram_shared_payload = static_cast<float *>(
                root_lease_ ? root_lease_->data(lane.root_shared_staging_offset) :
                    root_staging_->mutableDeviceData(lane.root_shared_staging_offset));
        }
        float *route_payload = nullptr;
        const float *effective_mapped_payload = mapped_route_payload;
        float *shared_payload = mapped_shared_payload;
        const float *effective_mapped_shared_payload = mapped_shared_payload;
        if (lane.direct_p2p_to_root)
        {
            // Peer writes sparse live rows and shared-expert partials directly into
            // Root's admitted peer-coherent VRAM slices over direct GPU P2P, avoiding
            // any Host RAM bounce. On Root, mapped_* aliases the local VRAM slices so
            // staging skips the lane and fold/shared-reduce read local VRAM via L1-bypassing loads.
            route_payload = root_vram_payload;
            shared_payload = root_vram_shared_payload;
            if (alias_device == config_.root_device)
            {
                effective_mapped_payload = root_vram_payload;
                effective_mapped_shared_payload = root_vram_shared_payload;
            }
        }
        else if (alias_device == config_.root_device)
        {
            route_payload = root_vram_payload;
        }
        else
        {
            route_payload = mapped_route_payload;
        }
        return MoENodeLocalRoutePeerDeviceBinding{
            .control = static_cast<MoENodeLocalRouteLaneControl *>(
                mapped_region_->deviceAlias(
                    alias_device, lane.control_offset)),
            .slot_epochs = static_cast<std::uint64_t *>(
                mapped_region_->deviceAlias(
                    alias_device, lane.slot_epochs_offset)),
            .route_payload = route_payload,
            .mapped_route_payload = effective_mapped_payload,
            .producer_participant = lane.producer_participant,
            .route_capacity = route_capacity_,
            .d_model = d_model_,
            .shared_payload = shared_payload,
            .mapped_shared_payload = effective_mapped_shared_payload,
        };
    }

    MoENodeLocalRoutePeerDeviceBinding
    MoEOverlayNodeLocalRouteExchange::producerBinding(
        DeviceId producer_device) const
    {
        std::lock_guard lock(mutex_);
        const auto lane = std::find_if(
            lanes_.begin(), lanes_.end(),
            [&](const LaneLayout &candidate)
            {
                return candidate.producer_device == producer_device;
            });
        if (lane == lanes_.end())
        {
            throw std::logic_error(
                "node-local route exchange has no producer lane for " +
                producer_device.toString());
        }
        return bindingLocked(*lane, producer_device);
    }

    std::vector<MoENodeLocalRoutePeerDeviceBinding>
    MoEOverlayNodeLocalRouteExchange::rootPeerBindings(
        DeviceId root_device) const
    {
        std::lock_guard lock(mutex_);
        if (root_device != config_.root_device)
        {
            throw std::logic_error(
                "node-local route exchange root binding requested from " +
                root_device.toString() + " instead of " +
                config_.root_device.toString());
        }
        std::vector<MoENodeLocalRoutePeerDeviceBinding> result;
        result.reserve(lanes_.size());
        for (const auto &lane : lanes_)
            result.push_back(bindingLocked(lane, root_device));
        std::sort(
            result.begin(), result.end(),
            [](const auto &left, const auto &right)
            {
                return left.producer_participant < right.producer_participant;
            });
        return result;
    }

    MoENodeLocalDensePublicationDeviceBinding
    MoEOverlayNodeLocalRouteExchange::densePublicationBinding(
        DeviceId device) const
    {
        std::lock_guard lock(mutex_);
        if (!materialized_ || !mapped_region_ ||
            !mapped_region_->hasDevice(device))
        {
            throw std::logic_error(
                "dense continuation publication binding requested before complete materialization");
        }

        const auto endpoint = std::find_if(
            endpoints_.begin(), endpoints_.end(),
            [device](const MoENodeLocalRouteEndpoint &candidate)
            {
                return candidate.device == device;
            });
        if (endpoint == endpoints_.end())
        {
            throw std::logic_error(
                "dense continuation publication has no endpoint for " +
                device.toString());
        }

        auto *const peers =
            static_cast<MoENodeLocalDensePublicationPeer *>(
                mapped_region_->deviceAlias(
                    device, dense_publication_peers_offset_));
        MoENodeLocalDensePublicationPeer *local_peer = nullptr;
        std::size_t peer_index = 0u;
        const bool is_root = device == config_.root_device;
        if (!is_root)
        {
            const auto lane = std::find_if(
                lanes_.begin(), lanes_.end(),
                [device](const LaneLayout &candidate)
                {
                    return candidate.producer_device == device;
                });
            if (lane == lanes_.end())
            {
                throw std::logic_error(
                    "dense continuation publication peer has no acknowledgement lane");
            }
            peer_index = static_cast<std::size_t>(
                std::distance(lanes_.begin(), lane));
            local_peer = peers + peer_index;
        }

        MoENodeLocalDirectP2PRootMailboxSlot *p2p_root_mb = nullptr;
        MoENodeLocalDirectP2PPeerMailbox *p2p_peer_mb = nullptr;
        MoENodeLocalDirectP2PPeerMailbox *const *p2p_peer_mbs = nullptr;
        std::uint64_t *p2p_root_scratch = nullptr;
        float *dense_payload_ptr = static_cast<float *>(
            mapped_region_->deviceAlias(
                device, dense_publication_payload_offset_));
        if (direct_p2p_root_mailbox_buf_ &&
            direct_p2p_peer_mailbox_bufs_.size() == lanes_.size())
        {
            auto *const all_root_slots =
                static_cast<MoENodeLocalDirectP2PRootMailboxSlot *>(
                    direct_p2p_root_mailbox_buf_->mutableDeviceData(0u));
            if (is_root)
            {
                p2p_root_mb = all_root_slots;
                p2p_peer_mbs =
                    static_cast<MoENodeLocalDirectP2PPeerMailbox *const *>(
                        direct_p2p_root_mailbox_buf_->deviceData(
                            direct_p2p_root_peer_ptrs_offset_));
                p2p_root_scratch = static_cast<std::uint64_t *>(
                    direct_p2p_root_mailbox_buf_->mutableDeviceData(
                        direct_p2p_root_scratch_offset_));
            }
            else
            {
                p2p_root_mb = all_root_slots + peer_index;
                p2p_peer_mb = static_cast<MoENodeLocalDirectP2PPeerMailbox *>(
                    direct_p2p_peer_mailbox_bufs_[peer_index]->mutableDeviceData(0u));
                if (direct_p2p_peer_dense_payload_bufs_.size() == lanes_.size())
                {
                    // ROCm direct-P2P PeerPush: Root pushes directly into each peer's own
                    // local PeerCoherent VRAM so peers read local HBM2 with zero Host-RAM
                    // bounce and zero remote PCIe BAR reads.
                    dense_payload_ptr = static_cast<float *>(
                        direct_p2p_peer_dense_payload_bufs_[peer_index]->mutableDeviceData(0u));
                }
            }
        }

        MoENodeLocalDensePublicationDeviceBinding binding{
            .control =
                static_cast<MoENodeLocalDensePublicationControl *>(
                    mapped_region_->deviceAlias(
                        device, dense_publication_control_offset_)),
            .peers = peers,
            .local_peer = local_peer,
            .payload = dense_payload_ptr,
            .participant_id = endpoint->participant_id,
            .root_participant = root_participant_,
            .peer_count = static_cast<std::uint32_t>(lanes_.size()),
            .element_capacity = dense_publication_element_capacity_,
            .role = is_root
                        ? MoENodeLocalDensePublicationRole::RootProducer
                        : MoENodeLocalDensePublicationRole::PeerConsumer,
            .direct_p2p_root_mailbox = p2p_root_mb,
            .direct_p2p_peer_mailbox = p2p_peer_mb,
            .direct_p2p_peer_mailboxes = p2p_peer_mbs,
            .direct_p2p_root_scratch = p2p_root_scratch,
        };
        if (!binding.valid())
        {
            throw std::logic_error(
                "dense continuation publication produced an incomplete device binding");
        }
        return binding;
    }

    float *const *
    MoEOverlayNodeLocalRouteExchange::directP2PPeerDensePayloads(
        DeviceId device) const
    {
        std::lock_guard lock(mutex_);
        if (!materialized_ || device != config_.root_device ||
            !direct_p2p_root_mailbox_buf_ ||
            direct_p2p_peer_dense_payload_bufs_.size() != lanes_.size() ||
            lanes_.empty())
        {
            return nullptr;
        }
        return static_cast<float *const *>(
            direct_p2p_root_mailbox_buf_->deviceData(
                direct_p2p_root_peer_dense_ptrs_offset_));
    }

    std::shared_ptr<const MappedHostTransferRegion>
    MoEOverlayNodeLocalRouteExchange::mappedRegion() const
    {
        std::lock_guard lock(mutex_);
        if (!materialized_ || !mapped_region_)
        {
            throw std::logic_error(
                "node-local exchange mapped region requested before materialization");
        }
        return mapped_region_;
    }

    std::size_t
    MoEOverlayNodeLocalRouteExchange::densePublicationPayloadOffset() const
    {
        std::lock_guard lock(mutex_);
        if (!materialized_)
        {
            throw std::logic_error(
                "dense publication payload offset requested before materialization");
        }
        return dense_publication_payload_offset_;
    }

    std::size_t
    MoEOverlayNodeLocalRouteExchange::densePublicationElementCapacity() const
    {
        std::lock_guard lock(mutex_);
        return dense_publication_element_capacity_;
    }

    std::vector<MoENodeLocalRouteEndpoint>
    MoEOverlayNodeLocalRouteExchange::endpoints() const
    {
        std::lock_guard lock(mutex_);
        return endpoints_;
    }

    std::string MoEOverlayNodeLocalRouteExchange::diagnostics() const
    {
        std::lock_guard lock(mutex_);
        std::ostringstream out;
        out << "identity=" << config_.identity
            << " root_device=" << config_.root_device.toString()
            << " root_participant=" << root_participant_
            << " materialized=" << (materialized_ ? "true" : "false")
            << " direct_p2p=" << (all_peers_direct_p2p_ ? "true" : "false")
            << " route_capacity=" << route_capacity_
            << " max_rows=" << max_rows_
            << " d_model=" << d_model_
            << " mapping_bytes=" << mapping_bytes_
            << " root_staging_bytes="
            << (root_lease_ ? root_lease_->sizeBytes() : (root_staging_ ? root_staging_->sizeBytes() : 0u))
            << " dense_publication_elements="
            << dense_publication_element_capacity_
            << " endpoints=[";
        for (std::size_t index = 0u; index < endpoints_.size(); ++index)
        {
            if (index != 0u)
                out << ',';
            out << endpoints_[index].participant_id << '@'
                << endpoints_[index].device.toString();
        }
        out << ']';
        return out.str();
    }

    void MoEOverlayNodeLocalRouteExchange::abortForShutdown() noexcept
    {
        try
        {
            std::lock_guard lock(mutex_);
            if (!materialized_ || !mapped_region_)
                return;
            for (const auto &lane : lanes_)
            {
                auto *const control =
                    static_cast<MoENodeLocalRouteLaneControl *>(
                        mapped_region_->mutableHostData(
                            lane.control_offset));
                if (!control)
                    continue;

                // Publish semantic failure before the terminal epochs. A
                // waiting device that observes either order still rechecks the
                // state/code and exits without consuming payload bytes.
                std::atomic_ref<std::uint32_t>(control->code).store(
                    static_cast<std::uint32_t>(
                        MoENodeLocalRouteExchangeCode::PeerAborted),
                    std::memory_order_release);
                std::atomic_ref<std::uint32_t>(control->state).store(
                    static_cast<std::uint32_t>(
                        MoENodeLocalRouteExchangeState::Aborted),
                    std::memory_order_release);
                std::atomic_ref<std::uint64_t>(control->produced_epoch).store(
                    kMoENodeLocalRouteExchangeAbortEpoch,
                    std::memory_order_release);
                std::atomic_ref<std::uint64_t>(control->consumed_epoch).store(
                    kMoENodeLocalRouteExchangeAbortEpoch,
                    std::memory_order_release);
            }

            auto *const dense_control =
                static_cast<MoENodeLocalDensePublicationControl *>(
                    mapped_region_->mutableHostData(
                        dense_publication_control_offset_));
            std::atomic_ref<std::uint32_t>(dense_control->code).store(
                static_cast<std::uint32_t>(
                    MoENodeLocalDensePublicationCode::PeerAborted),
                std::memory_order_release);
            std::atomic_ref<std::uint32_t>(dense_control->state).store(
                static_cast<std::uint32_t>(
                    MoENodeLocalDensePublicationState::Aborted),
                std::memory_order_release);
            std::atomic_ref<std::uint64_t>(dense_control->produced_epoch).store(
                kMoENodeLocalRouteExchangeAbortEpoch,
                std::memory_order_release);
            for (std::size_t peer_index = 0u;
                 peer_index < lanes_.size();
                 ++peer_index)
            {
                auto *const peer =
                    static_cast<MoENodeLocalDensePublicationPeer *>(
                        mapped_region_->mutableHostData(
                            dense_publication_peers_offset_ +
                            peer_index *
                                sizeof(MoENodeLocalDensePublicationPeer)));
                std::atomic_ref<std::uint32_t>(peer->state).store(
                    static_cast<std::uint32_t>(
                        MoENodeLocalDensePublicationState::Aborted),
                    std::memory_order_release);
                std::atomic_ref<std::uint64_t>(peer->consumed_epoch).store(
                    kMoENodeLocalRouteExchangeAbortEpoch,
                    std::memory_order_release);
                std::atomic_ref<std::uint64_t>(peer->direct_p2p_ready_epoch).store(
                    kMoENodeLocalRouteExchangeAbortEpoch,
                    std::memory_order_release);
                std::atomic_ref<std::uint64_t>(peer->direct_p2p_done_epoch).store(
                    kMoENodeLocalRouteExchangeAbortEpoch,
                    std::memory_order_release);
            }
        }
        catch (...)
        {
            // Destructors and failure unwinding cannot report a secondary
            // mutex/runtime failure; mapped-region lifetime is still retained.
        }
    }
} // namespace llaminar2
