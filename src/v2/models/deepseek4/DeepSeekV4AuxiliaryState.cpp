/**
 * @file DeepSeekV4AuxiliaryState.cpp
 * @brief Move the live extents of DeepSeek-V4 attention banks across prefix-cache boundaries.
 *
 * All extents come from DeepSeekV4ArchiveGeometry; nothing here reads a live
 * count. CPU archives are host memmoves. GPU archives use the bank's backend
 * copy on the caller's exact ordered stream (D2H for the RAM tier, D2D for
 * device-hot storage, H2D/D2D on import); the prefix owner records the archive
 * readiness event after every section is enqueued. This is the declared
 * prefix-cache I/O boundary, not an execution hot path.
 */
#include "DeepSeekV4AuxiliaryState.h"

#include "../../backends/BackendManager.h"
#include "../../backends/ExplicitGPUStream.h"
#include "../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../kernels/IKVCache.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace llaminar2
{
namespace
{
using deepseek4::DeepSeekV4ArchiveGeometry;
using deepseek4::DeepSeekV4ArchiveRange;

void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(message);
}

/** @brief Pool rows of one layer: the admitted ratio-4 or ratio-128 capacity. */
std::size_t poolCapacity(const DeepSeekV4ArchiveGeometry &g, int ratio)
{
    return ratio <= 0 ? 0 : static_cast<std::size_t>((g.contextTokens + ratio - 1) / ratio);
}
} // namespace

DeepSeekV4AuxiliaryState::DeepSeekV4AuxiliaryState(Params params) : params_(std::move(params))
{
    auto &g = params_.geometry;
    g.validate();
    require(params_.device.is_valid() && !params_.device.is_rocm(),
            "DeepSeek-V4 auxiliary state requires a CPU or CUDA execution device");
    require(params_.layers.size() == g.layers.size() && params_.cache.request_capacity() == 1 &&
                g.contextTokens == params_.cache.max_seq_len(),
            "DeepSeek-V4 auxiliary state requires one bank region per layer, one request and the cache context");
    const auto view = [&](const Bank &bank, std::size_t bytes, BufferId expected) {
        require(bank.tensor && bank.buffer == expected && bank.byteOffset % 4 == 0 &&
                    bank.byteOffset <= bank.tensor->size_bytes() && bytes <= bank.tensor->size_bytes() - bank.byteOffset,
                "DeepSeek-V4 auxiliary bank view violates its admitted arena root");
        if (std::find(owners_.begin(), owners_.end(), bank.tensor) == owners_.end()) owners_.push_back(bank.tensor);
    };
    for (std::size_t i = 0; i < params_.layers.size(); ++i)
    {
        const auto &bank = params_.layers[i];
        const auto &l = g.layers[i];
        require(bank.layer >= 0 && (i == 0 || bank.layer > params_.layers[i - 1].layer),
                "DeepSeek-V4 auxiliary layers must be unique and ascending");
        view(bank.ring, static_cast<std::size_t>(g.window) * g.kvEntryBytes, BufferId::DSV4_RAW_RING);
        if (l.ratio == 0) continue;
        const std::size_t state = static_cast<std::size_t>(2 * l.ratio) * l.compressorWidth * sizeof(float);
        view(bank.compKV, state, BufferId::DSV4_COMP_RING_KV);
        view(bank.compScore, state, BufferId::DSV4_COMP_RING_SCORE);
        view(bank.compPool, poolCapacity(g, l.ratio) * g.kvEntryBytes, BufferId::DSV4_COMP_POOL);
        if (l.ratio != 4) continue;
        const std::size_t indexerState = std::size_t{8} * l.indexerWidth * sizeof(float);
        view(bank.idxKV, indexerState, BufferId::DSV4_IDX_RING_KV);
        view(bank.idxScore, indexerState, BufferId::DSV4_IDX_RING_SCORE);
        view(bank.idxPool, poolCapacity(g, 4) * g.indexerEntryBytes, BufferId::DSV4_IDX_POOL);
    }
}

int DeepSeekV4AuxiliaryState::ordinal(int globalLayer) const noexcept
{
    for (std::size_t i = 0; i < params_.layers.size(); ++i)
        if (params_.layers[i].layer == globalLayer) return static_cast<int>(i);
    return -1;
}

std::byte *DeepSeekV4AuxiliaryState::address(const Bank &bank) const
{
    void *base = params_.device.is_gpu() ? bank.tensor->gpu_data_ptr() : bank.tensor->raw_mutable_data();
    require(base, "DeepSeek-V4 auxiliary bank has no prepared native storage");
    return static_cast<std::byte *>(base) + bank.byteOffset;
}

void DeepSeekV4AuxiliaryState::publish(void *stream) const
{
    if (!params_.device.is_gpu()) return;
    for (auto *tensor : owners_) TransferEngine::publishDeviceWrite(tensor, params_.device, stream);
}

void DeepSeekV4AuxiliaryState::initialize(void *stream)
{
    require(!initialized_, "DeepSeek-V4 auxiliary state cannot initialize twice");
    require(!isGraphCaptureActive(), "DeepSeek-V4 auxiliary state must attach before graph capture");
    if (params_.device.is_gpu())
    {
        (void)ExplicitGPUStream(stream);
        // The graph materialized and zeroed every bank on this stream before
        // attaching; confirm storage exists instead of allocating a second time.
        for (auto *tensor : owners_)
            require(tensor->gpu_data_ptr(), "DeepSeek-V4 auxiliary bank was not materialized before attachment");
    }
    else
        require(!stream, "CPU DeepSeek-V4 auxiliary state cannot use a GPU stream");
    initialized_ = true;
}

void DeepSeekV4AuxiliaryState::requireReady(void *stream) const
{
    require(initialized_, "DeepSeek-V4 auxiliary state must initialize before capture");
    if (!params_.device.is_gpu())
    {
        require(!stream, "CPU DeepSeek-V4 auxiliary state has no GPU producer event");
        return;
    }
    for (auto *tensor : owners_) TransferEngine::requireDeviceInput(tensor, params_.device, stream);
}

void DeepSeekV4AuxiliaryState::reset(CacheAuxiliaryResetRange range, void *stream)
{
    require(range.firstLayer >= 0 && range.layerCount > 0 && range.firstSequence >= 0 && range.sequenceCount > 0 &&
                static_cast<long long>(range.firstSequence) + range.sequenceCount <= 1,
            "DeepSeek-V4 auxiliary reset range is invalid");
    // A frontier of zero, or a restored frontier, hides every older row: the
    // first chunk reads ring and state only for positions it already covers
    // or that a restore imported. No bank word needs clearing.
    (void)stream;
}

std::size_t DeepSeekV4AuxiliaryState::checkpointCapacity(int sequence) const
{
    require(sequence == 0, "DeepSeek-V4 auxiliary state owns exactly one request slot");
    return 0;
}

void DeepSeekV4AuxiliaryState::captureCheckpoint(int, CacheAuxiliaryMemory, void *) const
{
    throw std::logic_error("DeepSeek-V4 has no speculative rollback checkpoint; MTP is rejected at admission");
}

void DeepSeekV4AuxiliaryState::restoreCheckpoint(int, CacheAuxiliaryMemory, void *)
{
    throw std::logic_error("DeepSeek-V4 has no speculative rollback checkpoint; MTP is rejected at admission");
}

void DeepSeekV4AuxiliaryState::requireArchive(int sequence, const CacheAuxiliaryMemory &memory,
                                              std::size_t bytes) const
{
    require(sequence == 0, "DeepSeek-V4 auxiliary state owns exactly one request slot");
    require(memory.capacity >= bytes && (bytes == 0 || memory.data),
            "DeepSeek-V4 prefix archive section is undersized");
    require(params_.device.is_gpu() || memory.domain == CacheAuxiliaryMemoryDomain::Host,
            "CPU DeepSeek-V4 archives require host payload authority");
}

void DeepSeekV4AuxiliaryState::copy(std::byte *archive, std::byte *bank, std::size_t bytes,
                                    CacheAuxiliaryMemoryDomain domain, bool exporting, void *stream) const
{
    if (bytes == 0) return;
    if (!params_.device.is_gpu())
    {
        require(!stream, "CPU DeepSeek-V4 archive cannot use a GPU stream");
        std::memmove(exporting ? archive : bank, exporting ? bank : archive, bytes);
        return;
    }
    IKVCache::requireGPUExecutionStream(stream, "DeepSeek-V4 auxiliary prefix archive");
    auto *backend = getBackendFor(params_.device);
    require(backend, "DeepSeek-V4 archive backend is unavailable");
    void *destination = exporting ? static_cast<void *>(archive) : static_cast<void *>(bank);
    const void *source = exporting ? static_cast<const void *>(bank) : static_cast<const void *>(archive);
    const int ordinal = params_.device.gpu_ordinal();
    const bool ok = domain == CacheAuxiliaryMemoryDomain::Device
        ? backend->deviceCopyAsync(destination, source, bytes, ordinal, stream)
        : exporting ? backend->deviceToHostOnStream(destination, source, bytes, ordinal, stream)
                    : backend->hostToDeviceOnStream(destination, source, bytes, ordinal, stream);
    require(ok, "DeepSeek-V4 exact native archive transfer failed");
}

std::size_t DeepSeekV4AuxiliaryState::copyRing(std::byte *archive, const Bank &bank, int slots, std::size_t rowBytes,
                                               DeepSeekV4ArchiveRange positions, CacheAuxiliaryMemoryDomain domain,
                                               bool exporting, void *stream) const
{
    std::size_t moved = 0;
    std::byte *base = address(bank);
    // Ascending positions occupy at most two contiguous slot runs.
    for (int position = positions.begin; position < positions.end;)
    {
        const int slot = position % slots;
        const int run = std::min(positions.end - position, slots - slot);
        const std::size_t bytes = static_cast<std::size_t>(run) * rowBytes;
        copy(archive + moved, base + static_cast<std::size_t>(slot) * rowBytes, bytes, domain, exporting, stream);
        moved += bytes;
        position += run;
    }
    return moved;
}

std::size_t DeepSeekV4AuxiliaryState::copyEndpoint(int ordinal, int frontier, std::byte *archive,
                                                   CacheAuxiliaryMemoryDomain domain, bool exporting,
                                                   void *stream) const
{
    const auto &g = params_.geometry;
    const auto &l = g.layers[static_cast<std::size_t>(ordinal)];
    const auto &bank = params_.layers[static_cast<std::size_t>(ordinal)];
    std::size_t moved = copyRing(archive, bank.ring, g.window, g.kvEntryBytes, g.ringPositions(frontier), domain,
                                 exporting, stream);
    if (l.ratio == 0) return moved;
    const auto carried = DeepSeekV4ArchiveGeometry::carriedPositions(l.ratio, frontier);
    const std::size_t comp_row = static_cast<std::size_t>(l.compressorWidth) * sizeof(float);
    moved += copyRing(archive + moved, bank.compKV, 2 * l.ratio, comp_row, carried, domain, exporting, stream);
    moved += copyRing(archive + moved, bank.compScore, 2 * l.ratio, comp_row, carried, domain, exporting, stream);
    if (l.ratio != 4) return moved;
    const std::size_t idx_row = static_cast<std::size_t>(l.indexerWidth) * sizeof(float);
    moved += copyRing(archive + moved, bank.idxKV, 8, idx_row, carried, domain, exporting, stream);
    moved += copyRing(archive + moved, bank.idxScore, 8, idx_row, carried, domain, exporting, stream);
    return moved;
}

auto DeepSeekV4AuxiliaryState::poolSlices(int ordinal, int first, int count) const -> std::array<PoolSlice, 2>
{
    const auto &g = params_.geometry;
    const auto &l = g.layers[static_cast<std::size_t>(ordinal)];
    const auto &bank = params_.layers[static_cast<std::size_t>(ordinal)];
    const auto rows = DeepSeekV4ArchiveGeometry::poolRows(l.ratio, first, count);
    if (rows.count() == 0) return {};
    const auto begin = static_cast<std::size_t>(rows.begin);
    const auto length = static_cast<std::size_t>(rows.count());
    return {PoolSlice{address(bank.compPool) + begin * g.kvEntryBytes, length * g.kvEntryBytes},
            l.ratio == 4 ? PoolSlice{address(bank.idxPool) + begin * g.indexerEntryBytes, length * g.indexerEntryBytes}
                         : PoolSlice{}};
}

std::size_t DeepSeekV4AuxiliaryState::copyBlock(int ordinal, int first, int count, std::byte *archive,
                                                CacheAuxiliaryMemoryDomain domain, bool exporting, void *stream) const
{
    std::size_t moved = 0;
    for (const auto slice : poolSlices(ordinal, first, count))
    {
        if (!slice.bytes) continue;
        copy(archive + moved, slice.bank, slice.bytes, domain, exporting, stream);
        moved += slice.bytes;
    }
    return moved;
}

bool DeepSeekV4AuxiliaryState::supportsBatchedPoolExport() const noexcept
{
    return TransferEngine::supportsPrefixArchiveCopyBatch(params_.device);
}

void DeepSeekV4AuxiliaryState::exportPoolBatch(int sequence, int first, int count, CacheAuxiliaryMemory ram,
                                               std::optional<CacheAuxiliaryMemory> hot, void *stream) const
{
    require(supportsBatchedPoolExport(), "Prefix pool batch requires the CUDA participant");
    IKVCache::requireGPUExecutionStream(stream, "DeepSeek-V4 batched prefix pool export");
    requireArchive(sequence, ram, ram.capacity);
    require(ram.domain == CacheAuxiliaryMemoryDomain::Host, "Prefix pool batch requires RAM destination");
    if (hot)
    {
        requireArchive(sequence, *hot, ram.capacity);
        require(hot->domain == CacheAuxiliaryMemoryDomain::Device && hot->capacity == ram.capacity,
                "Prefix pool batch requires matching device-hot extent");
    }
    std::vector<void *> ramDestinations, hotDestinations;
    std::vector<const void *> sources;
    std::vector<std::size_t> sizes;
    const auto maximum = params_.layers.size() * 2u;
    ramDestinations.reserve(maximum);
    if (hot) hotDestinations.reserve(maximum);
    sources.reserve(maximum);
    sizes.reserve(maximum);
    std::size_t offset = 0;
    for (std::size_t layer = 0; layer < params_.layers.size(); ++layer)
        for (const auto slice : poolSlices(static_cast<int>(layer), first, count))
        {
            if (!slice.bytes) continue;
            require(slice.bytes <= ram.capacity - offset, "Prefix pool batch exceeds packed archive extent");
            ramDestinations.push_back(static_cast<std::byte *>(ram.data) + offset);
            if (hot) hotDestinations.push_back(static_cast<std::byte *>(hot->data) + offset);
            sources.push_back(slice.bank);
            sizes.push_back(slice.bytes);
            offset += slice.bytes;
        }
    require(offset == ram.capacity, "Prefix pool batch differs from packed archive extent");
    // Keep host and device destinations in separate submissions. Mixing the
    // two directions loses on the driver's copy scheduling path.
    TransferEngine::submitPrefixArchiveCopyBatch(params_.device, ramDestinations, sources, sizes, stream);
    if (hot)
        TransferEngine::submitPrefixArchiveCopyBatch(params_.device, hotDestinations, sources, sizes, stream);
}

std::size_t DeepSeekV4AuxiliaryState::blockArchiveBytes(CacheAuxiliaryBlockRange range) const
{
    require(range.sequence == 0, "DeepSeek-V4 auxiliary state owns exactly one request slot");
    const int index = ordinal(range.layer);
    return index < 0 ? 0 : params_.geometry.blockBytes(index, range.firstToken, range.tokenCount);
}

std::size_t DeepSeekV4AuxiliaryState::endpointArchiveBytes(int sequence, int logicalTokens) const
{
    require(sequence == 0, "DeepSeek-V4 auxiliary state owns exactly one request slot");
    return params_.geometry.endpointBytes(logicalTokens);
}

void DeepSeekV4AuxiliaryState::exportBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory destination,
                                           void *stream) const
{
    const auto bytes = blockArchiveBytes(range);
    requireArchive(range.sequence, destination, bytes);
    if (bytes == 0) return;
    const auto moved = copyBlock(ordinal(range.layer), range.firstToken, range.tokenCount,
                                 static_cast<std::byte *>(destination.data), destination.domain, true, stream);
    require(moved == bytes, "DeepSeek-V4 block archive extent differs from its geometry");
}

void DeepSeekV4AuxiliaryState::importBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory source, void *stream)
{
    const auto bytes = blockArchiveBytes(range);
    requireArchive(range.sequence, source, bytes);
    if (bytes == 0) return;
    const auto moved = copyBlock(ordinal(range.layer), range.firstToken, range.tokenCount,
                                 static_cast<std::byte *>(source.data), source.domain, false, stream);
    require(moved == bytes, "DeepSeek-V4 block import extent differs from its geometry");
    publish(stream);
}

void DeepSeekV4AuxiliaryState::exportEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory destination,
                                              void *stream) const
{
    const auto bytes = endpointArchiveBytes(sequence, logicalTokens);
    requireArchive(sequence, destination, bytes);
    std::size_t moved = 0;
    for (int index = 0; index < static_cast<int>(params_.layers.size()); ++index)
        moved += copyEndpoint(index, logicalTokens, static_cast<std::byte *>(destination.data) + moved,
                              destination.domain, true, stream);
    require(moved == bytes, "DeepSeek-V4 endpoint archive extent differs from its geometry");
}

void DeepSeekV4AuxiliaryState::importEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory source,
                                              void *stream)
{
    const auto bytes = endpointArchiveBytes(sequence, logicalTokens);
    requireArchive(sequence, source, bytes);
    std::size_t moved = 0;
    for (int index = 0; index < static_cast<int>(params_.layers.size()); ++index)
        moved += copyEndpoint(index, logicalTokens, static_cast<std::byte *>(source.data) + moved, source.domain,
                              false, stream);
    require(moved == bytes, "DeepSeek-V4 endpoint import extent differs from its geometry");
    publish(stream);
}
} // namespace llaminar2
