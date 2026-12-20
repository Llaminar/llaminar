/**
 * @file NemoChonkAuxiliaryState.cpp
 * @brief Move exact live extents of NemoChonk GDP/MQA-DSA arena banks across prefix-cache boundaries.
 */
#include "NemoChonkAuxiliaryState.h"

#include "../../backends/BackendManager.h"
#include "../../backends/ExplicitGPUStream.h"
#include "../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../kernels/IKVCache.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace llaminar2
{
namespace
{
void require(bool condition, const char *message)
{
    if (!condition)
        throw std::invalid_argument(message);
}
} // namespace

NemoChonkAuxiliaryState::NemoChonkAuxiliaryState(Params params) : params_(std::move(params))
{
    require(params_.device.is_valid(), "NemoChonk auxiliary state requires a valid execution device");
    require(params_.cache.request_capacity() >= 1 && params_.max_seq_len > 0 &&
                params_.mqa_head_dim > 0 && params_.idx_head_dim > 0,
            "NemoChonk auxiliary state requires positive sequence and head dimensions");
    require(params_.gdp_conv_state && params_.gdp_rec_state &&
                params_.mqa_k_cache && params_.mqa_v_cache && params_.idx_k_cache,
            "NemoChonk auxiliary state requires all 5 admitted arena state banks");
    owners_ = {params_.gdp_conv_state, params_.gdp_rec_state,
               params_.mqa_k_cache, params_.mqa_v_cache, params_.idx_k_cache};

    const std::size_t k_slot_bytes =
        static_cast<std::size_t>(params_.max_seq_len) * static_cast<std::size_t>(params_.mqa_head_dim) * sizeof(float);
    const std::size_t idx_slot_bytes =
        static_cast<std::size_t>(params_.max_seq_len) * static_cast<std::size_t>(params_.idx_head_dim) * sizeof(float);
    for (const auto &slot : params_.mqa_layers)
    {
        require(slot.global_layer >= 0 && slot.mqa_slot >= 0, "NemoChonk MQA layer slot must be non-negative");
        const std::size_t next_slot = static_cast<std::size_t>(slot.mqa_slot) + 1u;
        require(next_slot * k_slot_bytes <= params_.mqa_k_cache->size_bytes() &&
                    next_slot * k_slot_bytes <= params_.mqa_v_cache->size_bytes() &&
                    next_slot * idx_slot_bytes <= params_.idx_k_cache->size_bytes(),
                "NemoChonk MQA slot exceeds admitted arena bank capacity");
    }
}

int NemoChonkAuxiliaryState::mqaSlotForLayer(int globalLayer) const noexcept
{
    for (const auto &entry : params_.mqa_layers)
    {
        if (entry.global_layer == globalLayer)
            return entry.mqa_slot;
    }
    return -1;
}

std::size_t NemoChonkAuxiliaryState::maximumBlockBytes(int block_size) const noexcept
{
    if (block_size <= 0)
        return 0;
    const std::size_t per_tok_per_layer =
        static_cast<std::size_t>(2 * params_.mqa_head_dim + params_.idx_head_dim) * sizeof(float);
    return params_.mqa_layers.size() * static_cast<std::size_t>(block_size) * per_tok_per_layer;
}

std::size_t NemoChonkAuxiliaryState::endpointBytes() const noexcept
{
    return params_.gdp_conv_state->size_bytes() + params_.gdp_rec_state->size_bytes();
}

std::byte *NemoChonkAuxiliaryState::tensorBase(TensorBase *tensor) const
{
    void *base = params_.device.is_gpu() ? tensor->gpu_data_ptr() : tensor->raw_mutable_data();
    require(base != nullptr, "NemoChonk auxiliary bank has no prepared native storage");
    return static_cast<std::byte *>(base);
}

void NemoChonkAuxiliaryState::publishAll(void *stream) const
{
    if (!params_.device.is_gpu())
        return;
    for (auto *tensor : owners_)
        TransferEngine::publishDeviceWrite(tensor, params_.device, stream);
}

void NemoChonkAuxiliaryState::initialize(void *exactStream)
{
    require(!initialized_, "NemoChonk auxiliary state cannot initialize twice");
    require(!isGraphCaptureActive(), "NemoChonk auxiliary state must attach before graph capture");
    if (params_.device.is_gpu())
    {
        (void)ExplicitGPUStream(exactStream);
        for (auto *tensor : owners_)
            require(tensor->gpu_data_ptr() != nullptr, "NemoChonk auxiliary bank not materialized before attachment");
    }
    else
    {
        require(!exactStream, "CPU NemoChonk auxiliary state cannot use a GPU stream");
    }
    initialized_ = true;
}

void NemoChonkAuxiliaryState::requireReady(void *exactStream) const
{
    require(initialized_, "NemoChonk auxiliary state must initialize before capture");
    if (!params_.device.is_gpu())
    {
        require(!exactStream, "CPU NemoChonk auxiliary state has no GPU producer event");
        return;
    }
    for (auto *tensor : owners_)
        TransferEngine::requireDeviceInput(tensor, params_.device, exactStream);
}

void NemoChonkAuxiliaryState::reset(CacheAuxiliaryResetRange range, void *exactStream)
{
    require(range.firstLayer >= 0 && range.layerCount > 0 &&
                range.firstSequence >= 0 && range.sequenceCount > 0,
            "NemoChonk auxiliary reset range is invalid");
    if (!params_.device.is_gpu())
    {
        require(!exactStream, "CPU NemoChonk auxiliary reset cannot use a GPU stream");
        std::memset(params_.gdp_conv_state->raw_mutable_data(), 0, params_.gdp_conv_state->size_bytes());
        std::memset(params_.gdp_rec_state->raw_mutable_data(), 0, params_.gdp_rec_state->size_bytes());
        return;
    }
    IKVCache::requireGPUExecutionStream(exactStream, "NemoChonk auxiliary reset");
    auto *backend = getBackendFor(params_.device);
    require(backend != nullptr, "NemoChonk auxiliary reset backend unavailable");
    const int ordinal = params_.device.gpu_ordinal();
    require(backend->memset(params_.gdp_conv_state->gpu_data_ptr(), 0,
                            params_.gdp_conv_state->size_bytes(), ordinal, exactStream),
            "NemoChonk auxiliary reset failed to zero GDP conv state");
    require(backend->memset(params_.gdp_rec_state->gpu_data_ptr(), 0,
                            params_.gdp_rec_state->size_bytes(), ordinal, exactStream),
            "NemoChonk auxiliary reset failed to zero GDP recurrence state");
    TransferEngine::publishDeviceWrite(params_.gdp_conv_state, params_.device, exactStream);
    TransferEngine::publishDeviceWrite(params_.gdp_rec_state, params_.device, exactStream);
}

void NemoChonkAuxiliaryState::requireArchive(int sequence, const CacheAuxiliaryMemory &memory,
                                             std::size_t bytes) const
{
    require(sequence == 0, "NemoChonk auxiliary state owns request slot 0");
    require(memory.capacity >= bytes && (bytes == 0 || memory.data != nullptr),
            "NemoChonk prefix archive buffer is undersized");
    require(params_.device.is_gpu() || memory.domain == CacheAuxiliaryMemoryDomain::Host,
            "CPU NemoChonk archives require host memory domain");
}

void NemoChonkAuxiliaryState::copyBytes(std::byte *archive, std::byte *bank, std::size_t bytes,
                                        CacheAuxiliaryMemoryDomain domain, bool exporting, void *stream) const
{
    if (bytes == 0)
        return;
    if (!params_.device.is_gpu())
    {
        require(!stream, "CPU NemoChonk archive cannot use a GPU stream");
        std::memmove(exporting ? archive : bank, exporting ? bank : archive, bytes);
        return;
    }
    IKVCache::requireGPUExecutionStream(stream, "NemoChonk auxiliary prefix archive");
    auto *backend = getBackendFor(params_.device);
    require(backend != nullptr, "NemoChonk archive backend unavailable");
    void *dst = exporting ? static_cast<void *>(archive) : static_cast<void *>(bank);
    const void *src = exporting ? static_cast<const void *>(bank) : static_cast<const void *>(archive);
    const int ordinal = params_.device.gpu_ordinal();
    const bool ok = domain == CacheAuxiliaryMemoryDomain::Device
        ? backend->deviceCopyAsync(dst, src, bytes, ordinal, stream)
        : (exporting ? backend->deviceToHostOnStream(dst, src, bytes, ordinal, stream)
                     : backend->hostToDeviceOnStream(dst, src, bytes, ordinal, stream));
    require(ok, "NemoChonk exact native archive transfer failed");
}

std::size_t NemoChonkAuxiliaryState::checkpointCapacity(int sequence) const
{
    require(sequence == 0, "NemoChonk auxiliary state owns request slot 0");
    return endpointBytes();
}

void NemoChonkAuxiliaryState::captureCheckpoint(int sequence, CacheAuxiliaryMemory destination,
                                                void *exactStream) const
{
    exportEndpoint(sequence, 0, destination, exactStream);
}

void NemoChonkAuxiliaryState::restoreCheckpoint(int sequence, CacheAuxiliaryMemory source, void *exactStream)
{
    importEndpoint(sequence, 0, source, exactStream);
}

std::size_t NemoChonkAuxiliaryState::endpointArchiveBytes(int sequence, int /*logicalTokens*/) const
{
    require(sequence == 0, "NemoChonk auxiliary state owns request slot 0");
    return endpointBytes();
}

void NemoChonkAuxiliaryState::exportEndpoint(int sequence, int /*logicalTokens*/, CacheAuxiliaryMemory destination,
                                             void *exactStream) const
{
    const std::size_t total = endpointBytes();
    requireArchive(sequence, destination, total);
    auto *dst = static_cast<std::byte *>(destination.data);
    const std::size_t conv_bytes = params_.gdp_conv_state->size_bytes();
    const std::size_t rec_bytes = params_.gdp_rec_state->size_bytes();
    copyBytes(dst, tensorBase(params_.gdp_conv_state), conv_bytes, destination.domain, /*exporting=*/true, exactStream);
    copyBytes(dst + conv_bytes, tensorBase(params_.gdp_rec_state), rec_bytes, destination.domain, /*exporting=*/true,
              exactStream);
}

void NemoChonkAuxiliaryState::importEndpoint(int sequence, int /*logicalTokens*/, CacheAuxiliaryMemory source,
                                             void *exactStream)
{
    const std::size_t total = endpointBytes();
    requireArchive(sequence, source, total);
    auto *src = static_cast<std::byte *>(source.data);
    const std::size_t conv_bytes = params_.gdp_conv_state->size_bytes();
    const std::size_t rec_bytes = params_.gdp_rec_state->size_bytes();
    copyBytes(src, tensorBase(params_.gdp_conv_state), conv_bytes, source.domain, /*exporting=*/false, exactStream);
    copyBytes(src + conv_bytes, tensorBase(params_.gdp_rec_state), rec_bytes, source.domain, /*exporting=*/false,
              exactStream);
    if (params_.device.is_gpu())
    {
        TransferEngine::publishDeviceWrite(params_.gdp_conv_state, params_.device, exactStream);
        TransferEngine::publishDeviceWrite(params_.gdp_rec_state, params_.device, exactStream);
    }
}

std::size_t NemoChonkAuxiliaryState::blockArchiveBytes(CacheAuxiliaryBlockRange range) const
{
    require(range.sequence == 0 && range.firstToken >= 0 && range.tokenCount >= 0 &&
                range.firstToken + range.tokenCount <= params_.max_seq_len,
            "NemoChonk block archive range out of bounds");
    if (mqaSlotForLayer(range.layer) < 0 || range.tokenCount == 0)
        return 0;
    return static_cast<std::size_t>(range.tokenCount) *
           static_cast<std::size_t>(2 * params_.mqa_head_dim + params_.idx_head_dim) * sizeof(float);
}

void NemoChonkAuxiliaryState::exportBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory destination,
                                          void *exactStream) const
{
    const std::size_t bytes = blockArchiveBytes(range);
    requireArchive(range.sequence, destination, bytes);
    if (bytes == 0)
        return;
    const int slot = mqaSlotForLayer(range.layer);
    const std::size_t k_row_bytes = static_cast<std::size_t>(params_.mqa_head_dim) * sizeof(float);
    const std::size_t idx_row_bytes = static_cast<std::size_t>(params_.idx_head_dim) * sizeof(float);
    const std::size_t k_off =
        (static_cast<std::size_t>(slot) * static_cast<std::size_t>(params_.max_seq_len) +
         static_cast<std::size_t>(range.firstToken)) * k_row_bytes;
    const std::size_t idx_off =
        (static_cast<std::size_t>(slot) * static_cast<std::size_t>(params_.max_seq_len) +
         static_cast<std::size_t>(range.firstToken)) * idx_row_bytes;
    const std::size_t k_len = static_cast<std::size_t>(range.tokenCount) * k_row_bytes;
    const std::size_t idx_len = static_cast<std::size_t>(range.tokenCount) * idx_row_bytes;

    auto *dst = static_cast<std::byte *>(destination.data);
    copyBytes(dst, tensorBase(params_.mqa_k_cache) + k_off, k_len, destination.domain, /*exporting=*/true, exactStream);
    copyBytes(dst + k_len, tensorBase(params_.mqa_v_cache) + k_off, k_len, destination.domain, /*exporting=*/true,
              exactStream);
    copyBytes(dst + 2 * k_len, tensorBase(params_.idx_k_cache) + idx_off, idx_len, destination.domain,
              /*exporting=*/true, exactStream);
}

void NemoChonkAuxiliaryState::importBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory source,
                                          void *exactStream)
{
    const std::size_t bytes = blockArchiveBytes(range);
    requireArchive(range.sequence, source, bytes);
    if (bytes == 0)
        return;
    const int slot = mqaSlotForLayer(range.layer);
    const std::size_t k_row_bytes = static_cast<std::size_t>(params_.mqa_head_dim) * sizeof(float);
    const std::size_t idx_row_bytes = static_cast<std::size_t>(params_.idx_head_dim) * sizeof(float);
    const std::size_t k_off =
        (static_cast<std::size_t>(slot) * static_cast<std::size_t>(params_.max_seq_len) +
         static_cast<std::size_t>(range.firstToken)) * k_row_bytes;
    const std::size_t idx_off =
        (static_cast<std::size_t>(slot) * static_cast<std::size_t>(params_.max_seq_len) +
         static_cast<std::size_t>(range.firstToken)) * idx_row_bytes;
    const std::size_t k_len = static_cast<std::size_t>(range.tokenCount) * k_row_bytes;
    const std::size_t idx_len = static_cast<std::size_t>(range.tokenCount) * idx_row_bytes;

    auto *src = static_cast<std::byte *>(source.data);
    copyBytes(src, tensorBase(params_.mqa_k_cache) + k_off, k_len, source.domain, /*exporting=*/false, exactStream);
    copyBytes(src + k_len, tensorBase(params_.mqa_v_cache) + k_off, k_len, source.domain, /*exporting=*/false,
              exactStream);
    copyBytes(src + 2 * k_len, tensorBase(params_.idx_k_cache) + idx_off, idx_len, source.domain, /*exporting=*/false,
              exactStream);
    publishAll(exactStream);
}

} // namespace llaminar2
