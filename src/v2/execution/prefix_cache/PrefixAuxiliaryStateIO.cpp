/**
 * @file PrefixAuxiliaryStateIO.cpp
 * @brief Transfer economical model pool blocks and endpoint archives without dense bank gathering.
 *
 * Archive layers (attention and model-state layers) resolve through the
 * canonical cache's global model map; their block rows are packed in archive
 * order and each layer's extent comes from the owner's immutable geometry.
 * A host archive is an intentional prefix-tier transfer boundary; device-hot
 * archives remain native D2D. No allocation, count readback or synchronization
 * occurs here, and owner-specific codecs/lifecycle stay behind the typed API.
 */
#include "PrefixAuxiliaryStateIO.h"
#include "PrefixPayloadLayout.h"
#include "models/deepseek4/DeepSeekV4AuxiliaryState.h"
#include <stdexcept>
namespace llaminar2
{
namespace
{
/** @brief Immutable range authentication shared by export and import. */
struct Geometry
{
    bool mtp,device;
    int first,count,end;
    const PrefixAuxiliaryPayloadLayout &layout;
    Geometry(const PrefixBlockHandle &handle,PrefixAuxiliaryLane lane)
        :mtp(lane==PrefixAuxiliaryLane::ShiftedMTP),device(handle.tier==PrefixStorageTier::DeviceHot),
        first(mtp ? mtpShiftedBlockRange(handle.key.token_start,handle.key.token_count,handle.layout.mtp_origin).first : handle.key.token_start),
        count(mtp ? mtpShiftedBlockRange(handle.key.token_start,handle.key.token_count,handle.layout.mtp_origin).count : handle.key.token_count),
        end(first+count),layout(mtp ? handle.layout.mtp_auxiliary : handle.layout.main_auxiliary) {}
};
/** @brief Reject archive identity mismatches before any native payload mutation. */
void validate(const ICacheAuxiliaryState *owner,const Geometry &g)
{
    if(bool(owner)!=g.layout.kind.has_value() || (owner && owner->kind()!=*g.layout.kind))
        throw std::invalid_argument("prefix auxiliary archive kind differs from canonical cache state");
}
}
void exportPrefixAuxiliaryState(const IKVCache &cache,int sequence,PrefixAuxiliaryLane lane,
    PrefixBlockHandle &handle,void *stream)
{
    if(lane==PrefixAuxiliaryLane::ShiftedMTP)
        requireMTPShiftedCacheOrigin(cache.stateOwnership().shifted_origin,handle.layout.mtp_origin);
    const Geometry g(handle,lane);const auto *owner=cache.auxiliaryState();validate(owner,g);if(!owner)return;
    const auto domain=g.device ? CacheAuxiliaryMemoryDomain::Device : CacheAuxiliaryMemoryDomain::Host;
    auto *blocks=g.mtp ? (g.device ? handle.deviceMTPAuxiliaryBlockData() : handle.mtpAuxiliaryBlockData()) :
        (g.device ? handle.deviceMainAuxiliaryBlockData() : handle.mainAuxiliaryBlockData());
    std::size_t offset=0;
    for(int ordinal=0;ordinal<prefixAuxiliaryArchiveLayerCount(cache);++ordinal) {
        const CacheAuxiliaryBlockRange range{prefixAuxiliaryArchiveLayer(cache,ordinal),sequence,g.first,g.count};
        const auto bytes=owner->blockArchiveBytes(range);
        if(bytes>g.layout.block_bytes-offset)throw std::invalid_argument("prefix auxiliary block exceeds declared packed extent");
        if(!bytes)continue;
        owner->exportBlock(range,{blocks+offset,bytes,domain},stream);offset+=bytes;
    }
    if(offset!=g.layout.block_bytes)throw std::invalid_argument("prefix auxiliary block differs from declared packed extent");
    if(g.layout.includes_endpoint) {
        const auto bytes=owner->endpointArchiveBytes(sequence,g.end);
        if(bytes!=g.layout.endpoint_bytes)throw std::invalid_argument("prefix auxiliary endpoint differs from immutable prefix geometry");
        if(bytes) {
            auto *data=g.mtp ? (g.device ? handle.deviceMTPAuxiliaryEndpointData() : handle.mtpAuxiliaryEndpointData()) :
                (g.device ? handle.deviceMainAuxiliaryEndpointData() : handle.mainAuxiliaryEndpointData());
            owner->exportEndpoint(sequence,g.end,{data,bytes,domain},stream);
        }
    }
}
void exportHarvestMainAuxiliaryState(const IKVCache &cache, int sequence, PrefixBlockHandle &ram, PrefixBlockHandle *hot,
                                     void *stream)
{
    const auto *owner = dynamic_cast<const DeepSeekV4AuxiliaryState *>(cache.auxiliaryState());
    if (!owner || !owner->supportsBatchedPoolExport())
    {
        exportPrefixAuxiliaryState(cache, sequence, PrefixAuxiliaryLane::Main, ram, stream);
        if (hot) exportPrefixAuxiliaryState(cache, sequence, PrefixAuxiliaryLane::Main, *hot, stream);
        return;
    }
    const Geometry g(ram, PrefixAuxiliaryLane::Main);
    validate(owner, g);
    if (g.device) throw std::invalid_argument("Prefix harvest requires a RAM archive lease");
    std::optional<CacheAuxiliaryMemory> device;
    if (hot)
    {
        const Geometry h(*hot, PrefixAuxiliaryLane::Main);
        validate(owner, h);
        if (!h.device || !(hot->key == ram.key) || h.layout != g.layout)
            throw std::invalid_argument("Prefix harvest archive leases differ in identity or geometry");
        device.emplace(CacheAuxiliaryMemory{hot->deviceMainAuxiliaryBlockData(), h.layout.block_bytes,
                                           CacheAuxiliaryMemoryDomain::Device});
    }
    owner->exportPoolBatch(sequence, g.first, g.count,
        {ram.mainAuxiliaryBlockData(), g.layout.block_bytes, CacheAuxiliaryMemoryDomain::Host}, device, stream);
    if (!g.layout.includes_endpoint) return;
    const auto bytes = owner->endpointArchiveBytes(sequence, g.end);
    if (bytes != g.layout.endpoint_bytes)
        throw std::invalid_argument("Prefix harvest endpoint differs from immutable prefix geometry");
    if (!bytes) return;
    owner->exportEndpoint(sequence, g.end, {ram.mainAuxiliaryEndpointData(), bytes, CacheAuxiliaryMemoryDomain::Host}, stream);
    if (hot)
        owner->exportEndpoint(sequence, g.end, {hot->deviceMainAuxiliaryEndpointData(), bytes, CacheAuxiliaryMemoryDomain::Device}, stream);
}

void importPrefixAuxiliaryState(IKVCache &cache,int sequence,PrefixAuxiliaryLane lane,
    const PrefixBlockHandle &handle,void *stream)
{
    if(lane==PrefixAuxiliaryLane::ShiftedMTP)
        requireMTPShiftedCacheOrigin(cache.stateOwnership().shifted_origin,handle.layout.mtp_origin);
    const Geometry g(handle,lane);auto *owner=cache.auxiliaryState();validate(owner,g);if(!owner)return;
    const auto domain=g.device ? CacheAuxiliaryMemoryDomain::Device : CacheAuxiliaryMemoryDomain::Host;
    const auto *blocks=g.mtp ? (g.device ? handle.deviceMTPAuxiliaryBlockData() : handle.mtpAuxiliaryBlockData()) :
        (g.device ? handle.deviceMainAuxiliaryBlockData() : handle.mainAuxiliaryBlockData());
    std::size_t offset=0;
    for(int ordinal=0;ordinal<prefixAuxiliaryArchiveLayerCount(cache);++ordinal) {
        const CacheAuxiliaryBlockRange range{prefixAuxiliaryArchiveLayer(cache,ordinal),sequence,g.first,g.count};
        const auto bytes=owner->blockArchiveBytes(range);
        if(bytes>g.layout.block_bytes-offset)throw std::invalid_argument("prefix auxiliary import exceeds declared packed extent");
        if(!bytes)continue;
        owner->importBlock(range,{const_cast<std::uint8_t *>(blocks+offset),bytes,domain},stream);offset+=bytes;
    }
    if(offset!=g.layout.block_bytes)throw std::invalid_argument("prefix auxiliary import differs from declared packed extent");
    if(g.layout.includes_endpoint) {
        const auto bytes=owner->endpointArchiveBytes(sequence,g.end);
        if(bytes!=g.layout.endpoint_bytes)throw std::invalid_argument("prefix auxiliary imported endpoint differs from immutable prefix geometry");
        if(bytes) {
            const auto *data=g.mtp ? (g.device ? handle.deviceMTPAuxiliaryEndpointData() : handle.mtpAuxiliaryEndpointData()) :
                (g.device ? handle.deviceMainAuxiliaryEndpointData() : handle.mainAuxiliaryEndpointData());
            owner->importEndpoint(sequence,g.end,{const_cast<std::uint8_t *>(data),bytes,domain},stream);
        }
    }
}
}
