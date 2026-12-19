/**
 * @file DeepSeekV4AuxiliaryState.h
 * @brief Cache-owned prefix archive and restore of DeepSeek-V4 model attention banks.
 *
 * DeepSeek-V4 attention state lives in arena banks owned by the model graph;
 * its canonical cache is a frontier-only hybrid of `model_state` layers. This
 * extension borrows those already-admitted banks (no allocation, no second
 * memory ledger) and moves exactly their live extents across the prefix-cache
 * I/O boundary, using DeepSeekV4ArchiveGeometry:
 *
 *  - exportBlock/importBlock: compressed and indexer pool rows completed in a
 *    logical block (append-only, shared by every request extending it);
 *  - exportEndpoint/importEndpoint: raw window ring and compressor state rows
 *    a later row still reads at the archive frontier.
 *
 * Ring and state rows sit at slot `position % rows`, so endpoint payloads are
 * packed in ascending position order and scattered back to the same slots.
 * The canonical cache remains the frontier owner; a restore publishes its
 * frontier after these imports. DeepSeek-V4 rejects speculative decoding, so
 * there is no rollback checkpoint: the rollback entry points fail closed.
 */
#pragma once

#include "../../kernels/kvcache/CacheAuxiliaryState.h"
#include "../../kernels/deepseek4/DeepSeekV4ArchiveGeometry.h"
#include "../../memory/BufferId.h"

#include <array>
#include <cstddef>
#include <optional>
#include <vector>

namespace llaminar2
{
class TensorBase;

/** @brief Borrowed DeepSeek-V4 bank roots attached once to the canonical cache. */
class DeepSeekV4AuxiliaryState final : public ICacheAuxiliaryState
{
public:
    /** @brief One admitted arena root and the byte offset of a layer's region in it. */
    struct Bank
    {
        TensorBase *tensor = nullptr;
        BufferId buffer = BufferId::_COUNT;
        std::size_t byteOffset = 0;
    };
    /** @brief Bank regions of one model layer for the single admitted sequence. */
    struct Layer
    {
        int layer = 0;      ///< Global model layer.
        Bank ring;           ///< Raw window ring [window, kvEntryBytes].
        Bank compKV, compScore; ///< Main compressor state [2 * ratio, compressorWidth] FP32 (ratio > 0).
        Bank compPool;       ///< Main compressed pool [poolRows, kvEntryBytes] (ratio > 0).
        Bank idxKV, idxScore; ///< Indexer compressor state [8, indexerWidth] FP32 (ratio 4).
        Bank idxPool;        ///< Indexer key pool [csaPoolRows, indexerEntryBytes] (ratio 4).
    };
    /** @brief Existing arena owners and the geometry that derives every copy extent. */
    struct Params
    {
        IKVCache &cache;                         ///< Canonical frontier owner this extension attaches to.
        DeviceId device;                         ///< Execution device that owns the banks.
        deepseek4::DeepSeekV4ArchiveGeometry geometry; ///< One entry per model layer, in layer order.
        std::vector<Layer> layers;               ///< Same order and count as geometry.layers.
    };

    /** @brief Validate every bank view against its admitted root before capture. */
    explicit DeepSeekV4AuxiliaryState(Params params);

    /** @return Immutable archive geometry, also used for prefix storage admission. */
    const deepseek4::DeepSeekV4ArchiveGeometry &archiveGeometry() const noexcept { return params_.geometry; }

    /** @brief Read identity of one original region; does not grant mutation of the committed bank. */
    struct ReadBank
    {
        const TensorBase *tensor;
        BufferId buffer;
        std::size_t byteOffset;
    };

    /** @brief Original committed layer identity and participant-local pending ordinal. */
    struct ReadLayer
    {
        int layer;
        ReadBank ring, compKV, compScore, compPool, idxKV, idxScore, idxPool;
        std::size_t participantLayer;

        /** @brief Narrow an original declaration to read permission without copying any payload. */
        [[nodiscard]] static ReadLayer from(const Layer &layer, std::size_t participantLayer) noexcept
        {
            const auto read = [](const Bank &bank) -> ReadBank { return {bank.tensor, bank.buffer, bank.byteOffset}; };
            return {layer.layer, read(layer.ring), read(layer.compKV), read(layer.compScore), read(layer.compPool),
                    read(layer.idxKV), read(layer.idxScore), read(layer.idxPool), participantLayer};
        }
    };

    /**
     * @brief Resolve read-only bank identities from the original cache, never from a graph-local copy.
     * @param globalLayer Original model layer number.
     * @return The original declarations, or no value if this participant does not own the layer.
     */
    [[nodiscard]] std::optional<ReadLayer> readLayer(int globalLayer) const noexcept
    {
        const int index = ordinal(globalLayer);
        if (index < 0) return std::nullopt;
        const auto i = static_cast<std::size_t>(index);
        return ReadLayer::from(params_.layers[i], i);
    }

    const IKVCache &cache() const noexcept override { return params_.cache; }
    void initialize(void *exactStream) override;
    void requireReady(void *exactStream) const override;
    CacheAuxiliaryStateKind kind() const noexcept override { return CacheAuxiliaryStateKind::DeepSeekV4; }
    DeviceId device() const noexcept override { return params_.device; }
    /** @return Zero: DeepSeek-V4 has no speculative rollback state. */
    std::size_t checkpointCapacity(int sequence) const override;
    std::size_t blockArchiveBytes(CacheAuxiliaryBlockRange range) const override;
    /** @brief Banks need no data reset: the restored or reset frontier hides every stale row. */
    void reset(CacheAuxiliaryResetRange range, void *exactStream) override;
    /** @throws std::logic_error DeepSeek-V4 rejects speculative decoding at admission. */
    void captureCheckpoint(int sequence, CacheAuxiliaryMemory destination, void *exactStream) const override;
    /** @throws std::logic_error DeepSeek-V4 rejects speculative decoding at admission. */
    void restoreCheckpoint(int sequence, CacheAuxiliaryMemory source, void *exactStream) override;
    std::size_t endpointArchiveBytes(int sequence, int logicalTokens) const override;
    void exportEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory destination,
                        void *exactStream) const override;
    void importEndpoint(int sequence, int logicalTokens, CacheAuxiliaryMemory source, void *exactStream) override;
    void exportBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory destination, void *exactStream) const override;
    void importBlock(CacheAuxiliaryBlockRange range, CacheAuxiliaryMemory source, void *exactStream) override;

    /** @return Whether this participant has the native disjoint-copy batch API. */
    [[nodiscard]] bool supportsBatchedPoolExport() const noexcept;
    /** @brief Export packed pool slices to RAM and optional device-hot leases on one stream. */
    void exportPoolBatch(int sequence, int first, int count, CacheAuxiliaryMemory ram,
                         std::optional<CacheAuxiliaryMemory> hot, void *exactStream) const;

private:
    /** @brief Model-layer ordinal of a global layer, or -1 when this cache does not own it. */
    int ordinal(int globalLayer) const noexcept;
    /** @brief Native base address of one bank region on its execution device. */
    std::byte *address(const Bank &bank) const;
    /** @brief One exact archive copy; @p exporting selects bank-to-archive direction. */
    void copy(std::byte *archive, std::byte *bank, std::size_t bytes, CacheAuxiliaryMemoryDomain domain,
              bool exporting, void *stream) const;
    /**
     * @brief Move positions [range) of a slot ring with @p slots rows of @p rowBytes.
     * @return Archive bytes consumed, packed in ascending position order.
     */
    std::size_t copyRing(std::byte *archive, const Bank &bank, int slots, std::size_t rowBytes,
                         deepseek4::DeepSeekV4ArchiveRange positions, CacheAuxiliaryMemoryDomain domain,
                         bool exporting, void *stream) const;
    /** @brief Move one layer's endpoint rows; returns archive bytes consumed. */
    std::size_t copyEndpoint(int ordinal, int frontier, std::byte *archive, CacheAuxiliaryMemoryDomain domain,
                             bool exporting, void *stream) const;
    struct PoolSlice { std::byte *bank; std::size_t bytes; };
    /** @brief Resolve the exact packed slice order shared by import and export. */
    [[nodiscard]] std::array<PoolSlice, 2> poolSlices(int ordinal, int first, int count) const;
    /** @brief Move one layer's completed pool rows of a block; returns archive bytes consumed. */
    std::size_t copyBlock(int ordinal, int first, int count, std::byte *archive, CacheAuxiliaryMemoryDomain domain,
                          bool exporting, void *stream) const;
    /** @brief Reject a foreign request slot or a memory domain that differs from the execution device. */
    void requireArchive(int sequence, const CacheAuxiliaryMemory &memory, std::size_t bytes) const;
    /** @brief Publish the exact bank owners after an infrastructure-owned state mutation. */
    void publish(void *stream) const;

    Params params_;
    std::vector<TensorBase *> owners_; ///< Unique bank roots, sealed at construction.
    bool initialized_ = false;
};
} // namespace llaminar2
