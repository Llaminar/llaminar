/**
 * @file CacheAuxiliaryState.h
 * @brief Typed cache-owned lifecycle for admitted model auxiliary state.
 *
 * Implementations borrow already-admitted persistent arena storage. Endpoint
 * checkpoints contain only state needed to resume arithmetic; append-only
 * logical-block payload is archived separately, so rollback never copies a
 * full compressed-key bank. The canonical cache remains the frontier owner.
 */
#pragma once
#include "../../backends/DeviceId.h"
#include <cstddef>
#include <cstdint>
#include <span>

namespace llaminar2
{
class IKVCache;
/** @brief Versioned model state identity; wrong-state attachment is a setup error. */
enum class CacheAuxiliaryStateKind : std::uint32_t { QwenFlashNext = 1, DeepSeekV4 = 2, NemoChonk = 3, DeepSeekV41 = 4 };
/** @brief Exact source/destination authority for an explicit cache-state I/O boundary. */
enum class CacheAuxiliaryMemoryDomain : std::uint8_t { Host, Device };
/** @brief Caller-retained admitted native state payload, independent of live contents. */
struct CacheAuxiliaryMemory
{
    void *data;
    std::size_t capacity;
    CacheAuxiliaryMemoryDomain domain;
};
/** @brief Immutable logical block range; storage capacity is never its transfer extent. */
struct CacheAuxiliaryBlockRange
{
    int layer, sequence, firstToken, tokenCount;
};
/** @brief Explicit reset scope, retaining immutable state bindings and graph identity. */
struct CacheAuxiliaryResetRange
{
    int firstLayer, layerCount, firstSequence, sequenceCount;
};
/**
 * @brief Whole copies of one sequence that a model keeps beside its live state, in the memory of the same participant.
 * @details For state that can be continued only where a prompt ended. A copy never leaves the participant and moves live rows only. The
 * caller decides which conversation a slot holds and publishes the frontier of the cache itself.
 */
class ICacheSequenceSlots
{
public:
    virtual ~ICacheSequenceSlots() = default;
    /** @return Number of slots, positive. */
    virtual int count() const noexcept = 0;
    /** @return Bytes that a copy of @p tokens tokens moves. */
    virtual std::size_t liveBytes(int tokens) const = 0;
    /**
     * @brief Copy the live state of @p tokens tokens and the logits behind the last one into @p slot, behind earlier work of @p exactStream.
     * @param logits Memory of the same participant, at most terminalLogits(slot).capacity bytes; empty for none.
     */
    virtual void save(int slot, int tokens, std::span<const std::byte> logits, void *exactStream) = 0;
    /** @brief Replace the live state by the copy in @p slot, which was saved with @p tokens tokens. */
    virtual void restore(int slot, int tokens, void *exactStream) = 0;
    /** @return Room for the logits behind the last saved token. */
    virtual CacheAuxiliaryMemory terminalLogits(int slot) const = 0;
};
/** @brief Model extension owned by one canonical cache and sealed before capture. */
class ICacheAuxiliaryState
{
public:
    /** @brief Retire metadata after its captured users and borrowed arena have retired. */
    virtual ~ICacheAuxiliaryState() = default;
    /** @brief Exact canonical cache that owns this extension's frontiers. */
    virtual const IKVCache &cache() const noexcept = 0;
    /** @return The whole-sequence copies of this model, or nullptr when it keeps none. */
    virtual ICacheSequenceSlots *sequenceSlots() noexcept { return nullptr; }
    /** @brief Initialize admitted state once and publish exact producer ordering before capture. */
    virtual void initialize(void *exactStream) = 0;
    /** @brief Join setup/reset/import publications on an exact future execution stream. */
    virtual void requireReady(void *exactStream) const = 0;
    /** @brief Exact versioned model payload kind. */
    virtual CacheAuxiliaryStateKind kind() const noexcept = 0;
    /** @brief Exact CPU/GPU authority of every live value. */
    virtual DeviceId device() const noexcept = 0;
    /** @brief Admitted checkpoint capacity for one sequence; excludes append-only pools. */
    virtual std::size_t checkpointCapacity(int sequence) const = 0;
    /** @brief Actual logical-block archive extent from immutable token-range metadata. */
    virtual std::size_t blockArchiveBytes(CacheAuxiliaryBlockRange range) const = 0;
    /** @brief Reset live endpoint state through an ordered canonical cache boundary. */
    virtual void reset(CacheAuxiliaryResetRange range,void *exactStream) = 0;
    /** @brief Capture endpoint state without reading device counts on the host. */
    virtual void captureCheckpoint(int sequence,CacheAuxiliaryMemory destination,void *exactStream) const = 0;
    /** @brief Restore endpoint state; restored cache frontiers hide speculative pooled writes. */
    virtual void restoreCheckpoint(int sequence,CacheAuxiliaryMemory source,void *exactStream) = 0;
    /** @brief Compact endpoint archive extent for an immutable logical prefix length. */
    virtual std::size_t endpointArchiveBytes(int sequence,int logicalTokens) const = 0;
    /** @brief Export compact raw tails and accepted PLE histories at an explicit archive boundary. */
    virtual void exportEndpoint(int sequence,int logicalTokens,CacheAuxiliaryMemory destination,void *exactStream) const = 0;
    /** @brief Import compact raw tails and accepted PLE histories before frontier publication. */
    virtual void importEndpoint(int sequence,int logicalTokens,CacheAuxiliaryMemory source,void *exactStream) = 0;
    /** @brief Export only compressed pool rows completed in the requested logical block. */
    virtual void exportBlock(CacheAuxiliaryBlockRange range,CacheAuxiliaryMemory destination,void *exactStream) const = 0;
    /** @brief Import only the requested immutable archive block before publishing its frontier. */
    virtual void importBlock(CacheAuxiliaryBlockRange range,CacheAuxiliaryMemory source,void *exactStream) = 0;
};
} // namespace llaminar2
