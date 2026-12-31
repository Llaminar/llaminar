/**
 * @file DeepSeekV41EngramExchange.h
 * @brief The n-gram rows of a GPU forward: hash on the card, rows from host memory.
 *
 * The table is far larger than a card, so its rows come from the host inside the step, over the retained lookup protocol of
 * execution/qwen4exp/ImmutableLookupProtocol.h. The card hashes the token with its predecessors, publishes the ids of all n-gram
 * layers in one transaction, and keeps the token for later positions. A CPU worker copies the rows. The first n-gram layer waits
 * for them once; no later layer waits. The token itself never leaves the card.
 *
 * A prompt chunk works in the same way for all its rows, but asks ahead: once the rows of a chunk have arrived, the card publishes the
 * ids of the chunk behind it, whose tokens it already holds. The host gathers them while the card computes. So there is one open
 * transaction at any time, as the protocol demands, and only the first chunk of a prompt waits for its gathering.
 */
#pragma once

#include "DeepSeekV41Grids.h"
#include "kernels/qwen4exp/ImmutableLookupKernels.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace llaminar2
{
struct DeepSeekV41EngramGeometry;
}

namespace llaminar2::deepseek41
{
/** @brief Immutable hash operands of every n-gram layer, by value apart from the token map. */
struct EngramHash
{
    static constexpr int kMaxLayers = 4, kMaxOrder = 8, kMaxRows = 64;
    int layers = 0, order = 0, headsPerOrder = 0, vocab = 0;
    std::int32_t compressedPad = 0;
    std::int64_t multipliers[kMaxLayers][kMaxOrder] = {};
    std::int64_t offsets[kMaxRows] = {}, primes[kMaxRows] = {}; ///< By layer, order and head.
    const std::int32_t *tokenMap = nullptr;                     ///< [vocab] compressed ids; host or device memory of the caller.

    DSV4_HD constexpr int rowsPerLayer() const noexcept { return (order - 1) * headsPerOrder; }
    DSV4_HD constexpr int rows() const noexcept { return layers * rowsPerLayer(); }
    /**
     * @brief Table row number @p index of the n-gram that ends with @p newest: DeepSeekV41EngramGeometry::hash.
     * @param newest Compressed ids, newest first, @c order entries.
     */
    DSV4_HD std::int64_t row(const std::int32_t *newest, int index) const noexcept
    {
        const int layer = index / rowsPerLayer(), length = index % rowsPerLayer() / headsPerOrder + 2;
        // Products are positive and stay below 2^63 (checked when the directory is read), so the remainder is the floored one.
        std::int64_t rolling = newest[0] * multipliers[layer][0];
        for (int n = 1; n < length; ++n) rolling ^= newest[n] * multipliers[layer][n];
        return rolling % primes[index] + offsets[index];
    }
    /** @throws std::invalid_argument when the geometry exceeds the fixed operand space. */
    static EngramHash from(const DeepSeekV41EngramGeometry &geometry, const std::int32_t *tokenMap);
};

/** @brief Prompt rows of one chunk graph and of the chunk behind it. Without @c capacity the forward is a decode step. */
struct EngramWindow
{
    int capacity = 0;                              ///< Rows of the chunk at most.
    const std::int32_t *rows = nullptr;            ///< Live rows; null when always @c capacity.
    const std::int32_t *requestTokens = nullptr;   ///< Submitted prompt; null when the chunk is the whole of it.
    const std::int32_t *requestPosition = nullptr; ///< Position of its first token.
    const std::int32_t *requestRows = nullptr;     ///< Its length.
    int nextCapacity = 0;                          ///< Rows of the next chunk at most.
    std::int32_t *asked = nullptr;                 ///< [2] first position and rows of the open transaction.
    std::int32_t *blocks = nullptr;                ///< Like LiveExtents::blocks.
};

/** @brief Device operands of the exchange launches. */
struct EngramExchangeArguments
{
    EngramHash hash;
    const std::int32_t *token = nullptr;    ///< [rows] vocabulary ids.
    const std::int32_t *position = nullptr; ///< [rows] consecutive absolute positions.
    EngramWindow window;
    std::int32_t *history = nullptr;        ///< [order - 1] compressed ids; position p in slot p % (order - 1).
    qwen4exp::ImmutableLookupDeviceView channel;
    const std::uint64_t *generation = nullptr;
    qwen4exp::ImmutableLookupDeviceState *state = nullptr;
    std::byte *nativeRows = nullptr;        ///< [rows, table rows of a token, rowBytes] device copy in the table's own encoding.
    int *healthy = nullptr, *error = nullptr; ///< Generation controller words; a failed lookup ends the generation.
};
/** @throws std::invalid_argument naming the missing operand or the extent that does not fit the channel. */
void admitEngramExchange(const EngramExchangeArguments &arguments);

/** @brief The launches of one exchange. */
enum class EngramStep : std::uint8_t
{
    Request,   ///< Hash and publish the ids; in a chunk graph only for the first chunk of a prompt.
    Receive,   ///< Wait for the rows, copy them to the card, and keep the last tokens.
    AskAhead,  ///< Chunk only: publish the ids of the chunk behind this one.
};
class IEngramExchange
{
public:
    virtual ~IEngramExchange() = default;
    /** @brief Submit one launch of a decode step, one block, or of a chunk with known live rows. */
    virtual void record(EngramStep step, void *stream, int rows = 1) const = 0;
    /** @brief Record a launch of a chunk graph; the device sizes it before every replay. */
    virtual void record(EngramStep step, void *stream, IChunkSizing &sizing, int role) const = 0;
    virtual LaunchWork work(EngramStep step) const = 0;
};
/** @throws std::invalid_argument for a backend without the exchange. */
std::unique_ptr<const IEngramExchange> prepareEngramExchange(DeviceId device, const EngramExchangeArguments &arguments);
} // namespace llaminar2::deepseek41
