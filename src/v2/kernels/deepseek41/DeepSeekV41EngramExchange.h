/**
 * @file DeepSeekV41EngramExchange.h
 * @brief The n-gram rows of one GPU decode step: hash on the card, rows from host memory.
 *
 * The table is far larger than a card, so its rows come from the host inside the step, over the retained lookup protocol of
 * execution/qwen4exp/ImmutableLookupProtocol.h. The card hashes the token with its predecessors, publishes the ids of all n-gram
 * layers in one transaction, and keeps the token for later positions. A CPU worker copies the rows. The first n-gram layer waits
 * for them once; no later layer waits. The token itself never leaves the card.
 */
#pragma once

#include "DeepSeekV41Kernels.h"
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

/** @brief Device operands of both exchange launches. */
struct EngramExchangeArguments
{
    EngramHash hash;
    const std::int32_t *token = nullptr;    ///< [1] vocabulary id of this row.
    const std::int32_t *position = nullptr; ///< [1] its absolute position.
    std::int32_t *history = nullptr;        ///< [order - 1] compressed ids; position p in slot p % (order - 1).
    qwen4exp::ImmutableLookupDeviceView channel;
    const std::uint64_t *generation = nullptr;
    qwen4exp::ImmutableLookupDeviceState *state = nullptr;
    std::byte *nativeRows = nullptr;        ///< [rows, rowBytes] device copy in the table's own encoding.
    int *healthy = nullptr, *error = nullptr; ///< Generation controller words; a failed lookup ends the generation.
};
/** @throws std::invalid_argument naming the missing operand or the extent that does not fit the channel. */
void admitEngramExchange(const EngramExchangeArguments &arguments);

/** @brief Both launches of one step, one block each. */
class IEngramExchange
{
public:
    virtual ~IEngramExchange() = default;
    /** @brief Hash, publish the ids and keep the token. */
    virtual void request(void *stream) const = 0;
    /** @brief Wait for the rows and copy them to the card. */
    virtual void receive(void *stream) const = 0;
};
/** @throws std::invalid_argument for a backend without the exchange. */
std::unique_ptr<const IEngramExchange> prepareEngramExchange(DeviceId device, const EngramExchangeArguments &arguments);
} // namespace llaminar2::deepseek41
