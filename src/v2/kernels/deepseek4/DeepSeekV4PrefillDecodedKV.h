/**
 * @file DeepSeekV4PrefillDecodedKV.h
 * @brief Participant-local operand image for the counted Hopper sparse prefill program.
 *
 * Capacity is a physical admission quote, never a launch extent. Live records
 * occupy [compressed prefix, chronological carried raw, current chunk]. The
 * packed KV cache remains the owner across chunks; this image is fully produced
 * and consumed by a single cooperative attention launch.
 */
#pragma once

#include "DeepSeekV4KVFormat.h"
#include "DeepSeekV4PrefillArithmetic.h"

#include <cstddef>
#include <limits>
#include <stdexcept>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DSV4_DECODED_KV_HD __host__ __device__
#else
#define DSV4_DECODED_KV_HD
#endif

namespace llaminar2::deepseek4
{
    inline constexpr char kPrefillDecodedKVBank[] = "dsv4.prefill.decoded_kv";
    inline constexpr unsigned kDecodedKVAlignment = 256;

    /** @brief The published packed-key operand truncation, not another BF16 rounding step. */
    DSV4_DECODED_KV_HD inline std::uint16_t prefillDecodedKVE4M3Operand(std::uint8_t code, float binaryScale)
    {
        return static_cast<std::uint16_t>(qat::bitsOf(qat::mulRn(qat::decodeE4M3(code), binaryScale)) >> 16);
    }

    /** @brief Stable byte envelope for the largest serial layer using the bank. */
    class PrefillDecodedKVLayout
    {
    public:
        PrefillDecodedKVLayout(int headDim, int poolRows, int window, int chunkCapacity)
        {
            if (headDim <= 0 || headDim > 512 || headDim % 2 || poolRows < 0 || window <= 0 || chunkCapacity <= 0 ||
                std::size_t(poolRows) + std::size_t(window) + std::size_t(chunkCapacity) > std::numeric_limits<int>::max())
                throw std::invalid_argument("DeepSeek-V4 decoded KV workspace has invalid capacity geometry");
            rowWords_ = (static_cast<unsigned>(headDim) + 7u) & ~7u;
            poolRows_ = static_cast<unsigned>(poolRows);
            window_ = static_cast<unsigned>(window);
            chunkCapacity_ = static_cast<unsigned>(chunkCapacity);
            if (std::size_t(totalRows()) > std::numeric_limits<std::size_t>::max() / rowBytes())
                throw std::overflow_error("DeepSeek-V4 decoded KV workspace byte count overflow");
        }

        DSV4_DECODED_KV_HD constexpr unsigned rowWords() const noexcept { return rowWords_; }
        DSV4_DECODED_KV_HD constexpr unsigned rowBytes() const noexcept { return rowWords_ * sizeof(std::uint16_t); }
        DSV4_DECODED_KV_HD constexpr unsigned poolRows() const noexcept { return poolRows_; }
        DSV4_DECODED_KV_HD constexpr unsigned window() const noexcept { return window_; }
        DSV4_DECODED_KV_HD constexpr unsigned chunkCapacity() const noexcept { return chunkCapacity_; }
        DSV4_DECODED_KV_HD constexpr unsigned totalRows() const noexcept { return poolRows_ + window_ + chunkCapacity_; }
        constexpr std::size_t bytes() const noexcept { return std::size_t(totalRows()) * rowBytes(); }

    private:
        unsigned rowWords_, poolRows_, window_, chunkCapacity_;
    };

    /** @brief Live row IDs within one invocation; no prefixes survive this scope. */
    struct PrefillDecodedKVWork
    {
        unsigned compressed, carry, current;
        DSV4_DECODED_KV_HD constexpr unsigned rawBase() const noexcept { return compressed; }
        DSV4_DECODED_KV_HD constexpr unsigned total() const noexcept { return compressed + carry + current; }
    };

    /** @brief Authenticated contiguous nonnegative positions and a positive window are supplied by admission; ratio zero has no compressed keys. */
    DSV4_DECODED_KV_HD constexpr PrefillDecodedKVWork prefillDecodedKVWork(unsigned first, unsigned rows,
        unsigned ratio, unsigned window) noexcept
    {
        if (rows == 0) return {};
        return {ratio ? (first + rows) / ratio : 0u, first < window ? first : window - 1u, rows};
    }

    /** @brief Actual resident cooperative grid. Every CTA either produces a live record or owns a live head tile. */
    DSV4_DECODED_KV_HD constexpr unsigned prefillDecodedKVGrid(PrefillDecodedKVWork work, unsigned groups,
        unsigned producerWarps, unsigned resident) noexcept
    {
        const unsigned producer = (work.total() + producerWarps - 1u) / producerWarps;
        const unsigned consumer = work.current * groups;
        const unsigned useful = producer > consumer ? producer : consumer;
        return useful < resident ? useful : resident;
    }
}

#undef DSV4_DECODED_KV_HD
