#pragma once
/** @file DeepSeekV4IndexerArithmetic.h
 * @brief The counted Hopper TP query is rounded once, after Hadamard, in the FP8 scorer.
 * Packed MXFP4 keys, decode and verifier arithmetic remain unchanged.
 */
#include "config/DeepSeekV4RoutedPrefillArithmetic.h"
#include <stdexcept>

namespace llaminar2::deepseek4
{
    enum class IndexerArithmetic : unsigned { Exact = 0, HopperDirectQuery = 2 };

    /** @brief Select the query producer and consumer together from the admitted family. */
    constexpr IndexerArithmetic prefillIndexerArithmetic(CountedRoutedArithmetic family) noexcept
    {
        return requiresGroupedRoutedPrefillWorkspace(family) ? IndexerArithmetic::HopperDirectQuery
                                                            : IndexerArithmetic::Exact;
    }

    /** @brief Direct Q cannot extend a prefix built using the old twice-rounded query. */
    template<class Fields>
    void appendIndexerArithmeticFingerprint(Fields &fields, IndexerArithmetic arithmetic)
    {
        switch (arithmetic)
        {
        case IndexerArithmetic::Exact: return;
        case IndexerArithmetic::HopperDirectQuery:
            fields.push_back({"deepseek4_prefill_indexer_arithmetic", "e4m3-direct-query-k128-v1"});
            return;
        }
        throw std::invalid_argument("invalid DeepSeek-V4 indexer prefix arithmetic");
    }

    /** @brief Authenticate both ends of the query graph edge. */
    constexpr std::uint64_t mixIndexerCaptureArithmetic(std::uint64_t signature, IndexerArithmetic mode)
    {
        switch (mode)
        {
        case IndexerArithmetic::Exact: return signature;
        case IndexerArithmetic::HopperDirectQuery: return (signature ^ 0x494e445850380002ull) * 1099511628211ull;
        }
        throw std::invalid_argument("invalid DeepSeek-V4 indexer capture arithmetic");
    }

    /** @brief Validate the sealed arithmetic, including during metadata-only workspace quotes. */
    inline IndexerArithmetic resolveCountedIndexerArithmetic(IndexerArithmetic mode, bool countedSelected,
        bool hopperImage, bool hardwareKnown, int major, int minor)
    {
        if (mode == IndexerArithmetic::Exact) return mode;
        if (mode != IndexerArithmetic::HopperDirectQuery || !countedSelected || !hopperImage ||
            (hardwareKnown && (major != 9 || minor != 0)))
            throw std::invalid_argument("DeepSeek-V4 direct FP8 indexer requires a counted SM90 Hopper TP entry");
        return mode;
    }
}
