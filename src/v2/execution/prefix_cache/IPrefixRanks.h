/**
 * @file IPrefixRanks.h
 * @brief What ranks with equal prefix caches tell each other about their disks.
 */
#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2
{
/**
 * @brief The ranks that hold one shard each of the same cached prompts.
 *
 * They decide alike as long as they know the same. Only their disks can tell
 * them different things: when a transfer ends, whether it worked, and what an
 * earlier server left. All ranks make each of these calls together.
 */
class IPrefixRanks
{
public:
    virtual ~IPrefixRanks() = default;
    /** @return Whether every rank contributes the same value. */
    virtual bool agree(std::uint64_t value) = 0;
    /** @brief Replace every code by the largest one that any rank has in this place. */
    virtual void worst(std::span<std::uint8_t> codes) = 0;
    /** @return The values that every rank has, in the order of the first rank. */
    virtual std::vector<std::uint64_t> common(std::span<const std::uint64_t> values) = 0;
};
} // namespace llaminar2
