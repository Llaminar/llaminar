/**
 * @file ImmutableRowTableHostPlacement.h
 * @brief Immutable RAM locality policy, separate from the process CPU allocator.
 *
 * Task policy preserves Linux inherited affinity/memory policy and first touch;
 * it makes no exact-node promise. Exact-node policy certifies fresh RAM before
 * source reads. Neither policy changes PMA identities, budgets or mmap page-cache
 * locality. Rank observation -1 means whole-host/task policy, never node zero.
 * A table that no node of the host can hold alone lies on several nodes in fixed
 * parts. The reading rank maps all of them as one range; the memory of each part
 * is charged to the rank that owns its node.
 */
#pragma once
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
namespace llaminar2
{
/** @brief Setup-only native-table RAM placement; owns no storage or capacity. */
class ImmutableRowTableHostPlacement final
{
public:
    /** @brief Trailing bytes of the table in the memory of another rank of the same host. */
    struct LentPart
    {
        int world_rank = -1;    ///< Rank whose admission pays for the bytes and holds their claim.
        int node = -1;          ///< Exact NUMA node of that rank.
        std::size_t bytes = 0;  ///< Whole pages.
        bool operator==(const LentPart &) const = default;
    };
    /** @return Explicit inherited Linux task/system first-touch policy. */
    static ImmutableRowTableHostPlacement taskPolicy() noexcept { return ImmutableRowTableHostPlacement(std::nullopt); }
    /**
     * @brief Require physical placement on one exact node before source reads.
     * @param node Nonnegative observed physical NUMA node.
     * @return Checked immutable exact-node policy.
     * @throws std::invalid_argument If the node is negative.
     */
    static ImmutableRowTableHostPlacement onNode(int node)
    {
        if (node < 0) throw std::invalid_argument("Native table locality requires a nonnegative exact NUMA node");
        return ImmutableRowTableHostPlacement(node);
    }
    /**
     * @brief Project the canonical rank observation without inventing an allocator.
     * @param node Whole-host -1 or an exact nonnegative NUMA affinity.
     * @return Explicit task policy or checked exact-node policy.
     * @throws std::invalid_argument For sentinel values below -1.
     */
    static ImmutableRowTableHostPlacement fromObservedNUMANode(int node)
    {
        return node == -1 ? taskPolicy() : onNode(node);
    }
    /** @return Exact node when requested; absence deliberately promises no locality. */
    std::optional<int> numaNode() const noexcept { return node_; }
    /**
     * @brief Put the end of the table on other nodes.
     * @param parts Lent parts in table order; what is in front of them stays on this exact node.
     * @throws std::invalid_argument Without an exact node, or for an empty or repeated part.
     */
    ImmutableRowTableHostPlacement withLentParts(std::vector<LentPart> parts) const
    {
        if (!node_) throw std::invalid_argument("Only a table with an exact home node can lie on several nodes");
        for (std::size_t i = 0; i < parts.size(); ++i)
        {
            if (parts[i].world_rank < 0 || parts[i].node < 0 || parts[i].node == *node_ || !parts[i].bytes)
                throw std::invalid_argument("A lent part of a table needs another node of the host, its rank and bytes");
            for (std::size_t j = 0; j < i; ++j)
                if (parts[j].node == parts[i].node || parts[j].world_rank == parts[i].world_rank)
                    throw std::invalid_argument("A table has one lent part per rank and node");
        }
        auto result = *this;
        result.lent_ = std::move(parts);
        return result;
    }
    /** @return Trailing parts on other nodes, in table order; usually none. */
    const std::vector<LentPart> &lentParts() const noexcept { return lent_; }
    /** @return Bytes of a table of @p total bytes that the reading rank pays for. @throws std::invalid_argument When the parts exceed the table. */
    std::size_t homeBytes(std::size_t total) const
    {
        for (const auto &part : lent_)
        {
            if (part.bytes > total) throw std::invalid_argument("The lent parts of a table exceed its bytes");
            total -= part.bytes;
        }
        return total;
    }
    /** @return Whether first touch follows the existing Linux task/system policy. */
    bool usesTaskPolicy() const noexcept { return !node_; }
    bool operator==(const ImmutableRowTableHostPlacement &) const = default;
private:
    /** @brief Only checked factories may construct the immutable policy. */
    explicit ImmutableRowTableHostPlacement(std::optional<int> node) noexcept : node_(node) {}
    std::optional<int> node_;
    std::vector<LentPart> lent_;
};
}
