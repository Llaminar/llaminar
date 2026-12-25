/**
 * @file DeepSeekV4DSparkCPUExactTarget.h
 * @brief Cold arena inventory and retained CPU target verifier shapes for one original participant.
 *
 * All leaf widths share the original target arena, cache and prepared weights.
 * Declaring capacity creates no state authority and executes no rows.
 */
#pragma once

#include "DeepSeekV4VerifierWorkspace.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace llaminar2 { class TensorBase; class BufferArena; class DeepSeekV4Config; class DeepSeekV4Graph; class IKVCache; }
namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;

/** @brief Exact additional roots of the prepared CPU verifier, excluding shared target and tape roots. */
class DSparkCPUExactTargetStorage final
{
public:
    /**
     * @brief Declare immutable graph-family capacity from the admitted paired target.
     * @param manifest Active or cold-quoted pair describing vocabulary, block and retention.
     * @param target Authenticated target model geometry, not the draft block geometry.
     * @param device Exact CPU participant.
     * @param contextLimit Admitted target request horizon, not the GGUF maximum.
     * @param maxRows Retained verifier rows including the anchor.
     */
    DSparkCPUExactTargetStorage(const DeepSeekV4DrafterManifest &manifest, const DeepSeekV4Config &target,
        DeviceId device, int contextLimit, int maxRows);

    /** @return Additional physical roots the PMA admits by the ordinary CPU arena declaration law. */
    [[nodiscard]] std::span<const GraphArenaStorageEntry> operands() const noexcept { return operands_; }
    /** @return The identical pending workspace used by construction and accepted state publication. */
    [[nodiscard]] const std::shared_ptr<const DeepSeekV4VerifierWorkspace> &pending() const noexcept { return pending_; }

    /**
     * @brief Require every declared operand and pending root on the same materialized participant arena.
     * @param arena Original arena; no view can substitute for a physical declaration.
     * @throws std::invalid_argument If any declaration is absent, foreign, aliased or reinterpreted.
     */
    void requireMaterialized(const BufferArena &arena) const;

private:
    std::shared_ptr<const DeepSeekV4VerifierWorkspace> pending_;
    std::array<GraphArenaStorageEntry, 3> operands_;
};

/** @brief Fixed exact-width CPU verifier leaves sharing the original prepared source and cache. */
class DSparkCPUExactTargetFamily final
{
public:
    /**
     * @brief Retain exact target forwards for every admitted positive row count.
     * @param original Original paired target definition with materialized arena and HC tape.
     * @param cache Original cache to which that target attached its layer state.
     * @param storage Sealed additional roots admitted and realized by the same arena.
     * @details No execution, new cache or workspace allocation occurs. The caller adds
     * the leaves to its existing serial workspace family before any invocation.
     */
    DSparkCPUExactTargetFamily(const DeepSeekV4Graph &original, IKVCache &cache, const DSparkCPUExactTargetStorage &storage);
    /** @brief Retire all retained leaves ahead of their borrowed graph builder. */
    ~DSparkCPUExactTargetFamily();
    DSparkCPUExactTargetFamily(const DSparkCPUExactTargetFamily &) = delete;
    DSparkCPUExactTargetFamily &operator=(const DSparkCPUExactTargetFamily &) = delete;
    /** @return Exact retained graph for the positive live verifier width. */
    [[nodiscard]] ComputeGraph &leaf(int rows);
    /** @return The ordered family from width one through the admitted maximum. */
    [[nodiscard]] std::span<ComputeGraph> leaves() noexcept { return leaves_; }

private:
    friend class DSparkCPUAcceptedState; ///< Accepted publication may borrow only these exact original bindings.
    IKVCache &cache_;
    std::shared_ptr<const DeepSeekV4DrafterManifest> manifest_;
    std::unique_ptr<DeepSeekV4Graph> verifier_;
    TensorBase *embedding_ = nullptr; ///< Target token embedding, borrowed by a NextN context append.
    std::vector<ComputeGraph> leaves_;
};
} // namespace llaminar2::deepseek4
