/**
 * @file GPUGraphComputeNodeBudget.h
 * @brief Hard compute-node ceilings enforcing Llaminar V2's megakernel paradigm.
 *
 * Two complementary layers enforce the persistent-megakernel architecture
 * without allowlists, warnings, or silent fallbacks:
 *
 * 1. **Backend hard ceiling (`kMaxRecordedGPUGraphComputeNodes = 1024`)**:
 *    Every recorded GPU graph scope (CUDA or ROCm/HIP) must contain at most
 *    1,024 compute (kernel) nodes. Non-compute plumbing nodes (events, empty
 *    barriers, memcpy/memset) do not consume compute budget. Unconditional
 *    child graphs add their compute nodes to the enclosing scope so wrapping
 *    fragmented per-op chains in child graphs cannot bypass the ceiling.
 *    Conditional branches (`IF`/`SWITCH`) are each validated individually and
 *    contribute their worst-case branch to the enclosing scope; `WHILE` bodies
 *    are validated as independent execution scopes while reporting the peak
 *    scope compute-node count for engine-level budgeting.
 *
 * 2. **Engine per-layer megakernel budget (`maxRecordedModelGraphComputeNodes`)**:
 *    Full model graphs covering `L > 0` layers must stay within
 *    `min(1024, 32 + 8 * L)` compute (kernel) nodes (for example, `<= 416` for
 *    48 layers, `<= 128` for 12 layers, `<= 800` for 96 layers). Graphs with
 *    `L == 0` (non-layer utility/helper captures) are bounded by the absolute
 *    1,024 ceiling.
 *
 * Exceeding either ceiling throws `GPUGraphComputeNodeBudgetExceededError` (a
 * `std::runtime_error`) unconditionally at capture, composition, and
 * instantiation boundaries.
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace llaminar2
{
    /**
     * @brief Hard maximum number of compute (kernel) nodes allowed in a single
     *        recorded GPU graph scope.
     */
    inline constexpr std::size_t kMaxRecordedGPUGraphComputeNodes = 1024u;

    /**
     * @brief Fixed non-layer compute-node allowance (embedding, final norm,
     *        LM head, sampling, collective/control wrappers) in model graphs.
     */
    inline constexpr std::size_t kRecordedModelGraphFixedOverheadComputeNodes = 32u;

    /**
     * @brief Maximum compute (kernel) nodes per transformer/MTP layer in a
     *        recorded model GPU graph.
     */
    inline constexpr std::size_t kMaxRecordedModelGraphComputeNodesPerLayer = 8u;

    /**
     * @brief Compute the hard engine-level compute-node budget for a model graph.
     * @param layer_count Distinct transformer/MTP layers present in the captured graph.
     *                    Passing `0` (non-layer utility graph) returns the absolute
     *                    backend ceiling `kMaxRecordedGPUGraphComputeNodes`.
     * @return Hard upper bound on compute (kernel) nodes for this graph.
     */
    [[nodiscard]] constexpr std::size_t maxRecordedModelGraphComputeNodes(
        std::size_t layer_count) noexcept
    {
        if (layer_count == 0u)
            return kMaxRecordedGPUGraphComputeNodes;
        constexpr std::size_t kMaxVariableLayers =
            (kMaxRecordedGPUGraphComputeNodes - kRecordedModelGraphFixedOverheadComputeNodes) /
            kMaxRecordedModelGraphComputeNodesPerLayer;
        if (layer_count >= kMaxVariableLayers)
            return kMaxRecordedGPUGraphComputeNodes;
        return std::min(
            kMaxRecordedGPUGraphComputeNodes,
            kRecordedModelGraphFixedOverheadComputeNodes +
                layer_count * kMaxRecordedModelGraphComputeNodesPerLayer);
    }

    /**
     * @brief Fatal policy exception thrown when a recorded GPU graph exceeds
     *        its hard compute (kernel) node budget.
     */
    class GPUGraphComputeNodeBudgetExceededError : public std::runtime_error
    {
    public:
        GPUGraphComputeNodeBudgetExceededError(
            std::size_t observed_compute_nodes,
            std::size_t max_compute_nodes,
            std::string_view backend_name,
            std::string_view operation_name,
            std::size_t layer_count = 0u)
            : std::runtime_error(formatMessage(
                  observed_compute_nodes,
                  max_compute_nodes,
                  backend_name,
                  operation_name,
                  layer_count)),
              observed_compute_nodes_(observed_compute_nodes),
              max_compute_nodes_(max_compute_nodes),
              layer_count_(layer_count)
        {
        }

        /** @return Total compute (kernel) nodes observed in the rejected graph scope. */
        [[nodiscard]] std::size_t observedComputeNodes() const noexcept
        {
            return observed_compute_nodes_;
        }

        /** @return Hard compute-node budget enforced when the exception was thrown. */
        [[nodiscard]] std::size_t maxComputeNodes() const noexcept
        {
            return max_compute_nodes_;
        }

        /** @return Distinct model layer count for Layer-2 rejections, or 0 for Layer-1 backend rejections. */
        [[nodiscard]] std::size_t layerCount() const noexcept
        {
            return layer_count_;
        }

    private:
        static std::string formatMessage(
            std::size_t observed,
            std::size_t limit,
            std::string_view backend,
            std::string_view operation,
            std::size_t layer_count)
        {
            std::string msg = "Recorded " + std::string(backend) + " GPU graph (" +
                              std::string(operation) + ") contains " +
                              std::to_string(observed) +
                              " compute (kernel) nodes, exceeding the hard megakernel limit of " +
                              std::to_string(limit);
            if (layer_count > 0u)
            {
                msg += " for " + std::to_string(layer_count) + " model layer(s)";
            }
            msg += ". Consolidate fragmented kernels into persistent megakernels.";
            return msg;
        }

        std::size_t observed_compute_nodes_;
        std::size_t max_compute_nodes_;
        std::size_t layer_count_;
    };

    /**
     * @brief Enforce the engine-level per-layer megakernel compute-node budget.
     * @param observed_compute_nodes Observed compute (kernel) nodes in the recorded graph.
     * @param layer_count Distinct transformer/MTP layers covered by the recorded graph (0 for non-layer graphs).
     * @param backend_name Backend identifier ("CUDA", "HIP", "ROCm", etc.).
     * @param operation_name Engine capture/composition boundary name.
     * @throws GPUGraphComputeNodeBudgetExceededError When `observed_compute_nodes` exceeds the budget.
     */
    inline void enforceRecordedModelGraphComputeNodeBudget(
        std::size_t observed_compute_nodes,
        std::size_t layer_count,
        std::string_view backend_name,
        std::string_view operation_name)
    {
        const std::size_t limit = maxRecordedModelGraphComputeNodes(layer_count);
        if (observed_compute_nodes > limit)
        {
            throw GPUGraphComputeNodeBudgetExceededError(
                observed_compute_nodes,
                limit,
                backend_name,
                operation_name,
                layer_count);
        }
    }

    /**
     * @brief Enforce the budget for each layer by itself, so that a few layers of a model fail whenever all of them would.
     *
     * The budget of a complete graph includes a fixed allowance. A graph with few layers can hide several kernels too many for each
     * layer in it: 10 for each of 6 layers fit, and 10 for each of 43 do not. This form works on a graph that the host serves once in
     * every layer. What lies between two of these boundaries is the end of one layer and the beginning of the next, so one layer.
     * A graph that passes stays within maxRecordedModelGraphComputeNodes() with any number of such layers.
     * @param observed_compute_nodes Kernels of the complete graph.
     * @param units Kernels of its parts in their order: before the first boundary, between each two, and behind the last.
     * @param layer_count Layers of the graph.
     * @param backend_name Backend identifier for the message.
     * @param operation_name What was captured, for the message.
     * @throws std::logic_error If there is not one boundary for each layer, so that no part is one layer.
     * @throws GPUGraphComputeNodeBudgetExceededError If a layer, or everything outside the inner parts, needs more than its share.
     */
    inline void enforceEachModelLayerComputeNodeBudget(
        std::size_t observed_compute_nodes,
        std::span<const std::size_t> units,
        std::size_t layer_count,
        std::string_view backend_name,
        std::string_view operation_name)
    {
        const std::string name(operation_name);
        if (!layer_count || units.size() != layer_count + 1u)
            throw std::logic_error(name + ": " + std::to_string(units.size()) + " captured parts do not belong to " + std::to_string(layer_count) + " layers");
        std::size_t inner = 0u;
        for (std::size_t i = 1u; i < layer_count; ++i)
        {
            if (units[i] > kMaxRecordedModelGraphComputeNodesPerLayer)
                throw GPUGraphComputeNodeBudgetExceededError(units[i], kMaxRecordedModelGraphComputeNodesPerLayer, backend_name,
                    name + ", from the experts of layer " + std::to_string(i - 1u) + " to those of layer " + std::to_string(i), 1u);
            inner += units[i];
        }
        // The first and the last part hold one layer together, besides everything that belongs to none.
        constexpr std::size_t outside = kRecordedModelGraphFixedOverheadComputeNodes + kMaxRecordedModelGraphComputeNodesPerLayer;
        if (observed_compute_nodes < inner || observed_compute_nodes - inner > outside)
            throw GPUGraphComputeNodeBudgetExceededError(observed_compute_nodes - inner, outside, backend_name, name + ", outside its inner layers", 1u);
    }

    /**
     * @brief Count distinct model layers (`layer<N>`, `layer_<N>`, `blk.<N>.`, `MTP<D>`)
     *        referenced by a `ComputeGraph`'s stage/node names.
     * @param node_names Ordered stage/node identifiers from a `ComputeGraph` or segment.
     * @return Number of distinct `(layer_kind, layer_index)` pairs found (0 if none).
     */
    [[nodiscard]] inline std::size_t countDistinctModelLayersInComputeGraph(
        std::span<const std::string> node_names)
    {
        std::unordered_set<std::uint64_t> distinct_layers;
        const auto is_digit = [](char c) noexcept -> bool {
            return c >= '0' && c <= '9';
        };
        const auto record_prefix = [&](std::string_view sv,
                                       std::string_view prefix,
                                       std::uint64_t kind,
                                       bool require_dot_after) -> bool {
            if (!sv.starts_with(prefix))
                return false;
            std::size_t pos = prefix.size();
            if (pos >= sv.size() || !is_digit(sv[pos]))
                return false;
            std::uint64_t index = 0u;
            while (pos < sv.size() && is_digit(sv[pos]))
            {
                const std::uint64_t digit = static_cast<std::uint64_t>(sv[pos] - '0');
                if (index > (UINT64_MAX - digit) / 10u)
                    return false;
                index = index * 10u + digit;
                ++pos;
            }
            if (require_dot_after)
            {
                if (pos >= sv.size() || sv[pos] != '.')
                    return false;
            }
            else if (pos < sv.size() && sv[pos] != '_' && sv[pos] != '.' && sv[pos] != '/' && sv[pos] != ':')
            {
                return false;
            }
            distinct_layers.insert((kind << 56u) | (index & ((1ULL << 56u) - 1ULL)));
            return true;
        };

        for (const std::string &name : node_names)
        {
            const std::string_view full(name);
            if (record_prefix(full, "layer_", 0u, false) ||
                record_prefix(full, "layer", 0u, false) ||
                record_prefix(full, "blk.", 0u, true) ||
                record_prefix(full, "mtp_layer_", 1u, false) ||
                record_prefix(full, "mtp_layer", 1u, false) ||
                record_prefix(full, "MTP", 1u, false))
            {
                continue;
            }
            // Also inspect path-delimited sub-components (e.g., "segment/layer3_attn").
            for (std::size_t pos = 0u; pos < full.size(); ++pos)
            {
                if (full[pos] != '/' && full[pos] != ':')
                    continue;
                const std::string_view tail = full.substr(pos + 1u);
                if (record_prefix(tail, "layer_", 0u, false) ||
                    record_prefix(tail, "layer", 0u, false) ||
                    record_prefix(tail, "blk.", 0u, true) ||
                    record_prefix(tail, "mtp_layer_", 1u, false) ||
                    record_prefix(tail, "mtp_layer", 1u, false) ||
                    record_prefix(tail, "MTP", 1u, false))
                {
                    break;
                }
            }
        }
        return distinct_layers.size();
    }

    namespace detail
    {
        /** @brief Classification of one native GPU graph node for compute-node budgeting. */
        enum class GPUGraphNodeCategory
        {
            NonCompute,
            Compute,
            ChildGraph,
            ConditionalIf,
            ConditionalSwitch,
            ConditionalWhile,
        };

        /**
         * @brief Summary of compute (kernel) node counts across a graph and any
         *        independent nested `WHILE` scopes.
         */
        struct GPUGraphComputeNodeCounts
        {
            std::size_t scope_compute_nodes = 0u;      ///< Compute nodes in this scope (including child/IF/SWITCH worst-case).
            std::size_t peak_scope_compute_nodes = 0u; ///< Max across this scope and any independent `WHILE` body scopes.
        };

        /**
         * @brief Enforce the hard recorded GPU graph compute-node ceiling.
         * @param observed_compute_nodes Count of compute (kernel) nodes in the graph scope.
         * @param backend_name Backend identifier ("CUDA", "ROCm", etc.) for diagnostics.
         * @param operation_name Lifecycle boundary ("endCapture", "instantiate", etc.).
         * @param max_compute_nodes Hard upper bound (defaults to `kMaxRecordedGPUGraphComputeNodes`).
         * @throws GPUGraphComputeNodeBudgetExceededError When `observed_compute_nodes > max_compute_nodes`.
         */
        inline void enforceRecordedGPUGraphComputeNodeBudget(
            std::size_t observed_compute_nodes,
            std::string_view backend_name,
            std::string_view operation_name,
            std::size_t max_compute_nodes = kMaxRecordedGPUGraphComputeNodes)
        {
            if (observed_compute_nodes > max_compute_nodes)
            {
                throw GPUGraphComputeNodeBudgetExceededError(
                    observed_compute_nodes,
                    max_compute_nodes,
                    backend_name,
                    operation_name);
            }
        }

        template <typename API>
        GPUGraphComputeNodeCounts countAndEnforceRecordedGPUGraphComputeNodesImpl(
            typename API::Graph graph,
            std::string_view backend_name,
            std::string_view operation_name,
            std::span<const typename API::Node> selected_nodes,
            std::size_t max_compute_nodes,
            std::size_t depth,
            std::unordered_set<typename API::Graph> &active_graphs)
        {
            using Graph = typename API::Graph;
            using Node = typename API::Node;

            constexpr std::size_t kMaxGraphNestingDepth = 32u;
            if (!graph)
                throw std::runtime_error(
                    "GPU graph compute-node budget check received null graph in " +
                    std::string(backend_name) + "::" + std::string(operation_name));
            if (depth > kMaxGraphNestingDepth)
                throw std::runtime_error(
                    "GPU graph compute-node budget check exceeded maximum graph nesting depth in " +
                    std::string(backend_name) + "::" + std::string(operation_name));
            if (!active_graphs.insert(graph).second)
                throw std::runtime_error(
                    "GPU graph compute-node budget check detected cyclic child graph in " +
                    std::string(backend_name) + "::" + std::string(operation_name));

            struct ActiveScopeGuard
            {
                std::unordered_set<Graph> &set;
                Graph handle;
                ~ActiveScopeGuard() { set.erase(handle); }
            } scope_guard{active_graphs, graph};

            const auto require = [&](auto status, const char *step) {
                if (status != API::success)
                {
                    throw std::runtime_error(
                        std::string(backend_name) + " compute-node budget check failed at " +
                        step + " (" + std::string(operation_name) + "): " +
                        API::errorString(status));
                }
            };

            std::vector<Node> enumerated_nodes;
            std::span<const Node> nodes = selected_nodes;
            if (nodes.empty())
            {
                std::size_t node_count = 0u;
                require(API::nodes(graph, nullptr, &node_count), "node count");
                enumerated_nodes.resize(node_count);
                if (node_count > 0u)
                {
                    std::size_t observed = node_count;
                    require(API::nodes(graph, enumerated_nodes.data(), &observed), "node enumeration");
                    if (observed != node_count)
                        throw std::runtime_error(
                            std::string(backend_name) +
                            " compute-node budget check observed unstable node count during " +
                            std::string(operation_name));
                }
                nodes = enumerated_nodes;
            }

            std::size_t compute_nodes = 0u;
            std::size_t peak_scope_nodes = 0u;
            for (const Node node : nodes)
            {
                if (!node)
                    throw std::runtime_error(
                        std::string(backend_name) +
                        " compute-node budget check encountered null node during " +
                        std::string(operation_name));
                GPUGraphNodeCategory category = GPUGraphNodeCategory::NonCompute;
                require(API::classify(node, &category), "node type");
                switch (category)
                {
                case GPUGraphNodeCategory::NonCompute:
                    break;
                case GPUGraphNodeCategory::Compute:
                    ++compute_nodes;
                    break;
                case GPUGraphNodeCategory::ChildGraph:
                {
                    Graph child = nullptr;
                    require(API::childGraph(node, &child), "child graph");
                    const auto child_counts =
                        countAndEnforceRecordedGPUGraphComputeNodesImpl<API>(
                            child,
                            backend_name,
                            operation_name,
                            {},
                            max_compute_nodes,
                            depth + 1u,
                            active_graphs);
                    compute_nodes += child_counts.scope_compute_nodes;
                    peak_scope_nodes = std::max(peak_scope_nodes, child_counts.peak_scope_compute_nodes);
                    break;
                }
                case GPUGraphNodeCategory::ConditionalIf:
                case GPUGraphNodeCategory::ConditionalSwitch:
                {
                    std::vector<Graph> branches;
                    require(API::conditionalGraphs(node, branches), "conditional branches");
                    std::size_t worst_branch = 0u;
                    for (const Graph branch : branches)
                    {
                        if (!branch)
                            continue;
                        const auto branch_counts =
                            countAndEnforceRecordedGPUGraphComputeNodesImpl<API>(
                                branch,
                                backend_name,
                                operation_name,
                                {},
                                max_compute_nodes,
                                depth + 1u,
                                active_graphs);
                        worst_branch = std::max(worst_branch, branch_counts.scope_compute_nodes);
                        peak_scope_nodes = std::max(peak_scope_nodes, branch_counts.peak_scope_compute_nodes);
                    }
                    compute_nodes += worst_branch;
                    break;
                }
                case GPUGraphNodeCategory::ConditionalWhile:
                {
                    std::vector<Graph> bodies;
                    require(API::conditionalGraphs(node, bodies), "conditional while body");
                    for (const Graph body : bodies)
                    {
                        if (!body)
                            continue;
                        const auto body_counts =
                            countAndEnforceRecordedGPUGraphComputeNodesImpl<API>(
                                body,
                                backend_name,
                                operation_name,
                                {},
                                max_compute_nodes,
                                depth + 1u,
                                active_graphs);
                        peak_scope_nodes = std::max(peak_scope_nodes, body_counts.peak_scope_compute_nodes);
                    }
                    break;
                }
                }
            }

            enforceRecordedGPUGraphComputeNodeBudget(
                compute_nodes, backend_name, operation_name, max_compute_nodes);
            peak_scope_nodes = std::max(peak_scope_nodes, compute_nodes);
            return GPUGraphComputeNodeCounts{
                .scope_compute_nodes = compute_nodes,
                .peak_scope_compute_nodes = peak_scope_nodes,
            };
        }

        /**
         * @brief Count compute (kernel) nodes in a recorded GPU graph and throw
         *        if any execution scope exceeds `max_compute_nodes`.
         *
         * @return Detailed `{scope_compute_nodes, peak_scope_compute_nodes}`.
         */
        template <typename API>
        GPUGraphComputeNodeCounts countAndEnforceRecordedGPUGraphComputeNodesDetailed(
            typename API::Graph graph,
            std::string_view backend_name,
            std::string_view operation_name,
            std::span<const typename API::Node> selected_nodes = {},
            std::size_t max_compute_nodes = kMaxRecordedGPUGraphComputeNodes)
        {
            std::unordered_set<typename API::Graph> active_graphs;
            return countAndEnforceRecordedGPUGraphComputeNodesImpl<API>(
                graph,
                backend_name,
                operation_name,
                selected_nodes,
                max_compute_nodes,
                0u,
                active_graphs);
        }

        /**
         * @brief Count compute (kernel) nodes in a recorded GPU graph and throw
         *        if any execution scope exceeds `max_compute_nodes`.
         *
         * @return Peak compute (kernel) node count across this scope and any
         *         independent `WHILE` body scopes. For graphs without `WHILE`
         *         nodes, this equals the enclosing scope's compute-node count.
         * @throws GPUGraphComputeNodeBudgetExceededError When the budget is exceeded.
         * @throws std::runtime_error When native graph enumeration fails or is malformed.
         */
        template <typename API>
        std::size_t countAndEnforceRecordedGPUGraphComputeNodes(
            typename API::Graph graph,
            std::string_view backend_name,
            std::string_view operation_name,
            std::span<const typename API::Node> selected_nodes = {},
            std::size_t max_compute_nodes = kMaxRecordedGPUGraphComputeNodes)
        {
            return countAndEnforceRecordedGPUGraphComputeNodesDetailed<API>(
                       graph,
                       backend_name,
                       operation_name,
                       selected_nodes,
                       max_compute_nodes)
                .peak_scope_compute_nodes;
        }
    } // namespace detail
} // namespace llaminar2
