/**
 * @file HIPGraphCapture.cpp
 * @brief HIP graph capture, replay, composition, and resident-memory accounting.
 *
 * Retained HIP executables keep opaque driver-owned state outside BufferArena.
 * Instantiation therefore records its setup-only free-VRAM delta alongside the
 * exact native node count. Capacity planning consumes the same graph-family
 * model as CUDA, while these observations prove that the backend-specific
 * driver remains inside the admitted envelope. No memory query occurs during
 * graph replay or inference. Successful cold setup timings are diagnostics;
 * native failures and invalid accounting remain errors regardless of duration.
 * The same owner-only completion-edge reduction as CUDA runs before native
 * compilation; replay never walks or edits the retained dependency graph.
 * Setup-only kernel inspection distinguishes registered host stubs from
 * admitted module handles and retains each representation's typed resource APIs.
 * Expected registry misses belong only to their inspection query: inspection
 * rejects pre-existing HIP errors and consumes its own precise module probe miss
 * before resolving resources, leaving genuine query/launch failures observable.
 * A context-owned projection lease encloses native begin/end, including abort,
 * so another parent cannot reuse forked streams before HIP releases membership.
 */

#ifdef HAVE_ROCM

#include "backends/detail/GPUFlatGraphInspection.h"
#include "HIPGraphCapture.h"
#include "AMDDeviceContext.h"
#include "../GPUGraphComputeNodeBudget.h"
#include "../GPUGraphKernelCensus.h"
#include "../NativeParallelGraphBranch.h"
#include "../NativeGraphDependencyReduction.h"
#include "HIPGraphTimelineKernels.h"
#include "../../utils/Logger.h"
#include "../../utils/VramBillOfMaterials.h"
#include "../../planning/PhysicalMemoryAuthority.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace llaminar2
{
    namespace
    {
        /** @brief HIP native graph adapter for the hard compute-node ceiling. */
        struct HIPComputeNodeBudgetAPI
        {
            using Graph = hipGraph_t;
            using Node = hipGraphNode_t;
            using Error = hipError_t;
            static constexpr Error success = hipSuccess;

            static const char *errorString(Error status) { return hipGetErrorString(status); }

            static Error nodes(Graph graph, Node *out, std::size_t *count)
            {
                return hipGraphGetNodes(graph, out, count);
            }

            static Error classify(Node node, detail::GPUGraphNodeCategory *out)
            {
                hipGraphNodeType type{};
                const hipError_t status = hipGraphNodeGetType(node, &type);
                if (status != hipSuccess)
                    return status;
                switch (type)
                {
                case hipGraphNodeTypeKernel:
                    *out = detail::GPUGraphNodeCategory::Compute;
                    return hipSuccess;
                case hipGraphNodeTypeGraph:
                    *out = detail::GPUGraphNodeCategory::ChildGraph;
                    return hipSuccess;
                default:
                    *out = detail::GPUGraphNodeCategory::NonCompute;
                    return hipSuccess;
                }
            }

            static Error childGraph(Node node, Graph *out)
            {
                return hipGraphChildGraphNodeGetGraph(node, out);
            }

            static Error conditionalGraphs(Node, std::vector<Graph> &out)
            {
                out.clear();
                return hipSuccess;
            }
        };

        /** @brief HIP's ordinary completion-edge ABI for the shared setup pass. */
        struct HIPDependencyReductionAPI
        {
            using Graph = hipGraph_t;
            using Node = hipGraphNode_t;
            /** @brief HIP's edge enumeration API exposes only default edges. */
            struct EdgeData {};
            static constexpr auto success = hipSuccess;
            static constexpr auto nodes = hipGraphGetNodes;
            static constexpr auto errorString = hipGetErrorString;

            /** @brief Read the current owner graph's complete edge inventory. */
            static hipError_t edges(Graph graph, Node *from, Node *to,
                                    EdgeData *, std::size_t *count)
            {
                return hipGraphGetEdges(graph, from, to, count);
            }

            /** @brief Ordinary HIP dependencies publish complete producer work. */
            static detail::NativeDependencyKind kind(const EdgeData &)
            {
                return detail::NativeDependencyKind::FullCompletion;
            }

            /** @brief Remove exactly the completion edges proved redundant. */
            static hipError_t remove(Graph graph, const Node *from, const Node *to,
                                     const EdgeData *, std::size_t count)
            {
                return hipGraphRemoveDependencies(graph, from, to, count);
            }
        };

        /**
         * @brief Result of importing one captured HIP graph into another graph.
         *
         * A graph fragment may end in more than one independent leaf. Keeping
         * the complete leaf frontier lets the next timeline operation depend
         * on every outstanding branch instead of inventing a serial tail.
         */
        struct ImportedHIPGraph
        {
            std::vector<hipGraphNode_t> leaves;
            std::size_t node_count = 0u;
        };

        /**
         * @brief Append a node once while retaining deterministic order.
         * @param nodes Destination dependency/frontier list.
         * @param node Non-null HIP graph node to append if it is not present.
         */
        void appendUniqueNode(
            std::vector<hipGraphNode_t> &nodes,
            hipGraphNode_t node)
        {
            if (node != nullptr &&
                std::find(nodes.begin(), nodes.end(), node) == nodes.end())
            {
                nodes.push_back(node);
            }
        }

        /**
         * @brief Clone one non-child HIP node into a destination graph.
         *
         * The accepted node families are exactly the stable device-resident
         * families permitted in retained inference fragments. Host callbacks,
         * graph allocation/free, and HIP's beta batch-memory nodes are rejected:
         * importing them would hide a hot-path ownership, allocation, or
         * dependency-ordering violation.
         *
         * @param source_node Immutable node whose launch parameters are read.
         * @param destination_graph Graph receiving the new native node.
         * @param dependencies Destination-graph nodes that must complete first.
         * @param destination_node Receives the newly-created node.
         * @param error Receives a precise diagnostic on failure.
         * @param node_path Human-readable source location for diagnostics.
         * @return true when the node was cloned successfully.
         */
        bool cloneSupportedHipNode(
            hipGraphNode_t source_node,
            hipGraph_t destination_graph,
            const std::vector<hipGraphNode_t> &dependencies,
            hipGraphNode_t &destination_node,
            std::string &error,
            const std::string &node_path)
        {
            hipGraphNodeType type = hipGraphNodeTypeCount;
            hipError_t status = hipGraphNodeGetType(source_node, &type);
            if (status != hipSuccess)
            {
                error = "hipGraphNodeGetType failed at " + node_path +
                        ": " + hipGetErrorString(status);
                return false;
            }

            const hipGraphNode_t *dependency_data =
                dependencies.empty() ? nullptr : dependencies.data();
            const std::size_t dependency_count = dependencies.size();
            switch (type)
            {
            case hipGraphNodeTypeKernel:
            {
                hipKernelNodeParams params{};
                status = hipGraphKernelNodeGetParams(source_node, &params);
                if (status == hipSuccess)
                {
                    status = hipGraphAddKernelNode(
                        &destination_node,
                        destination_graph,
                        dependency_data,
                        dependency_count,
                        &params);
                }
                break;
            }
            case hipGraphNodeTypeMemcpy:
            {
                hipMemcpy3DParms params{};
                status = hipGraphMemcpyNodeGetParams(source_node, &params);
                if (status == hipSuccess)
                {
                    const bool is_linear_copy =
                        params.srcArray == nullptr &&
                        params.dstArray == nullptr &&
                        params.srcPtr.ptr != nullptr &&
                        params.dstPtr.ptr != nullptr &&
                        params.srcPos.x == 0u &&
                        params.srcPos.y == 0u &&
                        params.srcPos.z == 0u &&
                        params.dstPos.x == 0u &&
                        params.dstPos.y == 0u &&
                        params.dstPos.z == 0u &&
                        params.extent.width > 0u &&
                        params.extent.height == 1u &&
                        params.extent.depth == 1u;
                    if (is_linear_copy)
                    {
                        /* Stream capture represents hipMemcpyAsync as HIP's
                         * specialized 1D node. Re-importing that node through
                         * the generic 3D API loses the runtime's effective
                         * peer/mapped-memory classification. On gfx906 the
                         * resulting node advertises AQL packet capture but can
                         * produce no packet, causing ROCm 7.1 to instantiate a
                         * successful executable that replays no work. Preserve
                         * the linear operation as a 1D node so HIP selects the
                         * exact copy engine and packet-capture policy from the
                         * source and destination allocations. */
                        status = hipGraphAddMemcpyNode1D(
                            &destination_node,
                            destination_graph,
                            dependency_data,
                            dependency_count,
                            params.dstPtr.ptr,
                            params.srcPtr.ptr,
                            params.extent.width,
                            params.kind);
                    }
                    else
                    {
                        status = hipGraphAddMemcpyNode(
                            &destination_node,
                            destination_graph,
                            dependency_data,
                            dependency_count,
                            &params);
                    }
                }
                break;
            }
            case hipGraphNodeTypeMemset:
            {
                hipMemsetParams params{};
                status = hipGraphMemsetNodeGetParams(source_node, &params);
                if (status == hipSuccess)
                {
                    status = hipGraphAddMemsetNode(
                        &destination_node,
                        destination_graph,
                        dependency_data,
                        dependency_count,
                        &params);
                }
                break;
            }
            case hipGraphNodeTypeEmpty:
                status = hipGraphAddEmptyNode(
                    &destination_node,
                    destination_graph,
                    dependency_data,
                    dependency_count);
                break;
            case hipGraphNodeTypeWaitEvent:
            {
                hipEvent_t event = nullptr;
                status = hipGraphEventWaitNodeGetEvent(source_node, &event);
                if (status == hipSuccess && event != nullptr)
                {
                    status = hipGraphAddEventWaitNode(
                        &destination_node,
                        destination_graph,
                        dependency_data,
                        dependency_count,
                        event);
                }
                else if (status == hipSuccess)
                {
                    status = hipErrorInvalidValue;
                }
                break;
            }
            case hipGraphNodeTypeEventRecord:
            {
                hipEvent_t event = nullptr;
                status = hipGraphEventRecordNodeGetEvent(source_node, &event);
                if (status == hipSuccess && event != nullptr)
                {
                    status = hipGraphAddEventRecordNode(
                        &destination_node,
                        destination_graph,
                        dependency_data,
                        dependency_count,
                        event);
                }
                else if (status == hipSuccess)
                {
                    status = hipErrorInvalidValue;
                }
                break;
            }
            case hipGraphNodeTypeBatchMemOp:
                error = "HIP retained fragment contains a forbidden beta "
                        "batch-memory node at " +
                        node_path;
                return false;
            case hipGraphNodeTypeGraph:
                error = "internal error: nested child reached scalar HIP node "
                        "cloner at " +
                        node_path;
                return false;
            case hipGraphNodeTypeHost:
                error = "HIP retained fragment contains a forbidden host "
                        "callback at " +
                        node_path;
                return false;
            case hipGraphNodeTypeMemAlloc:
            case hipGraphNodeTypeMemFree:
                error = "HIP retained fragment contains forbidden hot-path "
                        "allocation/free at " +
                        node_path;
                return false;
            default:
                error = "HIP retained fragment contains unsupported node type " +
                        std::to_string(static_cast<int>(type)) + " at " +
                        node_path;
                return false;
            }

            if (status != hipSuccess || destination_node == nullptr)
            {
                error = "failed to clone HIP node type " +
                        std::to_string(static_cast<int>(type)) + " at " +
                        node_path + ": " + hipGetErrorString(status);
                return false;
            }
            return true;
        }

        /**
         * @brief Flatten a retained HIP fragment into a parent dependency DAG.
         *
         * HIP child-graph dependencies can gate completion of the child wrapper
         * without preventing the runtime from issuing the child's internal
         * operations early. That is invalid for a transaction whose preceding
         * node acquires bytes published by another device. This importer
         * reconstructs the source DAG in the parent graph so each source root
         * directly depends on the incoming timeline frontier.
         *
         * Nested child graphs are recursively flattened. Original parallelism
         * is retained: incoming edges are reproduced, and all terminal leaves
         * are returned as the frontier for the next transaction step.
         *
         * @param source_graph Immutable retained graph to import.
         * @param destination_graph Parent graph receiving native nodes.
         * @param predecessors Nodes that every source root must follow.
         * @param result Receives imported node count and terminal frontier.
         * @param error Receives a precise diagnostic on failure.
         * @param graph_path Human-readable source location for diagnostics.
         * @return true when the complete source DAG was imported.
         */
        bool importHipGraphDAG(
            hipGraph_t source_graph,
            hipGraph_t destination_graph,
            const std::vector<hipGraphNode_t> &predecessors,
            ImportedHIPGraph &result,
            std::string &error,
            const std::string &graph_path)
        {
            result = {};
            size_t node_count = 0u;
            hipError_t status =
                hipGraphGetNodes(source_graph, nullptr, &node_count);
            if (status != hipSuccess)
            {
                error = "hipGraphGetNodes(count) failed at " + graph_path +
                        ": " + hipGetErrorString(status);
                return false;
            }
            if (node_count == 0u)
            {
                error = "cannot import an empty HIP retained fragment at " +
                        graph_path;
                return false;
            }

            std::vector<hipGraphNode_t> source_nodes(node_count);
            status = hipGraphGetNodes(
                source_graph, source_nodes.data(), &node_count);
            if (status != hipSuccess)
            {
                error = "hipGraphGetNodes(nodes) failed at " + graph_path +
                        ": " + hipGetErrorString(status);
                return false;
            }
            source_nodes.resize(node_count);

            std::unordered_map<hipGraphNode_t, std::size_t> source_indices;
            source_indices.reserve(source_nodes.size());
            for (std::size_t index = 0u; index < source_nodes.size(); ++index)
            {
                if (!source_indices.emplace(source_nodes[index], index).second)
                {
                    error = "HIP graph returned a duplicate node at " +
                            graph_path;
                    return false;
                }
            }

            size_t edge_count = 0u;
            status = hipGraphGetEdges(
                source_graph, nullptr, nullptr, &edge_count);
            if (status != hipSuccess)
            {
                error = "hipGraphGetEdges(count) failed at " + graph_path +
                        ": " + hipGetErrorString(status);
                return false;
            }
            std::vector<hipGraphNode_t> edge_sources(edge_count);
            std::vector<hipGraphNode_t> edge_targets(edge_count);
            if (edge_count > 0u)
            {
                status = hipGraphGetEdges(
                    source_graph,
                    edge_sources.data(),
                    edge_targets.data(),
                    &edge_count);
                if (status != hipSuccess)
                {
                    error = "hipGraphGetEdges(edges) failed at " + graph_path +
                            ": " + hipGetErrorString(status);
                    return false;
                }
                edge_sources.resize(edge_count);
                edge_targets.resize(edge_count);
            }

            std::vector<std::vector<std::size_t>> parents(source_nodes.size());
            std::vector<std::vector<std::size_t>> children(source_nodes.size());
            for (std::size_t edge = 0u; edge < edge_count; ++edge)
            {
                const auto source = source_indices.find(edge_sources[edge]);
                const auto target = source_indices.find(edge_targets[edge]);
                if (source == source_indices.end() ||
                    target == source_indices.end() ||
                    source->second == target->second)
                {
                    error = "HIP graph returned an invalid edge at " +
                            graph_path;
                    return false;
                }
                parents[target->second].push_back(source->second);
                children[source->second].push_back(target->second);
            }

            // Kahn ordering makes parent destination nodes available before a
            // child is reconstructed. The original edge set, rather than this
            // traversal order, determines which branches may run concurrently.
            std::vector<std::size_t> remaining_parents(source_nodes.size());
            std::vector<std::size_t> ready;
            ready.reserve(source_nodes.size());
            for (std::size_t index = 0u; index < source_nodes.size(); ++index)
            {
                remaining_parents[index] = parents[index].size();
                if (remaining_parents[index] == 0u)
                    ready.push_back(index);
            }

            std::vector<std::vector<hipGraphNode_t>> completion_frontiers(
                source_nodes.size());
            std::size_t ready_cursor = 0u;
            std::size_t visited = 0u;
            while (ready_cursor < ready.size())
            {
                const std::size_t index = ready[ready_cursor++];
                ++visited;

                std::vector<hipGraphNode_t> dependencies;
                if (parents[index].empty())
                {
                    dependencies = predecessors;
                }
                else
                {
                    for (const std::size_t parent : parents[index])
                    {
                        for (const hipGraphNode_t dependency :
                             completion_frontiers[parent])
                        {
                            appendUniqueNode(dependencies, dependency);
                        }
                    }
                }

                hipGraphNodeType type = hipGraphNodeTypeCount;
                status = hipGraphNodeGetType(source_nodes[index], &type);
                if (status != hipSuccess)
                {
                    error = "hipGraphNodeGetType failed at " + graph_path +
                            "/node[" + std::to_string(index) + "]: " +
                            hipGetErrorString(status);
                    return false;
                }

                const std::string node_path =
                    graph_path + "/node[" + std::to_string(index) + "]";
                if (type == hipGraphNodeTypeGraph)
                {
                    hipGraph_t child_graph = nullptr;
                    status = hipGraphChildGraphNodeGetGraph(
                        source_nodes[index], &child_graph);
                    if (status != hipSuccess || child_graph == nullptr)
                    {
                        error = "hipGraphChildGraphNodeGetGraph failed at " +
                                node_path + ": " + hipGetErrorString(status);
                        return false;
                    }
                    ImportedHIPGraph child_result;
                    if (!importHipGraphDAG(
                            child_graph,
                            destination_graph,
                            dependencies,
                            child_result,
                            error,
                            node_path + "/child"))
                    {
                        return false;
                    }
                    completion_frontiers[index] =
                        std::move(child_result.leaves);
                    result.node_count += child_result.node_count;
                }
                else
                {
                    hipGraphNode_t destination_node = nullptr;
                    if (!cloneSupportedHipNode(
                            source_nodes[index],
                            destination_graph,
                            dependencies,
                            destination_node,
                            error,
                            node_path))
                    {
                        return false;
                    }
                    completion_frontiers[index].push_back(destination_node);
                    ++result.node_count;
                }

                if (completion_frontiers[index].empty())
                {
                    error = "HIP graph node produced no completion frontier at " +
                            node_path;
                    return false;
                }
                for (const std::size_t child : children[index])
                {
                    if (remaining_parents[child] == 0u)
                    {
                        error = "HIP graph contains a duplicate dependency at " +
                                graph_path;
                        return false;
                    }
                    --remaining_parents[child];
                    if (remaining_parents[child] == 0u)
                        ready.push_back(child);
                }
            }

            if (visited != source_nodes.size())
            {
                error = "HIP retained fragment is cyclic at " + graph_path;
                return false;
            }
            for (std::size_t index = 0u; index < source_nodes.size(); ++index)
            {
                if (!children[index].empty())
                    continue;
                for (const hipGraphNode_t leaf : completion_frontiers[index])
                    appendUniqueNode(result.leaves, leaf);
            }
            if (result.leaves.empty() || result.node_count == 0u)
            {
                error = "HIP retained fragment produced no native leaf nodes at " +
                        graph_path;
                return false;
            }
            return true;
        }

        /** @brief A registered host stub in HIP's static kernel registry. */
        struct HIPRegisteredHostKernel { const void *address; };
        /** @brief A module handle already admitted by a valid kernel graph node. */
        struct HIPModuleKernel { hipFunction_t function; };
        using HIPInspectedKernel = std::variant<HIPRegisteredHostKernel, HIPModuleKernel>;

        /**
         * @brief Resolve both admitted graph-kernel representations and their resources.
         * @param raw Non-null function returned for a validated HIP kernel graph node.
         * @param path Exact diagnostic node path.
         * @param function Typed native representation on success.
         * @param attributes Required public resource fields on success.
         * @param error Fatal native diagnostic on failure.
         * @return True only when all required resource queries succeed.
         * @details The pinned runtime's GraphKernelNode::getFunc admits a module
         * handle specifically on hipErrorInvalidSymbol from its host registry.
         * Mirror that distinction for an already admitted node. Other errors
         * never authorize casting a failed host lookup to a module function.
         * The caller first proves the thread's incoming HIP error is clean.
         * Consume only this query's exact expected registry miss immediately;
         * successful module queries do not clear HIP's sticky last-error slot.
         * All unexpected failures remain fatal and retain their error state.
         */
        bool resolveHIPGraphKernel(
            const void *raw, const std::string &path,
            HIPInspectedKernel &function, hipFuncAttributes &attributes,
            std::string &error)
        {
            hipError_t status = hipFuncGetAttributes(&attributes, raw);
            if (status == hipSuccess)
            {
                function = HIPRegisteredHostKernel{raw};
                return true;
            }
            if (status != hipErrorInvalidSymbol)
            {
                error = "hipFuncGetAttributes failed at " + path + ": " + hipGetErrorString(status);
                return false;
            }
            const hipError_t probe_error = hipPeekAtLastError();
            if (probe_error != hipErrorInvalidSymbol)
            {
                error = "HIP graph module probe error ownership changed at " + path +
                    ": " + hipGetErrorString(probe_error);
                return false;
            }
            // The thread-local error belongs to this immediately preceding
            // failed host-registry query, not to any kernel submission.
            const hipError_t consumed_probe_error = hipGetLastError();
            if (consumed_probe_error != hipErrorInvalidSymbol)
            {
                error = "HIP graph module probe consumption changed at " + path +
                    ": " + hipGetErrorString(consumed_probe_error);
                return false;
            }
            const auto module = reinterpret_cast<hipFunction_t>(const_cast<void *>(raw));
            function = HIPModuleKernel{module};
            int shared = 0, local = 0, registers = 0, max_threads = 0;
            const std::array<std::pair<hipFunction_attribute, int *>, 4> queries{{
                {HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, &shared},
                {HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, &local},
                {HIP_FUNC_ATTRIBUTE_NUM_REGS, &registers},
                {HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, &max_threads}}};
            for (const auto &[attribute, value] : queries)
            {
                status = hipFuncGetAttribute(value, attribute, module);
                if (status != hipSuccess)
                {
                    error = "hipFuncGetAttribute(" + std::to_string(int(attribute)) +
                        ") failed at " + path + ": " + hipGetErrorString(status);
                    return false;
                }
                if (*value < 0)
                {
                    error = "HIP module resource attribute " + std::to_string(int(attribute)) +
                        " is negative at " + path;
                    return false;
                }
            }
            if (max_threads == 0)
            {
                error = "HIP module kernel has zero maximum threads per block at " + path;
                return false;
            }
            attributes.sharedSizeBytes = static_cast<size_t>(shared);
            attributes.localSizeBytes = static_cast<size_t>(local);
            attributes.numRegs = registers;
            attributes.maxThreadsPerBlock = max_threads;
            return true;
        }

        /**
         * @brief Recursively append every HIP kernel node in one captured graph.
         *
         * Child graphs are traversed because production stage captures commonly
         * compose nested graph fragments. The routine reads immutable graph
         * metadata only and performs no launch, synchronization, allocation on
         * the device, or device/host transfer.
         */
        bool inspectHipKernelNodesRecursive(
            hipGraph_t graph,
            hipStream_t stream,
            const std::string &graph_path,
            size_t nesting_depth,
            std::vector<GPUGraphKernelNodeInfo> &kernel_nodes,
            std::string &error)
        {
            size_t node_count = 0;
            hipError_t status = hipGraphGetNodes(graph, nullptr, &node_count);
            if (status != hipSuccess)
            {
                error = "hipGraphGetNodes(count) failed at " + graph_path +
                        ": " + hipGetErrorString(status);
                return false;
            }

            std::vector<hipGraphNode_t> nodes(node_count);
            if (node_count > 0)
            {
                status = hipGraphGetNodes(graph, nodes.data(), &node_count);
                if (status != hipSuccess)
                {
                    error = "hipGraphGetNodes(nodes) failed at " + graph_path +
                            ": " + hipGetErrorString(status);
                    return false;
                }
                nodes.resize(node_count);
            }

            for (size_t node_index = 0; node_index < nodes.size(); ++node_index)
            {
                const std::string node_path =
                    graph_path + "/node[" + std::to_string(node_index) + "]";
                hipGraphNodeType type = hipGraphNodeTypeCount;
                status = hipGraphNodeGetType(nodes[node_index], &type);
                if (status != hipSuccess)
                {
                    error = "hipGraphNodeGetType failed at " + node_path +
                            ": " + hipGetErrorString(status);
                    return false;
                }

                if (type == hipGraphNodeTypeKernel)
                {
                    hipKernelNodeParams params{};
                    status = hipGraphKernelNodeGetParams(
                        nodes[node_index], &params);
                    if (status != hipSuccess || params.func == nullptr)
                    {
                        error = "hipGraphKernelNodeGetParams failed at " +
                                node_path + ": " + hipGetErrorString(status);
                        return false;
                    }

                    HIPInspectedKernel function = HIPRegisteredHostKernel{params.func};
                    hipFuncAttributes attributes{};
                    if (!resolveHIPGraphKernel(params.func, node_path, function, attributes, error))
                        return false;
                    // Empty HIP kernels can use zero VGPRs. Preserve that
                    // observation while rejecting malformed signed metadata.
                    if (attributes.numRegs < 0)
                    {
                        error = "HIP kernel node has a negative register count at " + node_path;
                        return false;
                    }
                    const auto *module = std::get_if<HIPModuleKernel>(&function);
                    const char *runtime_name = module != nullptr
                        ? hipKernelNameRef(module->function)
                        : hipKernelNameRefByPtr(std::get<HIPRegisteredHostKernel>(function).address, stream);
                    const bool name_resolved = runtime_name != nullptr && runtime_name[0] != '\0';

                    const uint64_t captured_block_threads =
                        static_cast<uint64_t>(params.blockDim.x) *
                        static_cast<uint64_t>(params.blockDim.y) *
                        static_cast<uint64_t>(params.blockDim.z);
                    if (captured_block_threads == 0 ||
                        captured_block_threads >
                            static_cast<uint64_t>(
                                std::numeric_limits<int>::max()))
                    {
                        error = "HIP kernel node has invalid flattened block "
                                "size at " +
                                node_path;
                        return false;
                    }
                    int max_active_blocks_per_sm = 0;
                    status = module != nullptr
                        ? hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                            &max_active_blocks_per_sm, module->function,
                            static_cast<int>(captured_block_threads), params.sharedMemBytes)
                        : hipOccupancyMaxActiveBlocksPerMultiprocessor(
                            &max_active_blocks_per_sm, std::get<HIPRegisteredHostKernel>(function).address,
                            static_cast<int>(captured_block_threads), params.sharedMemBytes);
                    if (status != hipSuccess ||
                        max_active_blocks_per_sm <= 0)
                    {
                        error = std::string(module != nullptr
                                    ? "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor "
                                    : "hipOccupancyMaxActiveBlocksPerMultiprocessor ") + "failed at " +
                                node_path + ": " + hipGetErrorString(status);
                        return false;
                    }
                    kernel_nodes.push_back(GPUGraphKernelNodeInfo{
                        .name = name_resolved ? runtime_name : "unresolved_kernel",
                        .graph_path = node_path,
                        .function_identity = reinterpret_cast<uintptr_t>(params.func),
                        .grid_x = params.gridDim.x,
                        .grid_y = params.gridDim.y,
                        .grid_z = params.gridDim.z,
                        .block_x = params.blockDim.x,
                        .block_y = params.blockDim.y,
                        .block_z = params.blockDim.z,
                        .dynamic_shared_memory_bytes = params.sharedMemBytes,
                        .static_shared_memory_bytes = attributes.sharedSizeBytes,
                        .local_memory_bytes_per_thread = attributes.localSizeBytes,
                        .registers_per_thread = static_cast<uint32_t>(
                            attributes.numRegs),
                        .max_threads_per_block = static_cast<uint32_t>(
                            std::max(0, attributes.maxThreadsPerBlock)),
                        .max_active_blocks_per_sm = static_cast<uint32_t>(
                            max_active_blocks_per_sm),
                        .nesting_depth = nesting_depth,
                        .name_resolved = name_resolved,
                    });
                    continue;
                }

                if (type == hipGraphNodeTypeGraph)
                {
                    hipGraph_t child_graph = nullptr;
                    status = hipGraphChildGraphNodeGetGraph(
                        nodes[node_index], &child_graph);
                    if (status != hipSuccess || child_graph == nullptr)
                    {
                        error = "hipGraphChildGraphNodeGetGraph failed at " +
                                node_path + ": " +
                                hipGetErrorString(status);
                        return false;
                    }
                    if (!inspectHipKernelNodesRecursive(
                            child_graph,
                            stream,
                            node_path + "/child",
                            nesting_depth + 1,
                            kernel_nodes,
                            error))
                    {
                        return false;
                    }
                }
            }
            return true;
        }
    } // namespace


    // Best-effort error logging for HIP cleanup paths (destructors, reset(),
    // resource-clear-before-reuse). Failure here typically means the GPU state is
    // already corrupted, but we are tearing down anyway — logging at WARN keeps
    // diagnostics visible without escalating during shutdown/error rollback,
    // where throwing or logging at ERROR could mask the real failure or trigger
    // std::terminate from a destructor on stack unwind.
#define HIP_WARN_IF_FAIL(call)                                                    \
    do                                                                            \
    {                                                                             \
        hipError_t _err = (call);                                                 \
        if (_err != hipSuccess)                                                   \
        {                                                                         \
            LOG_WARN("[HIPGraphCapture] " << #call << " failed: "                 \
                                          << hipGetErrorString(_err) << " ("      \
                                          << __FILE__ << ":" << __LINE__ << ")"); \
        }                                                                         \
    } while (0)

    HIPGraphCapture::HIPGraphCapture(
        hipStream_t stream,
        int device_ordinal)
        : stream_(stream), device_ordinal_(device_ordinal)
    {
        if (!stream_ || device_ordinal_ < 0)
        {
            throw std::invalid_argument(
                "HIPGraphCapture requires an explicit stream and ROCm ordinal");
        }
    }

    HIPGraphCapture::~HIPGraphCapture() { reset(); }

    HIPGraphCapture::HIPGraphCapture(hipStream_t stream, int device_ordinal, AMDDeviceContext &owner)
        : HIPGraphCapture(stream, device_ordinal)
    {
        if (owner.deviceOrdinal() != device_ordinal)
            throw std::invalid_argument("HIP capture requires its exact worker device owner");
        projection_context_lifetime_ = owner.retainProjectionContextOwner();
        projection_owner_ = &owner;
    }

    HIPGraphCapture::HIPGraphCapture(HIPGraphCapture &&other) noexcept
        : stream_(other.stream_), device_ordinal_(other.device_ordinal_),
          graph_(other.graph_), exec_(other.exec_),
          projection_owner_(std::exchange(other.projection_owner_, nullptr)),
          projection_context_lifetime_(std::move(other.projection_context_lifetime_)),
          projection_submission_(std::move(other.projection_submission_)),
          native_capture_active_(std::exchange(other.native_capture_active_, false)),
          node_count_(other.node_count_),
          compute_node_count_(other.compute_node_count_),
          resident_memory_bytes_(other.resident_memory_bytes_),
          ordered_timeline_timing_events_(
              std::move(other.ordered_timeline_timing_events_)),
          ordered_timeline_timing_pending_(
              other.ordered_timeline_timing_pending_)
    {
        other.stream_ = nullptr;
        other.device_ordinal_ = -1;
        definition_scope_=std::move(other.definition_scope_);
        fragment_frontiers_=std::move(other.fragment_frontiers_);
        other.graph_ = nullptr;
        other.exec_ = nullptr;
        other.node_count_ = 0;
        other.compute_node_count_ = 0u;
        other.resident_memory_bytes_ = 0u;
        other.ordered_timeline_timing_pending_ = false;
        other.projection_submission_.reset();
    }

    HIPGraphCapture &HIPGraphCapture::operator=(HIPGraphCapture &&other) noexcept
    {
        if (this != &other)
        {
            reset();
            stream_ = other.stream_;
            device_ordinal_ = other.device_ordinal_;
            graph_ = other.graph_;
            exec_ = other.exec_;
            projection_owner_ = std::exchange(other.projection_owner_, nullptr);
            projection_context_lifetime_ = std::move(other.projection_context_lifetime_);
            if (other.projection_submission_)
                projection_submission_.emplace(std::move(*other.projection_submission_));
            other.projection_submission_.reset();
            native_capture_active_ = std::exchange(other.native_capture_active_, false);
            node_count_ = other.node_count_;
            compute_node_count_ = other.compute_node_count_;
            resident_memory_bytes_ = other.resident_memory_bytes_;
            ordered_timeline_timing_events_ =
                std::move(other.ordered_timeline_timing_events_);
            ordered_timeline_timing_pending_ =
                other.ordered_timeline_timing_pending_;
            other.stream_ = nullptr;
            other.device_ordinal_ = -1;
            definition_scope_=std::move(other.definition_scope_);
            fragment_frontiers_=std::move(other.fragment_frontiers_);
            other.graph_ = nullptr;
            other.exec_ = nullptr;
            other.node_count_ = 0;
            other.compute_node_count_ = 0u;
            other.resident_memory_bytes_ = 0u;
            other.ordered_timeline_timing_pending_ = false;
        }
        return *this;
    }

    std::size_t HIPGraphCapture::enforceComputeNodeBudgetOrReset(const char *operation)
    {
        try
        {
            const std::size_t compute_nodes =
                detail::countAndEnforceRecordedGPUGraphComputeNodes<HIPComputeNodeBudgetAPI>(
                    graph_, "ROCm", operation);
            compute_node_count_ = compute_nodes;
            return compute_nodes;
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &)
        {
            logRejectedGraphKernels(*this, "RejectedGraphKernel", std::string("backend=ROCm boundary=") + operation);
            reset();
            throw;
        }
    }

    bool HIPGraphCapture::activateOwner(const char *operation) const noexcept
    {
        if (!stream_ || device_ordinal_ < 0)
        {
            LOG_ERROR("[HIPGraphCapture] "
                      << (operation ? operation : "graph operation")
                      << " has no valid ROCm owner"
                      << " stream=" << static_cast<void *>(stream_)
                      << " device=" << device_ordinal_);
            return false;
        }
        const hipError_t error = hipSetDevice(device_ordinal_);
        if (error != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] hipSetDevice(" << device_ordinal_
                      << ") failed before "
                      << (operation ? operation : "graph operation") << ": "
                      << hipGetErrorString(error));
            return false;
        }
        return true;
    }

    bool HIPGraphCapture::beginCapture()
    {
        definition_scope_.reset();
        fragment_frontiers_.clear();
        if (native_capture_active_)
            throw std::logic_error("HIP graph capture already owns a live native recording interval");
        if (!activateOwner("beginCapture"))
            return false;
        // Destroy any previous graph (but keep exec_ for tryUpdate)
        if (graph_)
        {
            const hipError_t destroy_error = hipGraphDestroy(graph_);
            if (destroy_error != hipSuccess)
            {
                LOG_ERROR("[HIPGraphCapture] Cannot begin a new capture because "
                          "destroying the prior captured graph failed: "
                          << hipGetErrorString(destroy_error));
                return false;
            }
            graph_ = nullptr;
            node_count_ = 0;
            destroyOrderedTimelineTimingEvents();
        }

        if (projection_owner_)
            projection_submission_.emplace(projection_owner_->acquireProjectionSubmission(
                static_cast<void *>(stream_), GPUProjectionSubmissionKind::Capture));
        hipError_t err = hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed);
        if (err != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] hipStreamBeginCapture failed: " << hipGetErrorString(err));
            projection_submission_.reset();
            return false;
        }
        native_capture_active_ = true;
        return true;
    }

    hipError_t HIPGraphCapture::endNativeCapture(hipGraph_t *captured_graph)
    {
        const auto error = hipStreamEndCapture(stream_, captured_graph);
        if (error != hipSuccess)
        {
            hipStreamCaptureStatus status{};
            if (hipStreamIsCapturing(stream_, &status) != hipSuccess || status != hipStreamCaptureStatusNone)
            {
                LOG_ERROR("[HIPGraphCapture] Native capture termination is unproved; refusing to release projection resources");
                std::terminate();
            }
        }
        native_capture_active_ = false;
        projection_submission_.reset();
        return error;
    }

    bool HIPGraphCapture::appendActiveCaptureChild(const IGPUGraphCapture &child)
    {
        const auto *recorded = dynamic_cast<const HIPGraphCapture *>(&child);
        if (!native_capture_active_ || !recorded || recorded == this ||
            recorded->device_ordinal_ != device_ordinal_ || recorded->projection_owner_ != projection_owner_ ||
            recorded->native_capture_active_ || !recorded->graph_ || !recorded->node_count_ ||
            recorded->exec_ || !activateOwner("appendActiveCaptureChild"))
            return false;

        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        unsigned long long capture_id = 0;
        hipGraph_t destination = nullptr;
        const hipGraphNode_t *dependencies = nullptr;
        std::size_t count = 0;
        const auto query = hipStreamGetCaptureInfo_v2(stream_, &status, &capture_id,
            &destination, &dependencies, &count);
        if (query != hipSuccess || status != hipStreamCaptureStatusActive || !capture_id ||
            !destination || destination == recorded->graph_ || (graph_ && destination != graph_) ||
            (count && !dependencies))
        {
            LOG_ERROR("[HIPGraphCapture] Shared child could not resolve its active stream frontier: "
                      << hipGetErrorString(query));
            return false;
        }
        hipGraphNode_t node = nullptr;
        auto result = hipGraphAddChildGraphNode(&node, destination, dependencies, count, recorded->graph_);
        if (result == hipSuccess && node)
            result = hipStreamUpdateCaptureDependencies(stream_, &node, 1u, hipStreamSetCaptureDependencies);
        if (result != hipSuccess || !node)
        {
            LOG_ERROR("[HIPGraphCapture] Shared child frontier import failed: " << hipGetErrorString(result));
            return false;
        }
        return true;
    }

    bool HIPGraphCapture::endCapture()
    {
        if (!native_capture_active_)
            return false;
        if (!activateOwner("endCapture"))
            return false;
        const auto end_capture_begin = std::chrono::steady_clock::now();
        hipError_t err = endNativeCapture(&graph_);
        const auto end_capture_elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - end_capture_begin);
        if (err != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] hipStreamEndCapture failed: " << hipGetErrorString(err));
            if (graph_ && hipGraphDestroy(graph_) != hipSuccess)
                std::terminate();
            graph_ = nullptr;
            return false;
        }
        if (!graph_)
        {
            LOG_ERROR("[HIPGraphCapture] hipStreamEndCapture produced null graph");
            return false;
        }

        // Cache node count and enforce hard compute-node ceiling before exposing graph.
        size_t count = 0;
        err = hipGraphGetNodes(graph_, nullptr, &count);
        if (err == hipSuccess)
        {
            node_count_ = count;
        }
        (void)enforceComputeNodeBudgetOrReset("endCapture");
        const double end_capture_ms =
            static_cast<double>(end_capture_elapsed.count()) / 1000.0;
        if (end_capture_ms >= 1000.0)
        {
            LOG_WARN(
                "[HIPGraphCapture] Slow hipStreamEndCapture"
                << " device=ROCm:" << device_ordinal_
                << " nodes=" << node_count_
                << " elapsed_ms=" << end_capture_ms);
        }
        else
        {
            LOG_TRACE(
                "[HIPGraphCapture] Captured graph"
                << " device=ROCm:" << device_ordinal_
                << " nodes=" << node_count_
                << " elapsed_ms=" << end_capture_ms);
        }
        return true;
    }

    /**
     * @brief Compile a sealed HIP graph after eliminating redundant ordering.
     * @return False on ownership, dependency, accounting or native API failure.
     *
     * This setup-only transformation retains every happens-before relation;
     * no device work or extra synchronization is introduced during inference.
     */
    bool HIPGraphCapture::prepareRuntimeContextStorage(
        const std::shared_ptr<PhysicalMemoryAuthority> &memory)
    {
        // HIP code-object/queue admission owns scratch before recording. HIP
        // has no CUDA-style per-thread stack limit grown by graph instantiation.
        // Preserve the same typed pre-instantiation boundary without pretending
        // that an unbound or foreign physical allocator has been admitted.
        return memory && memory->contains(DeviceId::rocm(device_ordinal_)) &&
            graph_ && !exec_ && activateOwner("prepareRuntimeContextStorage");
    }

    bool HIPGraphCapture::instantiate()
    {
        if (!activateOwner("instantiate"))
            return false;
        if (!graph_)
        {
            LOG_ERROR("[HIPGraphCapture] Cannot instantiate: no captured graph");
            return false;
        }
        // Destroy old executable
        if (exec_)
        {
            const hipError_t destroy_error = hipGraphExecDestroy(exec_);
            if (destroy_error != hipSuccess)
            {
                LOG_ERROR("[HIPGraphCapture] Cannot replace graph executable because "
                          "destroying the prior executable failed: "
                          << hipGetErrorString(destroy_error));
                return false;
            }
            exec_ = nullptr;
            resident_memory_bytes_ = 0u;
        }

        // Enforce compute-node budget outside dependency-reduction try/catch so
        // GPUGraphComputeNodeBudgetExceededError always propagates fatally.
        (void)enforceComputeNodeBudgetOrReset("instantiate");

        try
        {
            const auto reduced = detail::reduceNativeGraphDependencies<HIPDependencyReductionAPI>(graph_);
            LOG_DEBUG("[HIPGraphCapture] Dependency reduction nodes=" << reduced.nodes
                      << " edges=" << reduced.edges << " removed=" << reduced.removed);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[HIPGraphCapture] Cannot compile native dependency DAG: " << error.what());
            return false;
        }

        std::size_t free_bytes_before = 0u;
        std::size_t total_bytes_before = 0u;
        const hipError_t memory_before_status = hipMemGetInfo(
            &free_bytes_before,
            &total_bytes_before);
        if (memory_before_status != hipSuccess)
        {
            LOG_ERROR(
                "[HIPGraphCapture] Cannot account graph-executable VRAM before instantiation: "
                << hipGetErrorString(memory_before_status));
            return false;
        }

        const auto instantiate_begin = std::chrono::steady_clock::now();
        hipGraphNode_t error_node = nullptr;
        char instantiate_log[1024] = {};
        hipError_t err = hipGraphInstantiate(
            &exec_, graph_, &error_node, instantiate_log, sizeof(instantiate_log));
        const auto instantiate_elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - instantiate_begin);
        if (err != hipSuccess)
        {
            std::string node_diag;
            if (error_node)
            {
                hipGraphNodeType err_type{};
                if (hipGraphNodeGetType(error_node, &err_type) == hipSuccess)
                {
                    node_diag = " error_node_type=" + std::to_string(static_cast<int>(err_type));
                }
            }
            size_t total_nodes = 0;
            if (hipGraphGetNodes(graph_, nullptr, &total_nodes) == hipSuccess && total_nodes > 0)
            {
                std::vector<hipGraphNode_t> all_nodes(total_nodes);
                if (hipGraphGetNodes(graph_, all_nodes.data(), &total_nodes) == hipSuccess)
                {
                    std::map<int, size_t> type_counts;
                    for (hipGraphNode_t n : all_nodes)
                    {
                        hipGraphNodeType t{};
                        if (hipGraphNodeGetType(n, &t) == hipSuccess)
                            type_counts[static_cast<int>(t)]++;
                    }
                    node_diag += " total_nodes=" + std::to_string(total_nodes) + " types={";
                    bool first = true;
                    for (const auto &kv : type_counts)
                    {
                        if (!first) node_diag += ",";
                        first = false;
                        node_diag += std::to_string(kv.first) + ":" + std::to_string(kv.second);
                    }
                    node_diag += "}";
                }
            }
            LOG_ERROR("[HIPGraphCapture] hipGraphInstantiate failed: " << hipGetErrorString(err)
                      << " device=ROCm:" << device_ordinal_
                      << node_diag
                      << (instantiate_log[0] ? std::string(" log=") + instantiate_log : std::string()));
            exec_ = nullptr;
            return false;
        }

        std::size_t free_bytes_after = 0u;
        std::size_t total_bytes_after = 0u;
        const hipError_t memory_after_status = hipMemGetInfo(
            &free_bytes_after,
            &total_bytes_after);
        if (memory_after_status != hipSuccess ||
            total_bytes_after != total_bytes_before)
        {
            LOG_ERROR(
                "[HIPGraphCapture] Cannot account graph-executable VRAM after instantiation: status="
                << hipGetErrorString(memory_after_status)
                << " total_before=" << total_bytes_before
                << " total_after=" << total_bytes_after);
            const hipError_t destroy_error = hipGraphExecDestroy(exec_);
            if (destroy_error != hipSuccess)
            {
                LOG_ERROR(
                    "[HIPGraphCapture] Failed to destroy an executable after its VRAM accounting failed: "
                    << hipGetErrorString(destroy_error));
            }
            exec_ = nullptr;
            return false;
        }
        /*
         * HIP owns this storage and exposes no allocation handle. The positive
         * free-memory delta is evidence for complete-family certification, not
         * an allocation attributable to this executable: HIP may grow a shared
         * pool now and satisfy later graph owners from it. Physical admission
         * therefore commits the complete family extent. Clamp an apparent
         * increase to zero because unrelated deferred driver state may be
         * retired at the same boundary.
         */
        const std::size_t resident_delta_bytes =
            free_bytes_before > free_bytes_after
                ? free_bytes_before - free_bytes_after
                : 0u;
        resident_memory_bytes_ = resident_delta_bytes;
        if (vramBomEnabled())
        {
            logVramBomLine(
                "hip_graph_executable",
                "action=instantiate device=" +
                    std::to_string(device_ordinal_) +
                    " nodes=" + std::to_string(node_count_) +
                    " resident_delta_bytes=" +
                    std::to_string(resident_delta_bytes) +
                    " free_before_bytes=" +
                    std::to_string(free_bytes_before) +
                    " free_after_bytes=" +
                    std::to_string(free_bytes_after));
        }
        const double instantiate_ms =
            static_cast<double>(instantiate_elapsed.count()) / 1000.0;
        // Cold native setup varies with graph size and driver initialization.
        // A successful call is diagnostic evidence, as on CUDA, not an
        // actionable warning at an arbitrary duration. Readiness/economy gates
        // own their explicit budgets; native failures above remain errors.
        LOG_DEBUG(
            "[HIPGraphCapture] Instantiated graph executable"
            << " device=ROCm:" << device_ordinal_
            << " nodes=" << node_count_
            << " elapsed_ms=" << instantiate_ms
            << " resident_delta_bytes=" << resident_delta_bytes
            << " free_bytes_after=" << free_bytes_after);
        return true;
    }

    bool HIPGraphCapture::launch()
    {
        return launchOnStream(static_cast<void *>(stream_));
    }

extern "C" void rocmDebugNotifyGraphLaunch(int device_id) __attribute__((weak));

    bool HIPGraphCapture::launchOnStream(void *stream) const
    {
        if (!activateOwner("launchOnStream") || !exec_ || !stream)
        {
            LOG_ERROR("[HIPGraphCapture] Cannot launch: executable or explicit stream is missing");
            return false;
        }
        if (rocmDebugNotifyGraphLaunch)
            rocmDebugNotifyGraphLaunch(device_ordinal_);
        hipError_t err = hipGraphLaunch(
            exec_,
            static_cast<hipStream_t>(stream));
        if (err != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] hipGraphLaunch failed: " << hipGetErrorString(err));
            return false;
        }

        if (!ordered_timeline_timing_events_.empty())
            ordered_timeline_timing_pending_ = true;

        return true;
    }

    bool HIPGraphCapture::buildOrderedTimelineTransaction(
        std::span<const GPUOrderedTimelineStep> ordered_steps,
        GPUOrderedTimelineInstrumentation instrumentation)
    {
        if (!activateOwner("buildOrderedTimelineTransaction") ||
            ordered_steps.empty())
        {
            LOG_ERROR("[HIPGraphCapture] Ordered timeline transaction requires an exact owner and non-empty steps");
            return false;
        }

        std::vector<const HIPGraphCapture *> fragments(
            ordered_steps.size(), nullptr);
        for (std::size_t index = 0u; index < ordered_steps.size(); ++index)
        {
            const auto &step = ordered_steps[index];
            if (!step.valid())
            {
                LOG_ERROR("[HIPGraphCapture] Invalid ordered timeline step index="
                          << index);
                return false;
            }
            if (step.kind !=
                GPUOrderedTimelineStepKind::CapturedFragment)
            {
                continue;
            }
            const auto *fragment =
                dynamic_cast<const HIPGraphCapture *>(step.capture);
            if (!fragment || fragment == this ||
                fragment->deviceOrdinal() != device_ordinal_ ||
                !fragment->graph() || fragment->nodeCount() == 0u)
            {
                LOG_ERROR("[HIPGraphCapture] Ordered timeline fragment has incompatible ownership"
                          << " index=" << index
                          << " name=" << step.name);
                return false;
            }
            fragments[index] = fragment;
        }

        reset();
        hipError_t error = hipGraphCreate(&graph_, 0u);
        if (error != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] hipGraphCreate failed for ordered timeline transaction: "
                      << hipGetErrorString(error));
            return false;
        }
        auto fail = [&](const char *operation, hipError_t operation_error)
        {
            LOG_ERROR("[HIPGraphCapture] " << operation
                      << " failed for ordered timeline transaction: "
                      << hipGetErrorString(operation_error));
            reset();
            return false;
        };

        if (instrumentation ==
            GPUOrderedTimelineInstrumentation::PerStepEvents)
        {
            ordered_timeline_timing_events_.reserve(ordered_steps.size());
            for (const auto &step : ordered_steps)
            {
                OrderedTimelineTimingEvents timing{
                    .name = step.name,
                    .kind = step.kind,
                };
                error = hipEventCreate(&timing.start);
                if (error != hipSuccess)
                    return fail("hipEventCreate(timeline start)", error);
                error = hipEventCreate(&timing.stop);
                if (error != hipSuccess)
                {
                    (void)hipEventDestroy(timing.start);
                    return fail("hipEventCreate(timeline stop)", error);
                }
                ordered_timeline_timing_events_.push_back(
                    std::move(timing));
            }
        }

        std::vector<hipGraphNode_t> frontier;
        std::size_t expected_node_count = 0u;
        for (std::size_t index = 0u; index < ordered_steps.size(); ++index)
        {
            const auto &step = ordered_steps[index];
            if (!ordered_timeline_timing_events_.empty())
            {
                hipGraphNode_t timing_start = nullptr;
                error = hipGraphAddEventRecordNode(
                    &timing_start,
                    graph_,
                    frontier.empty() ? nullptr : frontier.data(),
                    frontier.size(),
                    ordered_timeline_timing_events_[index].start);
                if (error != hipSuccess)
                    return fail("hipGraphAddEventRecordNode(timeline start)", error);
                frontier.assign(1u, timing_start);
                ++expected_node_count;
            }

            hipGraphNode_t node = nullptr;
            if (step.kind ==
                GPUOrderedTimelineStepKind::CapturedFragment)
            {
                ImportedHIPGraph imported;
                std::string import_error;
                if (!importHipGraphDAG(
                        fragments[index]->graph(),
                        graph_,
                        frontier,
                        imported,
                        import_error,
                        "ordered_step[" + std::to_string(index) + "](" +
                            step.name + ")"))
                {
                    LOG_ERROR("[HIPGraphCapture] Cannot flatten ordered "
                              "timeline fragment: "
                              << import_error);
                    reset();
                    return false;
                }
                fragment_frontiers_.remember(fragments[index],fragments[index]->definitionScope(),
                    fragments[index]->graph(),fragments[index]->nodeCount(),imported.leaves);
                frontier = std::move(imported.leaves);
                expected_node_count += imported.node_count;
            }
            else if (step.kind == GPUOrderedTimelineStepKind::WaitValue64)
            {
                // HIP's beta batch-memory graph wait may report a dependency
                // while issuing successor work before peer bytes are visible.
                // An ordinary one-wave kernel is the wait authority so native
                // graph dependencies gate the actual imported fragment roots.
                error = hip_graph_timeline::addSystemWaitValue64Node(
                    &node,
                    graph_,
                    frontier.empty() ? nullptr : frontier.data(),
                    frontier.size(),
                    step.signal,
                    step.value);
                if (error != hipSuccess)
                    return fail("addSystemWaitValue64Node", error);
            }
            else
            {
                // A system-release kernel orders every producer frontier and
                // publishes the leased timeline without a host submission.
                error = hip_graph_timeline::addSystemReleaseValue64Node(
                    &node,
                    graph_,
                    frontier.empty() ? nullptr : frontier.data(),
                    frontier.size(),
                    step.signal,
                    step.value);
                if (error != hipSuccess)
                    return fail(
                        "addSystemReleaseValue64Node", error);
                frontier.assign(1u, node);
                ++expected_node_count;
            }
            if (step.kind == GPUOrderedTimelineStepKind::WaitValue64)
            {
                frontier.assign(1u, node);
                ++expected_node_count;
            }

            if (!ordered_timeline_timing_events_.empty())
            {
                hipGraphNode_t timing_stop = nullptr;
                error = hipGraphAddEventRecordNode(
                    &timing_stop,
                    graph_,
                    frontier.data(),
                    frontier.size(),
                    ordered_timeline_timing_events_[index].stop);
                if (error != hipSuccess)
                    return fail("hipGraphAddEventRecordNode(timeline stop)", error);
                frontier.assign(1u, timing_stop);
                ++expected_node_count;
            }
        }

        std::size_t count = 0u;
        error = hipGraphGetNodes(graph_, nullptr, &count);
        if (error != hipSuccess)
            return fail("hipGraphGetNodes", error);
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("buildOrderedTimelineTransaction");
        return !frontier.empty() && node_count_ == expected_node_count;
    }

    namespace
    {
        /** @brief Exact HIP operations for the shared cold branch-DAG builder. */
        struct HIPParallelGraphAPI
        {
            using Graph = hipGraph_t;
            using Node = hipGraphNode_t;
            using Error = hipError_t;
            static constexpr Error success = hipSuccess;
            static constexpr Error invalid = hipErrorInvalidValue;
            /** @brief Query the owner's nodes without executing device work. */
            static Error nodes(Graph g, Node *n, std::size_t *s) { return hipGraphGetNodes(g, n, s); }
            /** @brief Query a node's complete incoming frontier. */
            static Error dependencies(Node n, Node *d, std::size_t *s) { return hipGraphNodeGetDependencies(n, d, s); }
            /** @brief Query a node's complete outgoing frontier. */
            static Error dependents(Node n, Node *d, std::size_t *s) { return hipGraphNodeGetDependentNodes(n, d, s); }
            /** @brief Clone only a small branch fragment, never the original body. */
            static Error child(Node *n, Graph g, const Node *d, std::size_t s, Graph c) { return hipGraphAddChildGraphNode(n, g, d, s, c); }
            /** @brief Bind an explicit native producer/consumer edge set. */
            static Error edges(Graph g, const Node *f, const Node *t, std::size_t s) { return hipGraphAddDependencies(g, f, t, s); }
            /** @brief Join the bounded worker and the inference-owned Close. */
            static Error empty(Node *n, Graph g, const Node *d, std::size_t s) { return hipGraphAddEmptyNode(n, g, d, s); }
        };
    }

    bool HIPGraphCapture::appendFiniteBodyAfterCapturedFragment(
        const IGPUGraphCapture& producer, const IGPUGraphCapture& body)
    {
        const std::array<const IGPUGraphCapture*, 1> producers{&producer};
        return appendFiniteBodyAfterCapturedFragment(producers, body);
    }

    bool HIPGraphCapture::appendFiniteBodyAfterCapturedFragment(
        std::span<const IGPUGraphCapture* const> producers, const IGPUGraphCapture& body)
    {
        if (!activateOwner("appendFiniteBodyAfterCapturedFragment") || !graph_ || exec_ ||
            !node_count_ || native_capture_active_ || producers.empty()) return false;
        const auto* auxiliary = dynamic_cast<const HIPGraphCapture*>(&body);
        if (!auxiliary || auxiliary == this || auxiliary->deviceOrdinal() != device_ordinal_ ||
            auxiliary->projection_owner_ != projection_owner_ || !auxiliary->graph() ||
            auxiliary->graph() == graph_ || !auxiliary->nodeCount() || auxiliary->hasExecutable() ||
            auxiliary->native_capture_active_ ||
            fragment_frontiers_.alreadyAttached(auxiliary, auxiliary->definitionScope(), auxiliary->graph())) return false;

        using Definition = typename decltype(fragment_frontiers_)::Definition;
        std::vector<Definition> original_definitions;
        for (const auto* producer : producers)
        {
            const auto* original = dynamic_cast<const HIPGraphCapture*>(producer);
            if (!original || original == this || original == auxiliary ||
                original->deviceOrdinal() != device_ordinal_ || original->projection_owner_ != projection_owner_ ||
                !original->graph() || !original->nodeCount() || original->hasExecutable() ||
                original->native_capture_active_) return false;
            original_definitions.push_back({original, original->definition_scope_, original->graph(), original->nodeCount()});
        }
        const auto frontier = fragment_frontiers_.requireJoined(original_definitions);
        if (frontier.empty()) return false;
        // Only these exact original exits gate the new body. Existing later
        // main units remain independent; normal parent completion joins every
        // finite child. Retaining the actual child exit permits the next body
        // to join prior local Retire with genuine accepted-history publication.
        const auto result = detail::appendNativeFiniteBodyAfterFrontier<HIPParallelGraphAPI>(graph_, auxiliary->graph(), frontier);
        if (result.error != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] Finite producer attachment failed operation=" << result.operation
                      << " error=" << hipGetErrorString(result.error));
            return false;
        }
        definition_scope_.reset();
        fragment_frontiers_.attached(auxiliary, auxiliary->definitionScope(), auxiliary->graph(),
            auxiliary->nodeCount(), result.appended_exit);
        std::size_t count = 0;
        if (hipGraphGetNodes(graph_, nullptr, &count) != hipSuccess) return false;
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("appendFiniteBodyAfterCapturedFragment");
        return true;
    }

    bool HIPGraphCapture::appendFiniteBodySiblings(std::span<const IGPUGraphCapture* const> originals)
    {
        if(!activateOwner("appendFiniteBodySiblings") || !graph_ || exec_ || !node_count_ || native_capture_active_ || originals.empty())return false;
        hipStreamCaptureStatus status{};
        if(hipStreamIsCapturing(stream_,&status)!=hipSuccess || status!=hipStreamCaptureStatusNone)return false;
        std::vector<hipGraph_t> siblings;siblings.reserve(originals.size());
        for(const auto* original:originals){
            const auto* sibling=dynamic_cast<const HIPGraphCapture*>(original);
            if(!sibling || sibling==this || sibling->deviceOrdinal()!=device_ordinal_ ||
               !sibling->graph() || sibling->graph()==graph_ || !sibling->nodeCount() || sibling->hasExecutable() || sibling->native_capture_active_ ||
               std::find(siblings.begin(),siblings.end(),sibling->graph())!=siblings.end())return false;
            siblings.push_back(sibling->graph());
        }
        const auto result=detail::appendNativeFiniteBodySiblings<HIPParallelGraphAPI>(graph_,siblings);
        if(result.error!=hipSuccess){
            LOG_ERROR("[HIPGraphCapture] Finite sibling assembly failed operation="<<result.operation<<" error="<<hipGetErrorString(result.error));
            return false;
        }
        std::size_t count=0;if(hipGraphGetNodes(graph_,nullptr,&count)!=hipSuccess)return false;
        node_count_=count;
        (void)enforceComputeNodeBudgetOrReset("appendFiniteBodySiblings");
        return true;
    }

    bool HIPGraphCapture::appendParallelBranch(
        const GPUCapturedParallelBranch &branch)
    {
        if (!activateOwner("appendParallelBranch") || !graph_ || exec_ ||
            node_count_ == 0u)
        {
            LOG_ERROR("[HIPGraphCapture] Parallel decoration requires a sealed uninstantiated graph owner");
            return false;
        }
        hipStreamCaptureStatus status{};
        if (hipStreamIsCapturing(stream_, &status) != hipSuccess ||
            status != hipStreamCaptureStatusNone)
        {
            LOG_ERROR("[HIPGraphCapture] Parallel decoration cannot mutate an active recording");
            return false;
        }
        const IGPUGraphCapture *sources[] = {&branch.open, &branch.worker, &branch.close};
        std::array<hipGraph_t, 3> fragments{};
        for (std::size_t i = 0u; i < fragments.size(); ++i)
        {
            const auto *source = dynamic_cast<const HIPGraphCapture *>(sources[i]);
            if (!source || source == this || source->deviceOrdinal() != device_ordinal_ ||
                !source->graph() || source->graph() == graph_ || source->nodeCount() == 0u ||
                source->hasExecutable())
            {
                LOG_ERROR("[HIPGraphCapture] Parallel fragment has incompatible graph/device ownership index=" << i);
                return false;
            }
            fragments[i] = source->graph();
        }
        // Every finite sibling is a cold original definition. Reject aliases
        // of Open/progress/Close: a progress-as-body alias would make Close
        // wait for the very worker whose device loop waits for Close.
        std::vector<hipGraph_t> siblings;
        siblings.reserve(branch.body_siblings.size());
        for (const auto* original : branch.body_siblings)
        {
            const auto* sibling = dynamic_cast<const HIPGraphCapture*>(original);
            if (!sibling || sibling == this || sibling->deviceOrdinal() != device_ordinal_ ||
                !sibling->graph() || sibling->graph() == graph_ || !sibling->nodeCount() || sibling->hasExecutable() ||
                std::find(fragments.begin(), fragments.end(), sibling->graph()) != fragments.end() ||
                std::find(siblings.begin(), siblings.end(), sibling->graph()) != siblings.end())
            {
                LOG_ERROR("[HIPGraphCapture] Finite body sibling has incompatible original graph ownership");
                return false;
            }
            siblings.push_back(sibling->graph());
        }
        const auto result = detail::appendNativeParallelBranch<HIPParallelGraphAPI>(graph_, fragments, siblings);
        if (result.error != hipSuccess)
        {
            LOG_ERROR("[HIPGraphCapture] Parallel graph assembly failed operation=" <<
                      result.operation << " error=" << hipGetErrorString(result.error));
            return false;
        }
        std::size_t count = 0u;
        if (hipGraphGetNodes(graph_, nullptr, &count) != hipSuccess)
            return false;
        node_count_ = count;
        (void)enforceComputeNodeBudgetOrReset("appendParallelBranch");
        return true;
    }

    GPUOrderedTimelineTimingSnapshot
    HIPGraphCapture::consumeOrderedTimelineTiming()
    {
        GPUOrderedTimelineTimingSnapshot snapshot;
        if (ordered_timeline_timing_events_.empty())
            return snapshot;
        if (!ordered_timeline_timing_pending_)
        {
            snapshot.state =
                GPUOrderedTimelineTimingState::AwaitingLaunch;
            return snapshot;
        }
        if (!activateOwner("consumeOrderedTimelineTiming"))
        {
            snapshot.state = GPUOrderedTimelineTimingState::Failed;
            snapshot.error = "could not activate the immutable HIP graph owner";
            return snapshot;
        }

        const hipError_t query =
            hipEventQuery(ordered_timeline_timing_events_.back().stop);
        if (query == hipErrorNotReady)
        {
            snapshot.state = GPUOrderedTimelineTimingState::Pending;
            return snapshot;
        }
        if (query != hipSuccess)
        {
            snapshot.state = GPUOrderedTimelineTimingState::Failed;
            snapshot.error = std::string("hipEventQuery failed: ") +
                             hipGetErrorString(query);
            return snapshot;
        }

        snapshot.samples.reserve(ordered_timeline_timing_events_.size());
        for (const auto &timing : ordered_timeline_timing_events_)
        {
            float elapsed_ms = 0.0f;
            const hipError_t elapsed =
                hipEventElapsedTime(&elapsed_ms, timing.start, timing.stop);
            if (elapsed != hipSuccess)
            {
                snapshot.samples.clear();
                snapshot.state = GPUOrderedTimelineTimingState::Failed;
                snapshot.error = std::string("hipEventElapsedTime failed: ") +
                                 hipGetErrorString(elapsed);
                return snapshot;
            }
            snapshot.samples.push_back({
                .name = timing.name,
                .kind = timing.kind,
                .elapsed_ms = static_cast<double>(elapsed_ms),
            });
        }
        ordered_timeline_timing_pending_ = false;
        snapshot.state = GPUOrderedTimelineTimingState::Complete;
        return snapshot;
    }

    void HIPGraphCapture::destroyOrderedTimelineTimingEvents() noexcept
    {
        for (auto &timing : ordered_timeline_timing_events_)
        {
            if (timing.start)
                HIP_WARN_IF_FAIL(hipEventDestroy(timing.start));
            if (timing.stop)
                HIP_WARN_IF_FAIL(hipEventDestroy(timing.stop));
            timing.start = nullptr;
            timing.stop = nullptr;
        }
        ordered_timeline_timing_events_.clear();
        ordered_timeline_timing_pending_ = false;
    }

    GraphUpdateResult HIPGraphCapture::tryUpdate()
    {
        LOG_ERROR("[HIPGraphCapture] tryUpdate() called even though HIP graph "
                  "executable update is not an advertised backend capability");
        return GraphUpdateResult::Failed;
    }

    bool HIPGraphCapture::hasExecutable() const
    {
        return exec_ != nullptr;
    }

    size_t HIPGraphCapture::nodeCount() const
    {
        return node_count_;
    }

    bool HIPGraphCapture::inspectFlatGraphStructure(const GPUFlatGraphLimits& limits,
        std::span<std::byte> scratch,GPUFlatGraphStructure& observed,std::string* error)const
    {
        observed={};if(error)error->clear();
        if(!activateOwner("inspectFlatGraphStructure") || !graph_){
            if(error)*error="Flat graph inspection lost its original backend owner/definition";
            return false;
        }
        struct API {
            using Node=hipGraphNode_t;
            hipGraph_t graph;
            bool nodes(Node* values,std::size_t* count){return hipGraphGetNodes(graph,values,count)==hipSuccess;}
            bool edges(Node* from,Node* to,std::size_t* count){return hipGraphGetEdges(graph,from,to,count)==hipSuccess;}
            bool kind(Node node,GPUFlatGraphNodeKind& value){
                hipGraphNodeType native;
                if(hipGraphNodeGetType(node,&native)!=hipSuccess)return false;
                switch(native){
                case hipGraphNodeTypeKernel:value=GPUFlatGraphNodeKind::Kernel;return true;
                case hipGraphNodeTypeMemcpy:value=GPUFlatGraphNodeKind::Copy;return true;
                case hipGraphNodeTypeMemset:value=GPUFlatGraphNodeKind::Set;return true;
                case hipGraphNodeTypeEmpty:value=GPUFlatGraphNodeKind::Empty;return true;
                case hipGraphNodeTypeWaitEvent:value=GPUFlatGraphNodeKind::EventWait;return true;
                case hipGraphNodeTypeEventRecord:value=GPUFlatGraphNodeKind::EventRecord;return true;
                default:return false;
                }
            }
        } api{graph_};
        return detail::inspectFlatGraph(api,limits,scratch,observed,error);
    }

    bool HIPGraphCapture::validateFlatHelperNodeKinds(std::string *error) const
    {
        const auto fail = [&](const std::string &detail)
        {
            if (error)
                *error = "HIP bounded helper shape: " + detail;
            return false;
        };
        if (!activateOwner("validateFlatHelperNodeKinds") || !graph_)
            return fail("missing owner or native graph");
        size_t count = 0u;
        auto status = hipGraphGetNodes(graph_, nullptr, &count);
        if (status != hipSuccess)
            return fail(hipGetErrorString(status));
        if (count != nodeCount() || count == 0u ||
            count > GPUGraphMemoryContract::kBoundedFlatHelperMaxNodes)
            return fail("helper must own one complete bounded native graph");
        // Match CUDA's cheap native-kind census. No symbol, occupancy, device
        // memory, or execution-state observation belongs in admission proof.
        std::array<hipGraphNode_t, GPUGraphMemoryContract::kBoundedFlatHelperMaxNodes> nodes{};
        status = hipGraphGetNodes(graph_, nodes.data(), &count);
        if (status != hipSuccess)
            return fail(hipGetErrorString(status));
        for (size_t index = 0; index < count; ++index)
        {
            hipGraphNodeType kind;
            status = hipGraphNodeGetType(nodes[index], &kind);
            if (status != hipSuccess)
                return fail(hipGetErrorString(status));
            if (kind != hipGraphNodeTypeKernel && kind != hipGraphNodeTypeMemcpy &&
                kind != hipGraphNodeTypeMemset)
                return fail("forbidden nested/control node at index=" + std::to_string(index) +
                            " kind=" + std::to_string(static_cast<int>(kind)));
        }
        return true;
    }

    bool HIPGraphCapture::inspectKernelNodes(
        std::vector<GPUGraphKernelNodeInfo> &kernel_nodes,
        std::string *error) const
    {
        kernel_nodes.clear();
        if (error)
            error->clear();
        // A successful metadata probe must never consume an earlier launch or
        // API error. Peek before any inspection API can replace its ownership.
        const hipError_t incoming_error = hipPeekAtLastError();
        if (incoming_error != hipSuccess)
        {
            if (error)
                *error = std::string("HIP graph inspection rejected pre-existing error: ") +
                    hipGetErrorString(incoming_error);
            return false;
        }
        if (!activateOwner("inspectKernelNodes"))
            return false;
        if (graph_ == nullptr)
        {
            if (error)
                *error = "cannot inspect HIP kernel nodes without a captured graph";
            return false;
        }

        std::string inspection_error;
        if (!inspectHipKernelNodesRecursive(
                graph_,
                stream_,
                "root",
                0,
                kernel_nodes,
                inspection_error))
        {
            kernel_nodes.clear();
            if (error)
                *error = std::move(inspection_error);
            return false;
        }
        return true;
    }

    /**
     * @brief Destroy original native handles before clearing ownership/accounting state.
     * @note Failed activation or native teardown is fatal: returning would let an
     * enclosing PMA retirement owner falsely publish successful handle destruction.
     */
    void HIPGraphCapture::reset()
    {
        definition_scope_.reset();
        fragment_frontiers_.clear();
        if (native_capture_active_)
        {
            if (!activateOwner("abortCapture")) std::terminate();
            hipGraph_t abandoned = nullptr;
            (void)endNativeCapture(&abandoned);
            if (abandoned && hipGraphDestroy(abandoned) != hipSuccess)
                std::terminate();
        }
        if ((exec_ || graph_) && !activateOwner("reset"))
        {
            LOG_ERROR("[HIPGraphCapture] Cannot release graph resources without their immutable ROCm owner");
            std::terminate();
        }

        const bool account_vram = vramBomEnabled() && (exec_ || graph_);
        const std::size_t released_node_count = node_count_;
        std::size_t free_bytes_before = 0u;
        std::size_t total_bytes_before = 0u;
        hipError_t memory_before_status = hipSuccess;
        if (account_vram)
        {
            memory_before_status = hipMemGetInfo(
                &free_bytes_before,
                &total_bytes_before);
        }
        if (exec_)
        {
            if(hipGraphExecDestroy(exec_)!=hipSuccess) {
                LOG_ERROR("[HIPGraphCapture] Native executable teardown failed before handle/accounting release");
                std::terminate();
            }
            exec_ = nullptr;
        }
        resident_memory_bytes_ = 0u;
        if (graph_)
        {
            if(hipGraphDestroy(graph_)!=hipSuccess) {
                LOG_ERROR("[HIPGraphCapture] Native graph teardown failed before handle/accounting release");
                std::terminate();
            }
            graph_ = nullptr;
        }
        destroyOrderedTimelineTimingEvents();

        if (account_vram)
        {
            std::size_t free_bytes_after = 0u;
            std::size_t total_bytes_after = 0u;
            const hipError_t memory_after_status = hipMemGetInfo(
                &free_bytes_after,
                &total_bytes_after);
            const std::size_t released_resident_bytes =
                memory_before_status == hipSuccess &&
                        memory_after_status == hipSuccess &&
                        total_bytes_before == total_bytes_after &&
                        free_bytes_after > free_bytes_before
                    ? free_bytes_after - free_bytes_before
                    : 0u;
            logVramBomLine(
                "hip_graph_executable",
                "action=reset device=" +
                    std::to_string(device_ordinal_) +
                    " nodes=" + std::to_string(released_node_count) +
                    " released_resident_bytes=" +
                    std::to_string(released_resident_bytes) +
                    " free_before_bytes=" +
                    std::to_string(free_bytes_before) +
                    " free_after_bytes=" +
                    std::to_string(free_bytes_after) +
                    " memory_before_status=" +
                    std::to_string(static_cast<int>(memory_before_status)) +
                    " memory_after_status=" +
                    std::to_string(static_cast<int>(memory_after_status)));
        }
        node_count_ = 0;
        compute_node_count_ = 0u;
    }

    namespace
    {
        /** @brief Active HIP stream-capture dependency frontier snapshot. */
        struct HIPEarlyPacketFrontier
        {
            hipGraph_t graph = nullptr;
            unsigned long long capture_id = 0;
            std::span<const hipGraphNode_t> nodes;
        };

        /** @brief Validate exact HIP capture stream and read its current frontier. */
        HIPEarlyPacketFrontier readHIPEarlyPacketFrontier(hipStream_t stream)
        {
            if (!stream || stream == hipStreamLegacy || stream == hipStreamPerThread)
                throw std::invalid_argument("HIP early packet requires its original explicit stream");
            hipStreamCaptureStatus status{};
            HIPEarlyPacketFrontier result;
            const hipGraphNode_t *nodes = nullptr;
            std::size_t count = 0;
            if (hipStreamGetCaptureInfo_v2(stream, &status, &result.capture_id, &result.graph,
                                           &nodes, &count) != hipSuccess ||
                status != hipStreamCaptureStatusActive || !result.graph || !result.capture_id ||
                (count && !nodes))
            {
                throw std::logic_error("HIP early packet lost its active native capture frontier");
            }
            result.nodes = std::span(nodes, count);
            return result;
        }

        /** @brief Redirect the exact HIP capture stream frontier to checked nodes. */
        void setHIPEarlyPacketFrontier(hipStream_t stream, std::span<hipGraphNode_t> nodes, unsigned flags)
        {
            const hipError_t status =
                hipStreamUpdateCaptureDependencies(stream, nodes.data(), nodes.size(), flags);
            if (status != hipSuccess)
            {
                throw std::runtime_error(
                    std::string("HIP early packet frontier update failed: ") + hipGetErrorString(status));
            }
        }
    } // namespace

    void HIPEarlyPacketPublication::prepare(void *stream)
    {
        const auto native = static_cast<hipStream_t>(stream);
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if (!native || native == hipStreamLegacy || native == hipStreamPerThread ||
            hipStreamIsCapturing(native, &capture) != hipSuccess ||
            capture != hipStreamCaptureStatusNone)
        {
            throw std::logic_error("HIP early packet requires cold preparation on its original stream");
        }
        stream_ = native;
        graph_ = nullptr;
        capture_id_ = 0;
        producer_frontier_.clear();
        packet_frontier_.clear();
    }

    void HIPEarlyPacketPublication::recordCompletedProducer(void *stream)
    {
        const auto native = static_cast<hipStream_t>(stream);
        const auto fork = readHIPEarlyPacketFrontier(native);
        if (native != stream_ || fork.nodes.empty() ||
            (graph_ == fork.graph && capture_id_ == fork.capture_id))
        {
            throw std::logic_error("HIP early packet requires one completed producer on its prepared capture stream");
        }
        graph_ = fork.graph;
        capture_id_ = fork.capture_id;
        producer_frontier_.assign(fork.nodes.begin(), fork.nodes.end());
        packet_frontier_.clear();
    }

    bool HIPEarlyPacketPublication::recordConsumer(void *stream, const std::function<bool()> &record)
    {
        const auto native = static_cast<hipStream_t>(stream);
        const auto primary = readHIPEarlyPacketFrontier(native);
        if (!record || native != stream_ || primary.graph != graph_ || primary.capture_id != capture_id_ ||
            primary.nodes.empty() || producer_frontier_.empty())
        {
            throw std::logic_error("HIP early packet consumer crossed its original producer's native capture unit");
        }

        auto &fork = packet_frontier_.empty() ? producer_frontier_ : packet_frontier_;
        std::vector<hipGraphNode_t> join(primary.nodes.begin(), primary.nodes.end());
        std::erase_if(join, [&](const hipGraphNode_t node) {
            return std::find(fork.begin(), fork.end(), node) != fork.end();
        });
        if (join.empty())
            throw std::logic_error("HIP early packet consumer lost the independent arithmetic completion");

        setHIPEarlyPacketFrontier(native, fork, hipStreamSetCaptureDependencies);
        if (!record())
            return false;
        const auto packet = readHIPEarlyPacketFrontier(native);
        if (packet.graph != graph_ || packet.capture_id != capture_id_ || packet.nodes.empty() ||
            std::equal(packet.nodes.begin(), packet.nodes.end(), fork.begin(), fork.end()))
        {
            throw std::logic_error("HIP early packet consumer did not record a new native completion");
        }
        packet_frontier_.assign(packet.nodes.begin(), packet.nodes.end());
        setHIPEarlyPacketFrontier(native, join, hipStreamAddCaptureDependencies);
        return true;
    }

    std::shared_ptr<IEarlyPacketPublication> makeHIPEarlyPacketPublication()
    {
        return std::make_shared<HIPEarlyPacketPublication>();
    }

} // namespace llaminar2

#endif // HAVE_ROCM
