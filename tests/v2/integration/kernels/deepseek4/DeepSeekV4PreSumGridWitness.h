/** @file DeepSeekV4PreSumGridWitness.h
 * @brief Authenticate a private captured two-grid layer before replacing the
 * compute entries with launch-dimension probes. The production selector and
 * device handles stay intact. Never modify the graph used to compare bytes.
 */
#pragma once

namespace llaminar2::deepseek4::cuda::test_detail
{
    /** @brief Require one selector and one of each expected compute entry,
     * including child graphs. Each probe writes grid and block dimensions in
     * its own six-word slot, independent of graph node enumeration order. */
    template<class IsPost>
    void installPreSumWitness(cudaGraph_t root, unsigned *submitted, std::string_view selector,
        std::string_view preEntry, IsPost isPost)
    {
        unsigned selectors = 0, pres = 0, posts = 0;
        const auto observe = [&](auto &&self, cudaGraph_t graph) -> void {
            std::size_t n = 0;
            CUDA_OK(cudaGraphGetNodes(graph, nullptr, &n));
            std::vector<cudaGraphNode_t> nodes(n);
            CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &n));
            for (auto node : nodes)
            {
                cudaGraphNodeType type{};
                CUDA_OK(cudaGraphNodeGetType(node, &type));
                if (type == cudaGraphNodeTypeGraph)
                {
                    cudaGraph_t child{};
                    CUDA_OK(cudaGraphChildGraphNodeGetGraph(node, &child));
                    self(self, child);
                }
                if (type != cudaGraphNodeTypeKernel) continue;
                cudaKernelNodeParams params{};
                CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
                const char *entryName = nullptr;
                CUDA_OK(cudaFuncGetName(&entryName, params.func));
                const std::string_view name(entryName);
                if (name.contains(selector)) { ++selectors; continue; }
                if (name.contains("publishSubmittedGrid")) continue; // A third role that already is a probe.
                const bool pre = name.contains(preEntry);
                ASSERT_NE(pre, isPost(name)) << name;
                if (pre) ++pres; else ++posts;
                auto *slot = submitted + (pre ? 0 : 6);
                void *argsForProbe[]{&slot};
                params.func = submittedGridProbeEntry();
                params.sharedMemBytes = 0;
                params.kernelParams = argsForProbe;
                CUDA_OK(cudaGraphKernelNodeSetParams(node, &params));
            }
        };
        ASSERT_NO_FATAL_FAILURE(observe(observe, root));
        ASSERT_EQ(selectors, 1u);
        ASSERT_EQ(pres, 1u);
        ASSERT_EQ(posts, 1u);
    }
}
