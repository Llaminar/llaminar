/**
 * @file GPUGraphKernelCensus.h
 * @brief Name the kernels of a recorded graph that exceeds its kernel limit.
 *
 * The count alone does not say which stages to fuse. The native graph is
 * complete here but is never instantiated or launched, so reading it costs
 * nothing at run time. The list is written at DEBUG only.
 */
#pragma once

#include "backends/IGPUGraphCapture.h"
#include "utils/Logger.h"

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace llaminar2
{
    /**
     * @brief Log each kernel of @p capture once, with the number of its nodes.
     * @param tag What rejected the graph; the first word of every line.
     * @param context Device and graph, for the reader.
     * @param branches Adds the kernels inside conditional branches, which the limit counts and
     *        inspectKernelNodes() does not enter. A backend without conditional nodes passes nothing.
     */
    template <class Branches = std::nullptr_t>
    void logRejectedGraphKernels(IGPUGraphCapture &capture, std::string_view tag, const std::string &context,
                                 Branches &&branches = nullptr)
    {
        if (!Logger::getInstance().shouldLog(LogLevel::VERBOSITY_DEBUG)) return;
        std::vector<GPUGraphKernelNodeInfo> nodes;
        std::string error;
        if (!capture.inspectKernelNodes(nodes, &error))
        {
            LOG_DEBUG("[" << tag << "] " << context << " kernels unreadable: " << error);
            return;
        }
        const auto list = [&](const char *where) {
            std::map<std::string, std::size_t> census;
            for (const auto &node : nodes) ++census[node.name];
            for (const auto &[name, count] : census)
                LOG_DEBUG("[" << tag << "] " << context << where << " count=" << count << " " << name);
        };
        list("");
        if constexpr (!std::is_same_v<std::remove_cvref_t<Branches>, std::nullptr_t>)
        {
            nodes.clear();
            if (branches(nodes, error))
                list(" in conditional branches");
            else
                LOG_DEBUG("[" << tag << "] " << context << " conditional branches unreadable: " << error);
        }
    }
} // namespace llaminar2
