/**
 * @file DeepSeekV4ResidentPostBufferContract.h
 * @brief Preserve the original storage preparation obligations of a resident post-attention cut.
 *
 * Logical publication is not proof of materialized physical storage. Arena
 * writes which required cold preparation still require it after contraction;
 * persistent prebound outputs remain write-only and are not rebound. Internal
 * data dependencies never become new external input coherency edges.
 */
#pragma once

#include "memory/StageBufferContract.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace llaminar2::deepseek4
{
    /**
     * @brief Fold one original stage's write declarations into the new arena frontier.
     * @param destination The resident stage's external read and original write contract.
     * @param original Exact cold contract of a removed arithmetic or packet stage.
     * @throws std::logic_error If writers describe the same arena root with inconsistent types.
     */
    inline void appendResidentPostWrites(StageBufferContract &destination, const StageBufferContract &original)
    {
        for (auto write : original.allWrites())
        {
            const auto prior = std::find_if(destination.outputs.begin(), destination.outputs.end(),
                [&](const auto &output) { return write.id == output.id; });
            // READWRITE's external read obligation was independently derived
            // by the original DAG tracker, not by this write-only builder.
            if (prior == destination.outputs.end())
            {
                write.access = BufferAccess::WRITE;
                destination.outputs.push_back(write);
            }
            else
            {
                if (prior->dtype && write.dtype && std::string_view(prior->dtype) != write.dtype)
                    throw std::logic_error("DeepSeek-V4 resident post has incompatible original arena write types");
                if (!prior->dtype) prior->dtype = write.dtype;
                prior->prepare_write_storage |= write.prepare_write_storage;
            }
        }
    }
}
