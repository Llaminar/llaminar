/**
 * @file DeepSeekV4ServingRows.h
 * @brief Arena memory for bodies of a serving session with one token of each of several requests.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4VerifierWorkspace.h"

#include <memory>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief What such a body needs beside the ordinary graph. The planner prices this list and the factory allocates it. */
class DeepSeekV4ServingRows final
{
public:
    struct Request
    {
        DeviceId device;
        int rows = 0;    ///< Of the largest body.
        int context = 0;
        int cards = 0;   ///< That compute each layer together.
        int vocabulary = 0;
        bool cpu_experts = false; ///< The cards share the experts with CPU shards, so no row can fold its experts on the card.
        CountedRoutedArithmetic arithmetic{};
    };
    /** @throws std::invalid_argument for a request whose rows cannot have the bytes of a decode step. */
    [[nodiscard]] static std::shared_ptr<const DeepSeekV4ServingRows> declare(const DeepSeekV4MemoryGeometry &model, const Request &request);

    [[nodiscard]] const std::shared_ptr<const DeepSeekV4VerifierWorkspace> &workspace() const noexcept { return workspace_; }
    /** @return Every root to register. The complete logits are not one of them: the session owns them for all models. */
    [[nodiscard]] const std::vector<GraphArenaStorageEntry> &entries() const noexcept { return entries_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
    DeepSeekV4ServingRows() = default;
    std::shared_ptr<const DeepSeekV4VerifierWorkspace> workspace_;
    std::vector<GraphArenaStorageEntry> entries_;
    std::size_t bytes_ = 0;
};
} // namespace llaminar2::deepseek4
