/**
 * @file GPUServingSelection.h
 * @brief Whether requests on a GPU run in the seats of a paged pool.
 *
 * No option chooses between the pool and the ring. The pool serves every model and device layout that it
 * can compute; the reasons below are the list of what is still missing. A layout with a reason keeps the ring, one
 * request at a time.
 */
#pragma once

#include "execution/config/PackedCPUServingSelection.h"
#include "execution/config/RuntimeConfig.h"
#include "kernels/common/ServingStepRules.h"
#include "models/ModelCapabilities.h"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

namespace llaminar2
{
/** @brief Startup facts; no defaults are implied. */
struct GPUServingFacts
{
    bool serving = false;             ///< The command answers requests through a session.
    bool single_cuda = false;         ///< One CUDA GPU computes the whole model, all experts included.
    bool mtp = false;                 ///< The server keeps capacity for speculative decoding.
    std::string_view architecture;
};
/** @return Why these facts keep the ring, or empty if the pool serves them. */
inline std::string gpuServingRefusal(const GPUServingFacts &facts)
{
    if (!facts.serving) return "the paged pool belongs to serving sessions; this command drives the runner directly";
    if (!facts.single_cuda) return "the paged pool on a GPU needs one CUDA device that holds the whole model";
    if (!modelCapabilitiesOf(facts.architecture).paged_gpu_kv)
        return "the " + std::string(facts.architecture) + " graph has no serving bodies for a GPU yet";
    if (facts.mtp && !modelCapabilitiesOf(facts.architecture).paged_gpu_predictor)
        return "the predictor of the " + std::string(facts.architecture) + " graph has no serving bodies on a GPU yet (--mtp)";
    return {};
}

/**
 * @brief Steps of one launch.
 *
 * New requests and cancellations wait for the end of a window, and a client gets its tokens then. A longer window saves
 * launches and reads.
 */
inline constexpr int kGPUServingWindowSteps = 8;

/** @return Drafts of a request in one step: as many as the server may use, but not more than a window can hold. */
inline int gpuServingDrafts(int capacity) { return std::clamp(capacity, 0, static_cast<int>(serving_step::kMaxDrafts)); }

/** Recurrent states that a GPU keeps at most. Saving one looks at all of them to find the one used longest ago. */
inline constexpr std::size_t kMostGPUServingCheckpoints = 64;

/** Pages that go to or come from the lower tier at once, at most. They take GPU memory from the pool. */
inline constexpr std::size_t kMostGPUServingStagingPages = 64;

/** @brief What the planner needs to size a pool on a GPU. */
struct GPUServingRequest
{
    int seats = 0;                    ///< Requests that run together.
    ServingGeometry geometry{};       ///< Page and prompt chunk.
    int window_steps = 0;             ///< Steps of one launch.
    int drafts = 0;                   ///< Tokens that a request drafts at most in one step; zero without a predictor.
    std::optional<PagedKVTierLimits> lower_tier{}; ///< RAM, and maybe disk, below the GPU. Absent: pages exist on the GPU only.
    bool records_logits = false;      ///< Diagnostic: requests may ask for the logits behind their outputs.
};
} // namespace llaminar2
