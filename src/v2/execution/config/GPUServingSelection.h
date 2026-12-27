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
    int cuda_cards = 0;               ///< CUDA cards that compute the whole model together, all experts included. Zero: another device layout.
    bool mtp = false;                 ///< The server keeps capacity for speculative decoding.
    bool drafter = false;             ///< The drafts come from a model of their own.
    bool images = false;              ///< Prompts can bring images.
    std::string_view architecture;
};
/** @return Why these facts keep the ring, or empty if the pool serves them. */
inline std::string gpuServingRefusal(const GPUServingFacts &facts)
{
    if (!facts.serving) return "the paged pool belongs to serving sessions; this command drives the runner directly";
    if (facts.cuda_cards <= 0) return "the paged pool on a GPU needs CUDA devices that hold the whole model";
    const auto &can = modelCapabilitiesOf(facts.architecture);
    if (!(facts.cuda_cards == 1 ? can.paged_gpu_kv : can.paged_gpu_group))
        return "the " + std::string(facts.architecture) + " graph has no serving bodies for " + (facts.cuda_cards == 1 ? "a single GPU yet" : "several GPUs yet");
    if (facts.drafter) return "the drafter of the " + std::string(facts.architecture) + " model has no serving bodies on a GPU yet (--no-mtp leaves it out)";
    if (facts.images && facts.cuda_cards > 1) return "image prompts have no serving bodies for several GPUs yet (--mmproj)";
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
    /**
     * Memory that the session may take on each card; more would be missing for owners that are planned after it. Zero: just what one full
     * context takes, to learn how much the others leave. Absent: whatever the plan leaves.
     */
    std::optional<std::size_t> most_bytes{};
};
} // namespace llaminar2
