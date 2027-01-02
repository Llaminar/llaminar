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
    bool block_drafter = false;       ///< That drafter proposes a whole block at once (DSpark).
    bool cpu_experts = false;         ///< The cards share the experts with CPU shards on the same host.
    bool images = false;              ///< The server has a vision projector (--mmproj).
    std::string_view architecture;
};
/** Requests that a session with CPU experts runs together at most: the CPU ranks retain one exact graph for each number of rows. */
inline constexpr int kMostGPUServingSeatsWithCPUExperts = 8;
/** @return Why these facts keep the ring, or empty if the pool serves them. */
inline std::string gpuServingRefusal(const GPUServingFacts &facts)
{
    if (!facts.serving && (facts.architecture != kDeepSeekV4Architecture || facts.cuda_cards <= 1))
        return "the paged pool belongs to serving sessions; this command drives the runner directly";
    if (facts.cuda_cards <= 0) return "the paged pool on a GPU needs CUDA devices that hold the whole model";
    const auto &can = modelCapabilitiesOf(facts.architecture);
    if (!(facts.cuda_cards == 1 ? can.paged_gpu_kv : can.paged_gpu_group))
        return "the " + std::string(facts.architecture) + " graph has no serving bodies for " + (facts.cuda_cards == 1 ? "a single GPU yet" : "several GPUs yet");
    if (facts.cpu_experts && (facts.drafter || facts.mtp))
        return "a session with CPU experts does not draft yet; start with --no-mtp";
    // Its prompt pieces have exact sizes, so a piece can end inside an image, whose rows all attend to each other.
    if (facts.cpu_experts && facts.images)
        return "a session with CPU experts takes text only; start without --mmproj, or keep every expert on the CUDA cards (one --expert-tier)";
    if (facts.drafter && !(facts.block_drafter && can.paged_gpu_predictor))
        return "the drafter of the " + std::string(facts.architecture) + " model has no serving bodies on a GPU yet (--no-mtp leaves it out)";
    if (facts.mtp && !can.paged_gpu_predictor)
        return "the predictor of the " + std::string(facts.architecture) + " graph has no serving bodies on a GPU yet (--mtp)";
    return {};
}

/**
 * @brief Whether a server may answer requests one after the other on a GPU when the paged pool refused it.
 *
 * Models whose GPU serving path has been replaced by the paged serving session never fall back silently to
 * the deprecated ring-KV one-at-a-time session.
 */
inline std::string oneAtATimeGPUServingRefusal(std::string_view architecture, bool primary_is_gpu,
    bool primary_is_cuda, std::string_view pool_refusal)
{
    const auto reason = [&]() {
        return pool_refusal.empty() ? std::string("the session was not admitted") : std::string(pool_refusal);
    };
    if (architecture == kDeepSeekV4Architecture && primary_is_gpu)
        return "DeepSeek-V4 on a GPU is served by the paged KV serving session only, and this placement has none: " + reason();
    if (architecture == "qwen4exp" && primary_is_cuda)
        return "Qwen4Exp on CUDA is served by the paged KV serving session only, and this placement has none: " + reason();
    return {};
}

/**
 * @brief Whether a server may answer requests one after the other when the pool refused it.
 *
 * A block drafter (DSpark) on a GPU drafts from per-seat rings that only a paged session owns, and the serial decode has no
 * admitted drafter request in a server, so the ring would fail on its first request.
 * @param block_drafter_on_gpu The plan has a DSpark drafter and its primary device is a GPU.
 * @param pool_refusal Why the pool refused (gpuServingRefusal or the planner); may be empty.
 * @return Why the server must refuse to start, or empty if the ring may serve.
 */
inline std::string oneAtATimeGPUDrafterRefusal(bool block_drafter_on_gpu, std::string_view pool_refusal)
{
    if (!block_drafter_on_gpu) return {};
    return "a DSpark drafter on a GPU is served by the paged serving session only, and this placement has none: " +
        (pool_refusal.empty() ? std::string("the session was not admitted") : std::string(pool_refusal)) +
        "; start with --no-mtp or use a placement the session admits";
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
    bool cpu_experts = false;         ///< Steps also need experts on CPUs: the host takes part in every turn of a window.
    /**
     * Memory that the session may take on each card; more would be missing for owners that are planned after it. Zero: just what one full
     * context takes, to learn how much the others leave. Absent: whatever the plan leaves.
     */
    std::optional<std::size_t> most_bytes{};
};
} // namespace llaminar2
