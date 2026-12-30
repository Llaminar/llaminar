/**
 * @file DeepSeekV4DSparkCUDAMarkovStage.h
 * @brief Bind original prepared W1/W2, confidence, and compact proposal roots.
 */
#pragma once
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "memory/GraphArenaStorageLayout.h"
#include <array>
#include <memory>

#include <optional>

namespace llaminar2 { class BufferArena; class IComputeStage; class ITensorGemm; }
namespace llaminar2::deepseek4
{
class DeepSeekV4DrafterManifest;
class DeepSeekV4PreparedDrafter;

class InlineSum;

/** @brief Cold arena declaration and retained Markov graph stage. */
class DSparkCUDAMarkovStage final
{
public:
    /** @brief External anchor and proposal destination used when serving on a GPU window. */
    struct ServingEndpoints
    {
        const std::int32_t *anchor = nullptr;
        std::int32_t *proposals = nullptr;
        int requests = 1;
    };

    /** @return Logit columns allocated per row for @p participants sharing the vocabulary head. */
    [[nodiscard]] static int logitsColumns(const DeepSeekV4DrafterManifest &manifest, int participants);
    /** @brief Declare HC/head, rolling numerical operands and exact strided proposal roots. */
    [[nodiscard]] static std::array<GraphArenaStorageEntry, 10> declareActivations(
        const DeepSeekV4DrafterManifest &manifest, DeviceId device, int supportStride, int maxRequests = 1,
        int vocabParticipants = 1, int maxProposals = 0);
    /**
     * @param participants Cards that share the drafter, or 1.
     * @return Original serial scratch, before physical materialization. With a shared vocabulary it includes the eight-bit copy of the own head columns.
     */
    [[nodiscard]] static WorkspaceRequirements quoteWorkspace(const DeepSeekV4DrafterManifest &manifest, int participants, int maxRequests = 1);
    /**
     * @brief Bind the original prepared pair and GPU-resident anchor with no host proposal state.
     * @param proposals Rows to compute, at most the draft block. The recurrence goes forward only, so later rows change nothing in front of them.
     * @param serving Optional external anchor and proposal pointers for paged GPU serving.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeGreedy(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int proposals,
        std::optional<ServingEndpoints> serving = std::nullopt);
    /** @return Whether the participants of a split drafter can share the vocabulary: BF16 head and floating bias. Other formats keep whole ones on every card. */
    [[nodiscard]] static bool sharesVocabulary(const DeepSeekV4PreparedDrafter &owner, const ITensorGemm &head);
    /**
     * @brief The vocabulary head and makeGreedy() as one stage in which every participant computes its own columns.
     * @param proposals Rows to compute, see makeGreedy().
     * @param head Prepared vocabulary matrix of the target. @p owner keeps its store alive.
     * @param sum Endpoint of the communicator that also joins the halves of the draft layers.
     * @param serving Optional external anchor and proposal pointers for paged GPU serving.
     */
    [[nodiscard]] static std::unique_ptr<IComputeStage> makeSharedGreedy(
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int proposals, const ITensorGemm &head, const InlineSum &sum,
        std::optional<ServingEndpoints> serving = std::nullopt);
private:
    struct Shared;
    [[nodiscard]] static std::unique_ptr<IComputeStage> make(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int proposals, const Shared *shared,
        std::optional<ServingEndpoints> serving);
};
} // namespace llaminar2::deepseek4
