/**
 * @file DeepSeekV4VerifierCarryProjection.h
 * @brief Bind original target compressor GEMMs directly to pending layer intervals.
 *
 * The root allocation outlives every exact-width child. A child only owns
 * metadata for the live matrix, so neither the compressor nor the publisher
 * needs a second copy of the projected KV or gate rows.
 */
#pragma once

#include "DeepSeekV4VerifierWorkspace.h"
#include "execution/compute_stages/stages/GEMMArenaReshapeStage.h"
#include "loaders/PreparedWeightStore.h"
#include "memory/BufferArena.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace llaminar2::deepseek4
{
/** @brief Authentic target weight suffix consumed by one FP32 pending projection bank. */
[[nodiscard]] inline std::string_view verifierCarryProjectionSuffix(DeepSeekV4PendingBank bank)
{
    switch (bank)
    {
    case DeepSeekV4PendingBank::AttentionKV: return "attn_compressor_kv.weight";
    case DeepSeekV4PendingBank::AttentionScoreWithAPE: return "attn_compressor_gate.weight";
    case DeepSeekV4PendingBank::IndexerKV: return "indexer_compressor_kv.weight";
    case DeepSeekV4PendingBank::IndexerScoreWithAPE: return "indexer_compressor_gate.weight";
    default: throw std::invalid_argument("DeepSeek-V4 verifier projection needs a pending FP32 carry bank");
    }
}

/**
 * @brief Build the original prepared projection with the verifier's native serial-row arithmetic.
 * @param arena Original participant's canonical activation and pending roots.
 * @param workspace Same admitted layout shared by tentative readers and the prefix publisher.
 * @param participantLayer Index in this participant's original local layer interval.
 * @param originalLayer Original model layer number used by its frozen weights.
 * @param bank Which KV or gate projection is written; a gate destination will receive APE later.
 * @param liveRows Exact live verifier width, including its initial input.
 * @param normalized Original complete normalized rows at offset zero.
 * @param weight Frozen original target projection, not a sidecar or unrelated layer binding.
 * @param store Original target model's prepared kernel store, retained by the session.
 * @return Existing prepared GEMM stage with stable, authenticated arena metadata.
 */
[[nodiscard]] inline std::unique_ptr<GEMMArenaReshapeStage> makeDeepSeekV4VerifierCarryProjection(
    BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace, std::size_t participantLayer,
    int originalLayer, DeepSeekV4PendingBank bank, int liveRows, BufferId normalized,
    const WeightBinding &weight, PreparedWeightStore &store)
{
    const auto suffix = verifierCarryProjectionSuffix(bank);
    const auto output = workspace.pending(participantLayer, bank);
    const auto device = workspace.geometry().device;
    if (originalLayer < 0 || !weight.tensor || !weight.immutable || weight.identity.layer != originalLayer ||
        weight.identity.canonical_name != "blk." + std::to_string(originalLayer) + "." + std::string(suffix) ||
        !weight.prepared || weight.prepared->model_id != store.modelId() || weight.identity.model_id != store.modelId() ||
        weight.prepared->device != device || weight.prepared->binding_id != weight.binding_id ||
        !store.gemmKernel(*weight.prepared))
        throw std::invalid_argument("DeepSeek-V4 verifier projection lost its original prepared target weight");
    const auto &shape = weight.tensor->shape();
    if (liveRows <= 0 || liveRows > output.view.capacityRows || shape.size() != 2 || !shape[1] || !shape[0] ||
        shape[1] > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        shape[0] > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        output.view.rowBytes % sizeof(float) || output.view.rowBytes / sizeof(float) != shape[0])
        throw std::invalid_argument("DeepSeek-V4 verifier carry native shape differs from its admitted layer interval");
    const auto *input = arena.getTensor(normalized);
    if (!input || input->shape().size() != 2 || input->shape()[0] < static_cast<std::size_t>(liveRows) ||
        input->shape()[1] != shape[1])
        throw std::invalid_argument("DeepSeek-V4 verifier projection must borrow contiguous original normalized rows");
    auto in = FP32ArenaReshape::fromArenaRange(arena, normalized, {static_cast<std::size_t>(liveRows), shape[1]}, 0, device);
    auto out = FP32ArenaReshape::fromArenaRange(arena, output.root,
        {static_cast<std::size_t>(liveRows), shape[0]}, output.view.offsetBytes, device);
    return std::make_unique<GEMMArenaReshapeStage>(GEMMStage::Params{
        .device_id = device, .B = weight.tensor, .m = liveRows, .n = static_cast<int>(shape[0]),
        .k = static_cast<int>(shape[1]), .gemm_context = GemmContext::ATTN,
        .force_decode_equivalent_verifier_prefill = true,
        .prepared_ref = weight.prepared, .prepared_store = &store}, std::move(in), std::move(out));
}
} // namespace llaminar2::deepseek4
