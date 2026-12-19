/**
 * @file DeepSeekV4CompressedStatePublication.h
 * @brief Participant-local compact-bank dependency contract for DeepSeek-V4.
 *
 * Ordinary retained M1 CUDA owns an authenticated position snapshot and can
 * finish reading and replacing its single carry slot in the same CTA. A
 * chunk may have several interval readers, so its original pool and carry
 * nodes remain separate. Attention consumes the pool frontier; before the
 * layer retires, all carry writers must also be complete.
 */
#pragma once

#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4ExactDecodeRow.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2::deepseek4
{
    /** @brief The named original bank outputs; `carry` equals `pool` when one operation owns both. */
    struct CompressedStateFrontier {
        std::string pool;
        std::string carry;
    };

    /**
     * @brief Admit the original fixed CUDA decode slot, not a row inferred from capacity alone.
     * @param row Original participant's fixed-row certificate, absent for separate chunk publications.
     * @return Which writer owns the carry for this execution mode.
     */
    [[nodiscard]] inline DeepSeekV4PrimitiveStage::CompressorCarry compressedStateCarryPolicy(
        const std::optional<ExactDecodeRow> &row)
    {
        using Policy = DeepSeekV4PrimitiveStage::CompressorCarry;
        return row ? Policy::CommitOriginalDecodeRow : Policy::SeparatePublication;
    }

    /** @brief Compressed state always binds original pool operands, never another stage variant. */
    struct CompressedStateInvocation {
        DeviceId device;
        const IMPIContext *mpi;
        Qwen4ExpStageRows rows;
        DeepSeekV4PrimitiveStage::CompressorPool pool;
    };

    /**
     * @brief Declare an original compressed-bank frontier without backend launch details.
     * @param graph Participant-local graph of the current original layer.
     * @param prefix Qualified compact-stream identity (attention or indexer).
     * @param publication Immutable device, row count and original compact state roots.
     * @param kv Producer of the original fresh KV projection.
     * @param score Producer of the corresponding unbiased FP32 scores.
     * @return The two original publication edges. The caller must fence carry retirement.
     * @throws std::invalid_argument If the two projection roots do not belong to this participant.
     */
    [[nodiscard]] inline CompressedStateFrontier appendCompressedStatePublication(ComputeGraph &graph,
        const std::string &prefix, CompressedStateInvocation publication,
        const std::string &kv, const std::string &score)
    {
        using Stage = DeepSeekV4PrimitiveStage;
        const auto &a = publication.pool;
        const bool commit = a.carry == Stage::CompressorCarry::CommitOriginalDecodeRow;
        // Seal both original operations before mutating the graph. The single
        // row program has no obsolete second writer of the same physical slot.
        const auto pool = prefix + (commit ? "_decode_commit" : "_pool");
        const auto carry = commit ? pool : prefix + "_store";
        std::unique_ptr<Stage> carry_stage;
        if (!commit)
            carry_stage = std::make_unique<Stage>(Stage::Params{.device_id = publication.device,
                .mpi_ctx = publication.mpi, .rows = publication.rows,
                .operation = Stage::CompressorStore{a.geometry, a.positions, a.kv, a.score, a.ape, a.stateKV, a.stateScore}});
        const auto device = publication.device;
        const auto *const kv_node = graph.getNode(kv);
        const auto *const score_node = graph.getNode(score);
        if (!kv_node || !score_node || kv_node->device != device || score_node->device != device)
            throw std::invalid_argument("DeepSeek-V4 compressed state requires its own projection roots");
        graph.addNode(pool, std::make_unique<Stage>(Stage::Params{.device_id = device,
            .mpi_ctx = publication.mpi, .rows = std::move(publication.rows), .operation = std::move(publication.pool)}),
            device).addDependency(pool, kv);
        if (score != kv) graph.addDependency(pool, score);
        if (carry_stage) graph.addNode(carry, std::move(carry_stage), device).addDependency(carry, pool);
        return {pool, carry};
    }
} // namespace llaminar2::deepseek4
