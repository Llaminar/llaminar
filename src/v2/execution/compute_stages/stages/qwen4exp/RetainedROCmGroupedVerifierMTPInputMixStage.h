/**
 * @file RetainedROCmGroupedVerifierMTPInputMixStage.h
 * @brief Graph lowering pass collapsing QFN MTP predictor input mix
 *        (`norm_hidden`, `norm_embedding`, `concat`, `fc`) into ONE persistent
 *        60x1024 ROCm cooperative megakernel for both Draft (M=1) and ShiftedPrefill (M=1..15).
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "loaders/PreparedWeightStore.h"
#include "memory/BufferArena.h"
#include <cstdint>
#include <optional>
#include <string>

namespace llaminar2
{
    struct RetainedROCmGroupedVerifierMTPInputMixDecl
    {
        DeviceId device{};
        int row_capacity = 0;
        int hidden = 0;
        float eps = 1e-6f;
        std::optional<Qwen4ExpIntInput> live_rows_input;
        const std::int32_t *live_rows_fallback = nullptr;

        TensorBase *hidden_in = nullptr;
        BufferId hidden_in_id{};
        TensorBase *hidden_gain = nullptr;
        TensorBase *norm_hidden_out = nullptr;
        BufferId norm_hidden_out_id{};

        TensorBase *embedding_in = nullptr;
        BufferId embedding_in_id{};
        TensorBase *embedding_gain = nullptr;
        TensorBase *norm_embedding_out = nullptr;
        BufferId norm_embedding_out_id{};

        TensorBase *concat_out = nullptr;
        BufferId concat_out_id{};
        TensorBase *projected_out = nullptr;
        BufferId projected_out_id{};

        PreparedWeightStore *fc_store = nullptr;
        std::optional<PreparedWeightRef> fc_ref;
        const ITensor *fc_weight = nullptr;
    };

    bool lowerRetainedROCmGroupedVerifierMTPInputMix(
        ComputeGraph &graph,
        const std::string &prefix,
        BufferArena &arena);

    /** @brief Extract the immutable InputMix declaration from a lowered ROCm InputMix stage, if matched. */
    std::optional<RetainedROCmGroupedVerifierMTPInputMixDecl>
    inspectRetainedROCmGroupedVerifierMTPInputMixDecl(const IComputeStage &stage);
} // namespace llaminar2
