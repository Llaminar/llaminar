/**
 * @file DeepSeekV4VerifierUndoStage.h
 * @brief The publication edge of verifier rows that ran as decode rows: write back what the uncommitted rows replaced.
 *
 * Such rows have already written the committed attention state of every layer (DeepSeekV4VerifierUndo.h). After the decision this stage
 * records one launch that restores, in every layer, the slots of the rows that the transaction does not commit. The frontier stays with
 * the parent transaction, as for DeepSeekV4VerifierBankPublicationStage.
 */
#pragma once

#include "DeepSeekV4VerifierBankPublicationStage.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"

#include <memory>

namespace llaminar2::serving_step { struct Window; }

namespace llaminar2::deepseek4
{
/** @return The stage. CUDA only. @param registry Filled by the verifier graphs of this participant before this stage is prepared. */
[[nodiscard]] std::unique_ptr<IComputeStage> makeDeepSeekV4VerifierUndoStage(BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace,
    std::shared_ptr<const VerifierUndoRegistry> registry, DeepSeekV4VerifierBankReceipt receipt);

/** @return The stage restoring rejected rows across seats of a serving decode body. CUDA only. */
[[nodiscard]] std::unique_ptr<IComputeStage> makeDeepSeekV4ServingVerifierUndoStage(BufferArena &arena, const DeepSeekV4VerifierWorkspace &workspace,
    std::shared_ptr<const VerifierUndoRegistry> registry, DeviceId owner, unsigned perSeatRows, const serving_step::Window *window);
} // namespace llaminar2::deepseek4
