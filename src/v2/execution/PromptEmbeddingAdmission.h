/**
 * @file PromptEmbeddingAdmission.h
 * @brief GPU request-admission write of a participant's prompt-embedding bank.
 *
 * The single production body that DeviceGraphOrchestrator runs at request
 * admission on its exact admission stream: the staged map words (H2D), then
 * the rows, either uploaded from host rows or encoded in place by a device
 * producer (PromptEmbeddingRowSource::Device), then publication of both bank
 * roots on that stream. The orchestrator's readiness event, recorded after
 * this call, orders every graph reader. Kept free of the orchestrator so the
 * CUDA admission test runs exactly this code against real device banks.
 *
 * A dense TP participant carries a PromptEmbeddingPeerRoute instead: the
 * original continuation member encodes once and every member enters one
 * rooted native broadcast of exactly the live rows (see
 * PromptEmbeddingPeerPublication.h). Host rows are never uploaded under TP.
 */
#pragma once

#include "PromptEmbeddingPeerPublication.h"
#include "PromptEmbeddingStaging.h"
#include "../backends/DeviceId.h"

#include <optional>

namespace llaminar2
{
class IBackend;
class TensorBase;

/** @brief Device bank roots of one GPU participant. */
struct PromptEmbeddingDeviceBank
{
    TensorBase *rows = nullptr; ///< FP32 [row capacity, width], device storage allocated.
    TensorBase *map = nullptr;  ///< INT32 [map capacity], device storage allocated.
    int width = 0;              ///< Row width (d_model).
    std::optional<PromptEmbeddingPeerRoute> peer; ///< Dense TP rooted publication; empty for a singleton.
};

/**
 * @brief Write the staged request into @p bank on @p stream and mark it published.
 * @param staging Participant staging; a no-op when nothing is owed.
 * @param device Exact GPU owning the bank.
 * @param stream Exact non-null request-admission stream.
 * @return False (logged, staging still owed) when a copy, the producer or the
 *         peer collective fails. A member that fails while it owes a peer
 *         transfer requests the TP abort, so no peer stays blocked in the
 *         rooted collective.
 * @details Performs no allocation and no host synchronization; the staged
 * host words, rows and producer inputs stay retained until the next stage().
 */
[[nodiscard]] bool admitPromptEmbeddingBankOnStream(PromptEmbeddingStaging &staging,
                                                    const PromptEmbeddingDeviceBank &bank, IBackend &backend,
                                                    DeviceId device, void *stream);
} // namespace llaminar2
