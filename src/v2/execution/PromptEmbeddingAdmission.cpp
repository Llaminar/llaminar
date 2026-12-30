/**
 * @file PromptEmbeddingAdmission.cpp
 * @brief GPU request-admission write of a participant's prompt-embedding bank (see header).
 */
#include "PromptEmbeddingAdmission.h"

#include "../backends/IBackend.h"
#include "../collective/ILocalTPContext.h"
#include "../tensors/Tensors.h"
#include "../transfer/TransferEngine.h"
#include "../utils/Logger.h"
#include "../utils/PerfStatsCollector.h"

#include <exception>
#include <string>

namespace llaminar2
{
namespace
{
/**
 * @brief Encode the device producer's rows straight into @p bank on @p stream.
 * @return False (logged) when the producer rejects or fails to enqueue.
 */
bool encodeDeviceRows(const PromptEmbeddingRows &staged, const PromptEmbeddingDeviceBank &bank, DeviceId device,
                      void *stream)
{
    try
    {
        staged.device_rows->encoder->encodeIntoBank(staged.device_rows->images,
                                                    static_cast<float *>(bank.rows->gpu_data_ptr()),
                                                    bank.rows->numel() / static_cast<std::size_t>(bank.width), stream);
    }
    catch (const std::exception &error)
    {
        LOG_ERROR("[PromptEmbeddingAdmission] Device prompt-embedding producer failed: " << error.what());
        return false;
    }
    PerfStatsCollector::addCounter("request_admission", "prompt_embedding_device_images",
        static_cast<double>(staged.device_rows->images.size()), "prefill", device.toString(),
        {{"owner", "model_prompt_embedding_bank"}});
    return true;
}

/**
 * @brief This member's leg of the rooted TP publication (see PromptEmbeddingPeerPublication.h).
 * @details The producer's tower write is published and joined on the same
 * stream before its rooted send, so the collective reads completed rows. Both
 * legs pass the identical live element count; consumers receive in place
 * into their own admitted bank. Root sendbuff == recvbuff is NCCL's in-place
 * broadcast, so the producer's bank is never rewritten.
 */
bool publishPeerRows(const PromptEmbeddingRows &staged, const PromptEmbeddingPeerTransfer &transfer,
                     const PromptEmbeddingDeviceBank &bank, DeviceId device, void *stream)
{
    const auto &route = *bank.peer;
    try
    {
        TransferEngine::requireDeviceOutput(bank.rows, device, stream);
        if (transfer.role == PromptEmbeddingPeerRole::Producer)
        {
            if (!encodeDeviceRows(staged, bank, device, stream))
                return false;
            TransferEngine::publishDeviceWrite(bank.rows, device, stream);
            TransferEngine::requireDeviceInput(bank.rows, device, stream);
        }
    }
    catch (const std::exception &error)
    {
        LOG_ERROR("[PromptEmbeddingAdmission] Prompt-embedding peer bank is not admitted on "
                  << device.toString() << ": " << error.what());
        return false;
    }
    void *const rows = bank.rows->gpu_data_ptr();
    if (!route.context->broadcastRawOnStream(rows, rows, transfer.elements, CollectiveDataType::FLOAT32,
                                             transfer.root, route.participant, stream,
                                             "prompt_embedding_publication"))
        return false;
    PerfStatsCollector::addCounter("request_admission", "prompt_embedding_peer_bytes",
        static_cast<double>(transfer.bytes()), "prefill", device.toString(),
        {{"owner", "model_prompt_embedding_bank"},
         {"role", transfer.role == PromptEmbeddingPeerRole::Producer ? "producer" : "consumer"},
         {"collective", "rooted_broadcast"}});
    return true;
}
} // namespace

bool admitPromptEmbeddingBankOnStream(PromptEmbeddingStaging &staging, const PromptEmbeddingDeviceBank &bank,
                                      IBackend &backend, DeviceId device, void *stream)
{
    if (!staging.pending())
        return true;
    if (!bank.rows || !bank.map || bank.width <= 0 || !device.is_gpu() || !stream)
        return false;
    const auto *staged = staging.rows();
    // Validate the complete request before any member enqueues work. The plan
    // is a pure function of inputs every member shares, so all members reach
    // the same verdict; a member that still fails later aborts its peers.
    std::optional<PromptEmbeddingPeerTransfer> transfer;
    if (bank.peer && (!staged || staged->source() != PromptEmbeddingRowSource::Host))
    {
        try
        {
            if (bank.peer->device != device)
                throw std::invalid_argument("route names " + bank.peer->device.toString());
            transfer = planPromptEmbeddingPeerTransfer(*bank.peer, staged, bank.width,
                bank.rows->numel() / static_cast<std::size_t>(bank.width));
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[PromptEmbeddingAdmission] Prompt-embedding peer publication rejected on "
                      << device.toString() << ": " << error.what());
            return false;
        }
    }
    const auto abortPeers = [&] {
        if (transfer)
            bank.peer->context->requestAbort();
        return false;
    };
    // One request-admission H2D of the map words per member, on the admission stream.
    const int ordinal = device.gpu_ordinal();
    const auto &words = staging.mapWords();
    // From here a failed admission may leave these words on device; later
    // requests must clear their union, never only the last published extent.
    staging.markMapEnqueued();
    if (!backend.hostToDeviceOnStream(bank.map->gpu_data_ptr(), words.data(), words.size() * sizeof(std::int32_t),
                                      ordinal, stream))
        return abortPeers();
    if (transfer)
    {
        if (!publishPeerRows(*staged, *transfer, bank, device, stream))
            return abortPeers();
    }
    else if (!bank.peer && staged && staged->source() == PromptEmbeddingRowSource::Device)
    {
        // The device tower encodes every image on this exact admission stream
        // and writes the bank rows in place (no host row copy).
        if (!encodeDeviceRows(*staged, bank, device, stream))
            return false;
    }
    else if (staged && staged->source() == PromptEmbeddingRowSource::Host && !staged->rows.empty() &&
             !backend.hostToDeviceOnStream(bank.rows->gpu_data_ptr(), staged->rows.data(),
                                           staged->rows.size() * sizeof(float), ordinal, stream))
        return false;
    TransferEngine::publishDeviceWrite(bank.map, device, stream);
    TransferEngine::publishDeviceWrite(bank.rows, device, stream);
    PerfStatsCollector::addCounter("request_admission", "prompt_embedding_rows",
        static_cast<double>(staged ? staged->rowCount() : 0), "prefill", device.toString(),
        {{"owner", "model_prompt_embedding_bank"}});
    // The asynchronous H2D reads the host words and rows (or the device
    // producer's host patches); all stay owned until the next request replaces them.
    staging.markPublished(/*retain_rows=*/true);
    return true;
}
} // namespace llaminar2
