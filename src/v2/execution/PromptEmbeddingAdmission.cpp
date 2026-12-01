/**
 * @file PromptEmbeddingAdmission.cpp
 * @brief GPU request-admission write of a participant's prompt-embedding bank (see header).
 */
#include "PromptEmbeddingAdmission.h"

#include "../backends/IBackend.h"
#include "../tensors/Tensors.h"
#include "../transfer/TransferEngine.h"
#include "../utils/Logger.h"
#include "../utils/PerfStatsCollector.h"

#include <exception>

namespace llaminar2
{
bool admitPromptEmbeddingBankOnStream(PromptEmbeddingStaging &staging, const PromptEmbeddingDeviceBank &bank,
                                      IBackend &backend, DeviceId device, void *stream)
{
    if (!staging.pending())
        return true;
    if (!bank.rows || !bank.map || bank.width <= 0 || !device.is_gpu() || !stream)
        return false;
    // One request-admission H2D of the map words per member, on the admission stream.
    const int ordinal = device.gpu_ordinal();
    const auto &words = staging.mapWords();
    const auto *staged = staging.rows();
    if (!backend.hostToDeviceOnStream(bank.map->gpu_data_ptr(), words.data(), words.size() * sizeof(std::int32_t),
                                      ordinal, stream))
        return false;
    if (staged && staged->source() == PromptEmbeddingRowSource::Device)
    {
        // The device tower encodes every image on this exact admission stream
        // and writes the bank rows in place (no host row copy).
        try
        {
            staged->device_rows->encoder->encodeIntoBank(staged->device_rows->images,
                                                         static_cast<float *>(bank.rows->gpu_data_ptr()),
                                                         bank.rows->numel() / static_cast<std::size_t>(bank.width),
                                                         stream);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[PromptEmbeddingAdmission] Device prompt-embedding producer failed: " << error.what());
            return false;
        }
        PerfStatsCollector::addCounter("request_admission", "prompt_embedding_device_images",
            static_cast<double>(staged->device_rows->images.size()), "prefill", device.toString(),
            {{"owner", "model_prompt_embedding_bank"}});
    }
    else if (staged && !staged->rows.empty() &&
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
