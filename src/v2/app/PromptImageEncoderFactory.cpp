/**
 * @file PromptImageEncoderFactory.cpp
 * @brief Validate the text/vision GGUF pair from metadata only, then load the selected vision tower.
 *
 * Host placement loads the host tower and cross-checks it against the
 * metadata counters the physical-memory envelope admitted. CUDA placement
 * loads the device tower, which claims exactly the admitted VisionDeviceTower
 * bytes on the continuation GPU; the claim fails closed when admission did not
 * plan them.
 */
#include "PromptImageEncoderFactory.h"

#include "../models/deepseek4/DeepSeekV4DeviceVisionTower.h"
#include "../models/deepseek4/DeepSeekV4PromptImages.h"
#include "../models/ModelCapabilities.h"
#include "../planning/PhysicalMemoryAuthority.h"
#include "../planning/PlanningModelMetadata.h"
#include "../utils/Logger.h"

#include <stdexcept>

namespace llaminar2
{
std::shared_ptr<const multimodal::IPromptImageEncoder> createPromptImageEncoder(
    const std::string &mmproj_path, const std::string &model_path, const IMPIContext &mpi, DeviceId continuation,
    const std::shared_ptr<PhysicalMemoryAuthority> &memory, bool force_host)
{
    if (mmproj_path.empty()) return nullptr;
    // Metadata only: no weight payload of the text model is touched.
    const auto metadata = readPlanningModelMetadata(model_path);
    const auto &profile = metadata.memoryProfile();
    const auto caps = modelCapabilitiesOf(profile.architecture);
    // Admission (ExecutionPlanBuilder) rejects this first; kept as the owner's guard.
    if (!caps.prompt_images.admits(continuation.type))
        throw std::invalid_argument(std::string(caps.prompt_images_message));
    if (!profile.deepseek_v4 || profile.deepseek_v4->image_bank_rows == 0)
        throw std::invalid_argument("--mmproj requires a DeepSeek-V4 vision checkpoint (exp_probs_b_vl on every layer)");
    const auto placement = deepseek4::selectVisionTowerPlacement(continuation, force_host);
    if (placement == deepseek4::VisionTowerPlacement::CUDADevice)
    {
        if (!memory)
            throw std::invalid_argument("DeepSeek-V4 device vision tower requires the rank's physical-memory authority");
        const auto demand = deepseek4::visionTowerMemoryDemand(mmproj_path, mpi, profile.d_model, continuation, force_host);
        auto tower = deepseek4::DeepSeekV4DeviceVisionTower::load(mmproj_path, mpi, profile.d_model, continuation,
                                                                  *memory);
        // Fail-closed exactness: the claim equals the admitted metadata demand.
        if (tower->claimedBytes() != demand.device_bytes)
            throw std::runtime_error("DeepSeek-V4 device vision tower bytes disagree with the admitted mmproj metadata");
        LOG_INFO("[Vision] Loaded " << mmproj_path << " on " << continuation.toString() << " ("
                 << (demand.device_bytes >> 20) << " MiB device tower, " << (demand.host_bytes >> 20)
                 << " MiB host request/load bound)");
        return std::make_shared<deepseek4::DeepSeekV4PromptImageEncoder>(std::move(tower));
    }
    std::shared_ptr<const deepseek4::DeepSeekV4VisionEncoder> tower =
        deepseek4::DeepSeekV4VisionEncoder::load(mmproj_path, mpi, profile.d_model);
    // Fail-closed exactness check: the metadata-derived byte counter that the
    // physical-memory envelope admitted must equal the loaded tower, and the
    // metadata-only workspace bound must match the loaded encoder's closed form.
    const std::size_t expected_weights =
        deepseek4::DeepSeekV4VisionEncoder::mmprojHostWeightBytes(mmproj_path, mpi);
    if (tower->weightBytes() != expected_weights)
        throw std::runtime_error("DeepSeek-V4 vision tower bytes disagree with the admitted mmproj metadata");
    const std::size_t expected_workspace = deepseek4::visionTowerWorkspaceBytes(mmproj_path, mpi, profile.d_model);
    if (expected_workspace != tower->encodeWorkspaceBytes())
        throw std::runtime_error("DeepSeek-V4 vision tower workspace disagrees with the admitted metadata");
    LOG_INFO("[Vision] Loaded " << mmproj_path << " (" << (tower->weightBytes() >> 20) << " MiB host FP32)"
             << " admitted workspace " << (expected_workspace >> 20) << " MiB");
    return std::make_shared<deepseek4::DeepSeekV4PromptImageEncoder>(std::move(tower));
}
} // namespace llaminar2
