/**
 * @file PromptImageEncoderFactory.h
 * @brief Startup construction of the request image pipeline selected by --mmproj.
 *
 * The vision tower runs where the text model's continuation runs
 * (deepseek4::selectVisionTowerPlacement): a CUDA continuation loads the device
 * tower into the admitted VisionDeviceTower line of the rank's
 * PhysicalMemoryAuthority; a CPU continuation loads the host tower. A selected
 * tower that cannot be admitted or loaded fails startup; there is no fallback
 * to the other placement.
 */
#pragma once

#include "../backends/DeviceId.h"
#include "../multimodal/PromptImageEncoder.h"

#include <memory>
#include <string>

namespace llaminar2
{
class IMPIContext;
class PhysicalMemoryAuthority;

/**
 * @brief Load the vision projector for the served text model.
 * @param mmproj_path ``--mmproj``; empty yields null (text-only serving).
 * @param model_path Text model GGUF; its metadata must admit image sentinels.
 * @param continuation Device owning the prompt-embedding bank (the runner's primary device).
 * @param memory Rank authority; required for a CUDA continuation (device tower claim).
 * @throws std::invalid_argument When the pair is not a supported vision checkpoint
 *         or the continuation cannot host a tower.
 */
std::shared_ptr<const multimodal::IPromptImageEncoder> createPromptImageEncoder(
    const std::string &mmproj_path, const std::string &model_path, const IMPIContext &mpi, DeviceId continuation,
    const std::shared_ptr<PhysicalMemoryAuthority> &memory, bool force_host = false);
} // namespace llaminar2
