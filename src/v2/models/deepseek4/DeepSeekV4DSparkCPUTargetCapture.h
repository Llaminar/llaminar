/**
 * @file DeepSeekV4DSparkCPUTargetCapture.h
 * @brief Publish selected CPU target HC rows for the original draft context owner.
 *
 * Committed prefill contributes only its surviving suffix. Tentative
 * verification retains every evaluated row until an accepted prefix is known.
 */
#pragma once

#include "DeepSeekV4DSparkManifest.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"

namespace llaminar2 { class ComputeGraph; }
namespace llaminar2::deepseek4
{
/** @brief Scope of the target's exact HC tape publication. */
enum class DSparkCPUCaptureRows { FixedRows, CommittedSuffix };

/**
 * @brief Append a selected layer's ordered HC mean after the original CPU FFN terminal.
 * @param graph Participant-local graph whose terminal already publishes the original trunk.
 * @param layer Original zero-based target layer.
 * @param manifest Exact ordered capture layers and retained draft window.
 * @param device Exact CPU owner of both roots.
 * @param rows Graph row extent (physical when an original count is provided, otherwise exact).
 * @param hc Number of original ordered residual branches.
 * @param retention Exact rows for tentative leaves, or surviving suffix for committed prefill.
 * @param trunk Existing FFN output, including rows not needed by the draft.
 * @param capture Existing tape with capacity for the selected rows and every capture layer.
 * @param count Original CPU prefill count producer; invalid for a fixed leaf.
 * @return New layer terminal, or unchanged terminal if the layer is not selected.
 */
[[nodiscard]] std::string appendDSparkCPUTargetHCCapture(ComputeGraph &graph, int layer,
    const DeepSeekV4DSparkManifest &manifest, DeviceId device, int rows, int hc, DSparkCPUCaptureRows retention,
    Qwen4ExpFloatBinding trunk, Qwen4ExpFloatBinding capture, std::optional<Qwen4ExpNativeIntInput> count = std::nullopt);
} // namespace llaminar2::deepseek4
