/**
 * @file PromptEmbeddingDeviceEncoder.h
 * @brief Device-resident producer of prompt-embedding bank rows (GPU vision tower handoff).
 *
 * A multimodal request normally carries host replacement rows that the
 * participant uploads into its prompt-embedding bank at request admission.
 * When the vision tower runs on the participant's GPU, the request instead
 * carries only host-prepared patch pixels and grid geometry; the participant
 * hands them to this producer, which enqueues the complete tower on the exact
 * request-admission stream and writes the bank rows in place. No image row
 * crosses the host boundary and the participant's admission readiness event,
 * published after this call, orders every graph reader.
 *
 * Ownership: the producer owns its device weights and the workspace it reuses
 * for every request (admitted through PhysicalMemoryAuthority at load). It is
 * immutable after construction apart from that workspace, whose reuse across
 * requests is ordered by the producer's own completion event.
 */
#pragma once

#include "../backends/DeviceId.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2
{
/** @brief One image of a device-encoded prompt: host-prepared patches, grid and bank placement. */
struct PromptImagePatches
{
    int vit_h = 0;                   ///< Patch-grid rows.
    int vit_w = 0;                   ///< Patch-grid columns.
    int llm_h = 0;                   ///< Aligner-grid rows.
    int llm_w = 0;                   ///< Aligner-grid columns.
    std::vector<float> patches;      ///< [vit_h * vit_w, patch width] preprocessed pixels.
    std::vector<std::int32_t> perm;  ///< Aligner output index of each bank slot (block order).
    std::size_t bank_row = 0;        ///< First bank row receiving this image's slots.
    std::uint64_t content_hash = 0;  ///< FNV-1a over patches and grid geometry (prefix keys).

    /** @return Bank rows (IMAGE slots) this image writes. */
    [[nodiscard]] std::size_t slotCount() const noexcept { return perm.size(); }
};

/**
 * @brief GPU producer of prompt-embedding bank rows for one exact device.
 *
 * Implementations validate the complete request before enqueuing any work so
 * a malformed payload fails at staging, never midway through admission.
 */
class IPromptEmbeddingDeviceEncoder
{
public:
    virtual ~IPromptEmbeddingDeviceEncoder() = default;

    /** @return Exact GPU owning the weights and workspace; the bank must live on it. */
    [[nodiscard]] virtual DeviceId device() const noexcept = 0;

    /** @return Bank row width (the text model's d_model). */
    [[nodiscard]] virtual int width() const noexcept = 0;

    /**
     * @return Leading bank rows [0, n) written from device-resident learned
     *         vectors (DeepSeek-V4: one row per image sentinel type).
     */
    [[nodiscard]] virtual std::size_t learnedRowCount() const noexcept = 0;

    /**
     * @return Content identity of the producer's weights (the validated projector).
     * @details Mixed into every row hash a request derives, so a persisted
     * prefix key never matches rows another projector produced for the same
     * image bytes. Process-local caches are already isolated by model
     * lifetime; SSD archives outlive it and need this explicit provenance.
     */
    [[nodiscard]] virtual std::uint64_t producerIdentity() const noexcept = 0;

    /**
     * @brief Reject a payload this producer cannot encode (geometry, sizes).
     * @throws std::invalid_argument naming the first inconsistent image.
     */
    virtual void validate(std::span<const PromptImagePatches> images) const = 0;

    /**
     * @brief Enqueue the tower for every image on @p stream, writing bank rows in place.
     * @param images Validated payload; its host patches must outlive the
     *        asynchronous upload (the participant retains the request rows).
     * @param bank_rows Device FP32 [bank_row_capacity, width()] bank base.
     * @param bank_row_capacity Admitted bank rows.
     * @param stream Exact non-null request-admission stream of the participant.
     * @throws std::invalid_argument for a null stream or an out-of-bank payload.
     * @throws std::runtime_error when a native launch or library call fails.
     * @details Writes learned rows [0, learnedRowCount()) and every image's
     * slots. Performs no allocation and no host synchronization.
     */
    virtual void encodeIntoBank(std::span<const PromptImagePatches> images, float *bank_rows,
                                std::size_t bank_row_capacity, void *stream) const = 0;
};
} // namespace llaminar2
